"""Prepare or run the paired CQ500 test30 cohort on physical GPU 1 only.

Examples:
  python scripts/queue_cq500_clinical_hash_20261111.py --prepare
  python scripts/queue_cq500_clinical_hash_20261111.py --run --max-jobs 2
  python scripts/queue_cq500_clinical_hash_20261111.py --resume

The first two jobs are geometry/p00 and linear/p00. Interrupted attempts are
archived on explicit --resume; completed outputs are validated and reused.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/mirlab/anaconda3/envs/flow_matching/bin/python"
DEFAULT_OUT = ROOT / "data/cq500_clinical_hash_20261111"
SCRIPTS = ["run_posterior3d.py", "run_cq500_clinical_hash.py",
           "clinical_hash_estimator.py", "run_motion_ablation.py",
           "queue_cq500_clinical_hash_20261111.py", "calibrate_cq500_clinical_hash.py"]
ARMS = {"geometry": ROOT / "logs/fm3d_databridge/ckpt_iter500000.pth",
        "linear": ROOT / "logs/fm3d_linbridge/ckpt_iter500000.pth"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def status(out, state, **kw):
    record = dict(state=state, updated_utc=stamp(), coordinator_pid=os.getpid(), gpu=1, **kw)
    save(out / "status.json", record)
    print(json.dumps(record), flush=True)


def prepare(out, selection_path=None):
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        raise RuntimeError("Already prepared; use --run or --resume with the existing manifest.")
    if out.exists() and any(p.name != ".lock" for p in out.iterdir()):
        raise RuntimeError(f"Refusing to prepare over existing contents: {out}")
    selection = None
    regularization = dict(relative_l1=1.0, relative_smooth=10000.0, origin="clinical_default")
    if selection_path is not None:
        from calibrate_cq500_clinical_hash import verify_selection
        selection_path = Path(selection_path).resolve()
        selection = verify_selection(selection_path)
        regularization = {key: selection["selected"][key] for key in ("relative_l1", "relative_smooth")}
        regularization["origin"] = "validation_selection"
    for name in SCRIPTS:
        if not (ROOT / "scripts" / name).is_file():
            raise FileNotFoundError(name)
    runtime = out / "runtime"
    (runtime / "scripts").mkdir(parents=True)
    (runtime / "fm3d").mkdir()
    source_hashes = {}
    for source in [*sorted((ROOT / "fm3d").glob("*.py")),
                   *[ROOT / "scripts" / name for name in SCRIPTS]]:
        relative = source.relative_to(ROOT)
        shutil.copy2(source, runtime / relative)
        source_hashes[str(relative)] = sha(source)
    for name in ("data", "logs", "refs", "bench"):
        (runtime / name).symlink_to(ROOT / name, target_is_directory=True)
    frozen = json.loads((ROOT / "data/motion_scheme_ablation_20260908/manifest.json").read_text())
    fixed = list(frozen["fixed_args"])
    fixed[fixed.index("--loss") + 1] = "l2si"
    fixed += ["--root", str(ROOT / "data/CQ500"), "--estimator", "net", "--lr", "0.001", "--per", "200"]
    if selection is not None:
        if source_hashes != selection["source_sha256"]:
            raise RuntimeError("Inference source differs from the frozen validation-calibration source.")
        fixed += ["--relative-l1", str(regularization["relative_l1"]),
                  "--relative-smooth", str(regularization["relative_smooth"])]
    jobs = []
    for patient in range(30):
        for arm, checkpoint in ARMS.items():
            path = out / "jobs" / arm / f"p{patient:02d}"
            opts = fixed.copy()
            opts[opts.index("--ckpt") + 1] = str(checkpoint)
            command = [PYTHON, "-u", str(runtime / "scripts/run_cq500_clinical_hash.py"),
                       *opts, "--split", "test", "--run", str(patient),
                       "--seed", str(1000 + patient), "--out", str(path)]
            jobs.append(dict(arm=arm, patient=patient, seed=1000 + patient,
                             relative_output=str(path.relative_to(out)), command=command))
    sys.path.insert(0, str(ROOT))
    from fm3d.dataset_cq500 import select_series, split_patients
    index_path = ROOT / "data/CQ500/_cq500_index.json"
    splits = split_patients(select_series(json.loads(index_path.read_text())))
    if len(splits["test"]) < 30:
        raise RuntimeError("The frozen first-30 test cohort is unavailable.")
    if selection is not None and set(selection["validation_patient_ids"]) & {row["patient"] for row in splits["test"][:30]}:
        raise RuntimeError("Validation selection and held-out test patients overlap.")
    manifest = dict(schema="cq500.clinical_hash.test30.v1", created_utc=stamp(),
                    root=str(ROOT), output=str(out), runtime=str(runtime), allowed_gpus=[1],
                    source_sha256=source_hashes,
                    checkpoint_sha256={str(p): sha(p) for p in ARMS.values()},
                    cohort=dict(split="test", indices=list(range(30)), seeds=list(range(1000, 1030)),
                                cq500_patient_ids=[row["patient"] for row in splits["test"][:30]],
                                available_split_counts={key: len(value) for key, value in splits.items()},
                                scope="The paper's existing first-30 test cohort, not all available test scans."),
                    dataset_index_sha256=sha(index_path),
                    baseline_manifest_sha256=sha(ROOT / "data/motion_scheme_ablation_20260908/manifest.json"),
                    intervention="Clinical normalized L8 Hash-INR pose estimator; original CQ500 image priors/protocol retained.",
                    pose_regularization=regularization,
                    paired_ablation="Only image-prior checkpoint differs between geometry and linear arms.",
                    jobs=jobs)
    if selection is not None:
        for checkpoint, digest in selection["checkpoint_sha256"].items():
            if manifest["checkpoint_sha256"].get(checkpoint) != digest:
                raise RuntimeError("Selected test prior differs from validation calibration.")
        frozen_selection = out / "validation_selection.json"
        shutil.copy2(selection_path, frozen_selection)
        manifest["validation_selection"] = dict(path=str(selection_path), sha256=sha(frozen_selection),
            frozen_path=str(frozen_selection), protocol_sha256=selection["protocol_sha256"],
            candidate_id=selection["selected"]["candidate_id"], validation_root=selection["validation_root"])
    save(manifest_path, manifest)
    status(out, "prepared", completed_jobs=0, total_jobs=60)
    return manifest


def check(manifest, checkpoints=False):
    runtime = Path(manifest["runtime"])
    for name, expected in manifest["source_sha256"].items():
        if sha(runtime / name) != expected:
            raise RuntimeError(f"Frozen runtime changed: {name}")
    if checkpoints:
        for name, expected in manifest["checkpoint_sha256"].items():
            if sha(Path(name)) != expected:
                raise RuntimeError(f"Prior checkpoint changed: {name}")
        if sha(ROOT / "data/CQ500/_cq500_index.json") != manifest["dataset_index_sha256"]:
            raise RuntimeError("CQ500 dataset index changed.")
    if manifest.get("validation_selection"):
        provenance = manifest["validation_selection"]
        if sha(Path(provenance["frozen_path"])) != provenance["sha256"]:
            raise RuntimeError("Frozen validation-selection receipt changed.")
        if checkpoints:
            from calibrate_cq500_clinical_hash import verify_selection
            receipt = verify_selection(provenance["frozen_path"])
            actual = manifest["pose_regularization"]
            if any(actual[key] != receipt["selected"][key] for key in ("relative_l1", "relative_smooth")):
                raise RuntimeError("Test coefficients differ from the validation selection.")


def gpu_processes():
    response = subprocess.run(["nvidia-smi", "-i", "1", "--query-compute-apps=pid",
                               "--format=csv,noheader,nounits"], capture_output=True,
                              text=True, check=True)
    return {int(line.strip()) for line in response.stdout.splitlines() if line.strip().isdigit()}


def wait_idle(out, job):
    while True:
        busy = gpu_processes()
        if not busy:
            time.sleep(5)
            if not gpu_processes():
                return
        status(out, "waiting_for_gpu1", job=job, compute_pids=sorted(busy))
        time.sleep(15)


def validate_case(out, job, manifest):
    import torch
    runtime = Path(manifest["runtime"])
    if str(runtime / "scripts") not in sys.path:
        sys.path[:0] = [str(runtime / "scripts"), str(runtime)]
    from run_motion_ablation import metrics
    path = out / job["relative_output"]
    record = json.loads((path / "job.json").read_text())
    if record.get("returncode") != 0 or record["command"] != job["command"]:
        raise RuntimeError(f"Incomplete or mismatched job: {path}")
    result = torch.load(path / "result.pt", map_location="cpu", weights_only=False, mmap=True)
    reference = torch.load(ROOT / "data/fm3d_test30_databridge" / f"p{job['patient']:02d}" / "result.pt",
                           map_location="cpu", weights_only=False, mmap=True)
    if not torch.equal(result["theta_true"], reference["theta_true"]):
        raise RuntimeError(f"Synthetic motion pairing changed: {path}")
    if result["theta_hist"].shape != (50, 360, 6) or not torch.equal(result["theta"], result["theta_hist"][-1]):
        raise RuntimeError(f"Incomplete 50-update trajectory: {path}")
    for name in ("theta", "theta_true", "theta_hist", "x_final", "x_t"):
        if not torch.isfinite(result[name]).all():
            raise RuntimeError(f"Nonfinite {name}: {path}")
    other = out / "jobs" / ("linear" if job["arm"] == "geometry" else "geometry") / f"p{job['patient']:02d}" / "result.pt"
    if other.exists():
        paired = torch.load(other, map_location="cpu", weights_only=False, mmap=True)
        if not torch.equal(result["theta_true"], paired["theta_true"]):
            raise RuntimeError(f"Bridge-arm pairing mismatch: {path}")
    config = json.loads((path / "estimator_config.json").read_text())
    if config["status"] != "complete":
        raise RuntimeError(f"Incomplete estimator metadata: {path}")
    regularization = manifest.get("pose_regularization", dict(relative_l1=1.0, relative_smooth=1e4))
    expected = dict(n_levels=8, base_resolution=16, per_level_scale=1.5,
                    lr=0.001, loss="L2SI", relative_l1=regularization["relative_l1"], relative_smooth=regularization["relative_smooth"],
                    views_per_iter=24, refine_calls=50, optimizer_steps=10000)
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Clinical estimator settings or update count changed: {path}")
    if not math.isfinite(config["loss_norm_D0"]) or config["loss_norm_D0"] <= 0:
        raise RuntimeError(f"Invalid fixed loss normalization: {path}")
    row = metrics(path)
    record.update(validated=True, validated_utc=stamp(), result_sha256=sha(path / "result.pt"),
                  metrics_sha256=sha(path / "metrics.json"))
    save(path / "job.json", record)
    return dict(arm=job["arm"], patient=job["patient"], metrics=row,
                output=job["relative_output"], elapsed_seconds=record["elapsed_seconds"],
                isolated_gpu=record["isolated_gpu"], result_sha256=record["result_sha256"])


def run_case(out, job, manifest, resume):
    path = out / job["relative_output"]
    if path.exists() and any(path.iterdir()):
        old = json.loads((path / "job.json").read_text()) if (path / "job.json").exists() else {}
        if old.get("returncode") == 0 and (path / "result.pt").is_file():
            return False
        if not resume:
            raise RuntimeError(f"Incomplete attempt preserved; inspect and use --resume: {path}")
        dest = out / "attempts" / job["arm"] / f"p{job['patient']:02d}" / str(time.time_ns())
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(dest))
    if shutil.disk_usage(out).free < 8 * 1024 ** 3:
        raise RuntimeError("Less than 8 GiB free; stopped before the next case.")
    check(manifest)
    wait_idle(out, job["relative_output"])
    path.mkdir(parents=True, exist_ok=True)
    snapshot = subprocess.check_output(["nvidia-smi", "-i", "1"], text=True)
    (path / "gpu_before.txt").write_text(snapshot)
    info = dict(command=job["command"], arm=job["arm"], patient=job["patient"], seed=job["seed"],
                gpu=1, start_unix=time.time(), started_utc=stamp(), runtime=str(Path(manifest["runtime"])))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    extra = set()
    start = time.perf_counter()
    with (path / "run.log").open("w") as log:
        child = subprocess.Popen(job["command"], cwd=manifest["runtime"], env=env,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        info["pid"] = child.pid
        try:
            save(path / "job.json", info)
            status(out, "running", job=job["relative_output"], child_pid=child.pid)
            while child.poll() is None:
                extra.update(gpu_processes() - {child.pid})
                time.sleep(2)
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
            raise
        finally:
            info.update(returncode=child.poll(), end_unix=time.time(), ended_utc=stamp(),
                        elapsed_seconds=time.perf_counter() - start,
                        isolated_gpu=not extra, concurrent_compute_pids=sorted(extra))
            save(path / "job.json", info)
    if child.returncode:
        raise RuntimeError(f"Inference failed; retained {path}")
    check(manifest)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-jobs", type=int, default=0, help="Stop after this many newly run jobs; 0 means all.")
    parser.add_argument("--postprocess", type=Path)
    parser.add_argument("--manuscript-hash", help="Expected active main_tmi.tex SHA-256 before postprocessing.")
    parser.add_argument("--selection", type=Path, help="Completed validation selection, accepted only when preparing a new run.")
    args = parser.parse_args()
    if args.selection and not args.prepare:
        raise ValueError("--selection is only accepted with --prepare; resume uses its frozen receipt.")
    if args.max_jobs < 0:
        raise ValueError("--max-jobs must be nonnegative")
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(out, args.selection); return
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest["output"] != str(out) or manifest["allowed_gpus"] != [1]:
            raise RuntimeError("Manifest destination or GPU restriction differs.")
        check(manifest, checkpoints=True)
        futures = []; executed = 0
        try:
            with ThreadPoolExecutor(max_workers=1) as scoring:
                for index, job in enumerate(manifest["jobs"]):
                    for future in futures:
                        if future.done():
                            future.result()
                    ran = run_case(out, job, manifest, args.resume)
                    executed += int(ran)
                    future = scoring.submit(validate_case, out, job, manifest)
                    futures.append(future)
                    # Validate the paired p00 pilot before advancing to p01.
                    if index < 2:
                        future.result()
                    if args.max_jobs and executed >= args.max_jobs:
                        break
                records = [future.result() for future in futures]
            save(out / "validated_results.json", records)
            complete = len(records) == 60
            check(manifest, checkpoints=True)
            if not complete:
                status(out, "pilot_complete", completed_jobs=len(records), total_jobs=60)
                return
            receipt = dict(status="complete", completed_jobs=60,
                           completed_utc=stamp(), validated_jobs=60, paired_patients=30,
                           manifest_sha256=sha(out / "manifest.json"), results=records)
            save(out / "completion_receipt.json", receipt)
            status(out, "complete", completed_jobs=60, total_jobs=60)
            if args.postprocess:
                manuscript = ROOT / "docs/tmi/main_tmi.tex"
                if not args.manuscript_hash or sha(manuscript) != args.manuscript_hash:
                    status(out, "complete_postprocess_waiting_for_source_review", reason="Manuscript hash differs or was not supplied.")
                    return
                wait_idle(out, "postprocess")
                post_env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
                subprocess.run([PYTHON, str(args.postprocess.resolve()), "--run-root", str(out)],
                               cwd=ROOT, env=post_env, check=True)
                status(out, "complete", completed_jobs=60, total_jobs=60, postprocessed=True)
        except BaseException as error:
            status(out, "stopped_on_error", error=repr(error))
            raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    main()
