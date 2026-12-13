"""Prespecified validation-only calibration of relative Hash-INR pose penalties.

Prepare once, then run or resume on physical GPU 1. Every one of the fixed
12 coefficient pairs receives the same three validation patients and full
50-by-200 reconstruction budget. No test reconstruction is read for selection.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import shutil
import signal
import statistics
import sys

import queue_cq500_clinical_hash_20261111 as queue

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data/cq500_clinical_hash_validation_20261111"
SCHEMA = "cq500.clinical_hash.validation_selection.v1"
L1_VALUES = (0.1, 0.01, 0.0, 1.0)
SMOOTH_VALUES = (10000.0, 1000.0, 0.0)
RULE = {
    "primary": "lowest mean final zero-mean-gauge RPE over all three validation patients",
    "tie_breakers": ["highest mean final rigidly aligned PSNR", "stronger relative_l1", "stronger relative_smooth"],
    "comparison": "exact unrounded means; no adaptive grid extension or test-based selection",
}


def presets():
    return [dict(candidate_id=f"c{i:02d}", relative_l1=l1, relative_smooth=smooth)
            for i, (l1, smooth) in enumerate((l1, smooth) for l1 in L1_VALUES for smooth in SMOOTH_VALUES)]


def rank(candidate):
    return (candidate["mean_final_rpe_mm"], -candidate["mean_final_psnr"],
            -candidate["relative_l1"], -candidate["relative_smooth"])


def prepare(out):
    if out.exists() and any(p.name != ".lock" for p in out.iterdir()):
        raise RuntimeError(f"Refusing to prepare over existing calibration contents: {out}")
    runtime = out / "runtime"
    (runtime / "scripts").mkdir(parents=True)
    (runtime / "fm3d").mkdir()
    sources = [*sorted((ROOT / "fm3d").glob("*.py")),
               *[ROOT / "scripts" / name for name in queue.SCRIPTS]]
    source_hashes = {}
    for source in sources:
        relative = source.relative_to(ROOT)
        shutil.copy2(source, runtime / relative)
        source_hashes[str(relative)] = queue.sha(source)
    for name in ("data", "logs", "refs", "bench"):
        (runtime / name).symlink_to(ROOT / name, target_is_directory=True)
    sys.path.insert(0, str(ROOT))
    from fm3d.dataset_cq500 import select_series, split_patients
    index_path = ROOT / "data/CQ500/_cq500_index.json"
    splits = split_patients(select_series(json.loads(index_path.read_text())))
    ids = [row["patient"] for row in splits["val"][:3]]
    if len(ids) != 3 or len(set(ids)) != 3:
        raise RuntimeError("Three distinct validation patients are required.")
    checkpoint = ROOT / "logs/fm3d_databridge/ckpt_iter500000.pth"
    original = ROOT / "data/motion_scheme_ablation_20260908/manifest.json"
    fixed = list(json.loads(original.read_text())["fixed_args"])
    fixed[fixed.index("--loss") + 1] = "l2si"
    fixed[fixed.index("--ckpt") + 1] = str(checkpoint)
    fixed += ["--root", str(ROOT / "data/CQ500"), "--estimator", "net", "--lr", "0.001", "--per", "200"]
    protocol = dict(schema="cq500.clinical_hash.validation_protocol.v1", created_utc=queue.stamp(),
                    split="val", indices=[0, 1, 2], seeds=[2000, 2001, 2002],
                    cq500_patient_ids=ids, candidates=presets(), selection_rule=RULE,
                    expected_jobs=36, fixed_args=fixed, prior=str(checkpoint),
                    inference_budget=dict(outer_steps=50, pose_steps_per_outer=200, sampled_views=24),
                    allowed_gpus=[1], source_sha256=source_hashes,
                    checkpoint_sha256={str(checkpoint): queue.sha(checkpoint)},
                    dataset_index_sha256=queue.sha(index_path),
                    baseline_manifest_sha256=queue.sha(original),
                    scope="Validation-only regularization calibration; test subjects and test metrics are excluded.")
    queue.save(out / "protocol.json", protocol)
    jobs = []
    for candidate in presets():
        for patient in range(3):
            path = out / "jobs" / candidate["candidate_id"] / f"v{patient:02d}"
            command = [queue.PYTHON, "-u", str(runtime / "scripts/run_cq500_clinical_hash.py"),
                       *fixed, "--split", "val", "--run", str(patient), "--seed", str(2000 + patient),
                       "--relative-l1", str(candidate["relative_l1"]),
                       "--relative-smooth", str(candidate["relative_smooth"]), "--out", str(path)]
            jobs.append(dict(arm=candidate["candidate_id"], patient=patient, seed=2000 + patient,
                             relative_output=str(path.relative_to(out)), command=command, **candidate))
    manifest = dict(schema="cq500.clinical_hash.validation36.v1", created_utc=queue.stamp(),
                    root=str(ROOT), output=str(out), runtime=str(runtime), allowed_gpus=[1],
                    source_sha256=source_hashes, checkpoint_sha256=protocol["checkpoint_sha256"],
                    dataset_index_sha256=protocol["dataset_index_sha256"],
                    protocol_sha256=queue.sha(out / "protocol.json"), jobs=jobs)
    queue.save(out / "manifest.json", manifest)
    queue.status(out, "prepared", completed_jobs=0, total_jobs=36)
    return manifest


def check_protocol(out, manifest):
    if manifest.get("schema") != "cq500.clinical_hash.validation36.v1" or manifest.get("output") != str(out):
        raise RuntimeError("Wrong calibration manifest or destination.")
    if manifest.get("allowed_gpus") != [1] or len(manifest.get("jobs", [])) != 36:
        raise RuntimeError("Wrong GPU restriction or validation job count.")
    if queue.sha(out / "protocol.json") != manifest["protocol_sha256"]:
        raise RuntimeError("Declared validation protocol changed.")
    protocol = json.loads((out / "protocol.json").read_text())
    expected = dict(split="val", indices=[0, 1, 2], seeds=[2000, 2001, 2002], candidates=presets(),
                    selection_rule=RULE, expected_jobs=36, allowed_gpus=[1])
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Calibration does not match the prespecified validation grid and rule.")
    if protocol["source_sha256"] != manifest["source_sha256"] or protocol["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
        raise RuntimeError("Protocol and executable manifest differ.")
    for index, job in enumerate(manifest["jobs"]):
        candidate, patient = presets()[index // 3], index % 3
        if any(job.get(k) != v for k, v in dict(patient=patient, seed=2000 + patient, **candidate).items()):
            raise RuntimeError("Validation job order, patient, seed or coefficients changed.")
        expected_path = out / "jobs" / candidate["candidate_id"] / f"v{patient:02d}"
        command = [queue.PYTHON, "-u", str(Path(manifest["runtime"]) / "scripts/run_cq500_clinical_hash.py"),
                   *protocol["fixed_args"], "--split", "val", "--run", str(patient), "--seed", str(2000 + patient),
                   "--relative-l1", str(candidate["relative_l1"]), "--relative-smooth", str(candidate["relative_smooth"]),
                   "--out", str(expected_path)]
        if job["command"] != command or job["relative_output"] != str(expected_path.relative_to(out)):
            raise RuntimeError("Validation command differs from the declared protocol.")
    return protocol


def validate_case(out, job, manifest):
    import torch
    runtime = Path(manifest["runtime"])
    sys.path[:0] = [str(runtime / "scripts"), str(runtime)]
    from run_motion_ablation import metrics
    folder = out / job["relative_output"]
    record = json.loads((folder / "job.json").read_text())
    if record.get("returncode") != 0 or record.get("command") != job["command"]:
        raise RuntimeError(f"Incomplete or mismatched validation job: {folder}")
    result = torch.load(folder / "result.pt", map_location="cpu", weights_only=False, mmap=True)
    if result["theta_hist"].shape != (50, 360, 6) or not torch.equal(result["theta"], result["theta_hist"][-1]):
        raise RuntimeError(f"Incomplete validation trajectory: {folder}")
    for key in ("theta", "theta_true", "theta_hist", "x_final", "x_t"):
        if not torch.isfinite(result[key]).all():
            raise RuntimeError(f"Nonfinite validation {key}: {folder}")
    first = out / "jobs/c00" / f"v{job['patient']:02d}/result.pt"
    if first != folder / "result.pt" and first.exists():
        reference = torch.load(first, map_location="cpu", weights_only=False, mmap=True)
        if not torch.equal(result["theta_true"], reference["theta_true"]):
            raise RuntimeError(f"Validation motion pairing changed: {folder}")
    args = torch.load(folder / "snaps/meta.pt", map_location="cpu", weights_only=False)["args"]
    if any(args.get(k) != v for k, v in dict(split="val", run=job["patient"], seed=job["seed"]).items()):
        raise RuntimeError(f"Validation identity changed: {folder}")
    config = json.loads((folder / "estimator_config.json").read_text())
    expected = dict(status="complete", n_levels=8, base_resolution=16, per_level_scale=1.5,
                    lr=.001, loss="L2SI", relative_l1=job["relative_l1"], relative_smooth=job["relative_smooth"],
                    views_per_iter=24, refine_calls=50, optimizer_steps=10000, gpu_physical_index=1)
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Validation estimator settings changed: {folder}")
    if not math.isfinite(config["loss_norm_D0"]) or config["loss_norm_D0"] <= 0:
        raise RuntimeError(f"Invalid initial loss normalization: {folder}")
    row = metrics(folder)
    record.update(validated=True, validated_utc=queue.stamp(), result_sha256=queue.sha(folder / "result.pt"),
                  metrics_sha256=queue.sha(folder / "metrics.json"))
    queue.save(folder / "job.json", record)
    return dict(candidate_id=job["candidate_id"], patient=job["patient"], seed=job["seed"],
                output=job["relative_output"], result_sha256=record["result_sha256"],
                metrics_sha256=record["metrics_sha256"], job_sha256=queue.sha(folder / "job.json"),
                estimator_config_sha256=queue.sha(folder / "estimator_config.json"), metrics=row)


def make_selection(out, manifest, records):
    protocol = check_protocol(out, manifest)
    if len(records) != 36:
        raise RuntimeError("All 36 validation jobs must finish before selecting coefficients.")
    candidates = []
    for preset in presets():
        rows = [row for row in records if row["candidate_id"] == preset["candidate_id"]]
        if [(r["patient"], r["seed"]) for r in rows] != [(i, 2000 + i) for i in range(3)]:
            raise RuntimeError("Incomplete candidate validation cohort.")
        candidates.append(dict(**preset, mean_final_rpe_mm=statistics.mean(r["metrics"]["rpe_mm"] for r in rows),
                               mean_final_psnr=statistics.mean(r["metrics"]["psnr"] for r in rows), records=rows))
    winner = min(candidates, key=rank)
    selected = {key: winner[key] for key in ("candidate_id", "relative_l1", "relative_smooth", "mean_final_rpe_mm", "mean_final_psnr")}
    return dict(schema=SCHEMA, status="complete", completed_utc=queue.stamp(), validation_root=str(out),
                manifest_sha256=queue.sha(out / "manifest.json"), protocol_sha256=manifest["protocol_sha256"],
                validation_indices=protocol["indices"], validation_seeds=protocol["seeds"],
                validation_patient_ids=protocol["cq500_patient_ids"], source_sha256=manifest["source_sha256"],
                checkpoint_sha256=manifest["checkpoint_sha256"], dataset_index_sha256=manifest["dataset_index_sha256"],
                selection_rule=RULE, selected=selected, candidates=candidates)


def verify_selection(path):
    """Independently verify frozen inputs, every result receipt, and the exact argmin."""
    path = Path(path).resolve()
    receipt = json.loads(path.read_text())
    if receipt.get("schema") != SCHEMA or receipt.get("status") != "complete":
        raise RuntimeError("A completed validation-selection receipt is required.")
    out = Path(receipt["validation_root"])
    manifest = json.loads((out / "manifest.json").read_text())
    if queue.sha(out / "manifest.json") != receipt["manifest_sha256"]:
        raise RuntimeError("Calibration manifest changed after selection.")
    protocol = check_protocol(out, manifest)
    queue.check(manifest, checkpoints=True)
    for key, value in dict(protocol_sha256=manifest["protocol_sha256"], validation_indices=protocol["indices"],
                           validation_seeds=protocol["seeds"], validation_patient_ids=protocol["cq500_patient_ids"],
                           source_sha256=manifest["source_sha256"], checkpoint_sha256=manifest["checkpoint_sha256"],
                           dataset_index_sha256=manifest["dataset_index_sha256"], selection_rule=RULE).items():
        if receipt.get(key) != value:
            raise RuntimeError(f"Selection provenance differs from its declared protocol: {key}")
    records = []
    if len(receipt.get("candidates", [])) != len(presets()):
        raise RuntimeError("Partial candidate grid cannot support selection.")
    for candidate, preset in zip(receipt["candidates"], presets()):
        if any(candidate.get(key) != value for key, value in preset.items()):
            raise RuntimeError("Selection candidate grid/order changed.")
        if len(candidate.get("records", [])) != 3:
            raise RuntimeError("Each candidate must have three validated cases.")
        for patient, record in enumerate(candidate["records"]):
            job = manifest["jobs"][len(records)]
            if (record.get("patient") != patient or record.get("seed") != 2000 + patient
                    or record.get("candidate_id") != preset["candidate_id"] or record.get("output") != job["relative_output"]):
                raise RuntimeError("Validation receipt pairing changed.")
            folder = out / record["output"]
            for filename, key in (("result.pt", "result_sha256"), ("metrics.json", "metrics_sha256"),
                                  ("job.json", "job_sha256"), ("estimator_config.json", "estimator_config_sha256")):
                if queue.sha(folder / filename) != record[key]:
                    raise RuntimeError(f"Selected validation evidence changed: {folder / filename}")
            run = json.loads((folder / "job.json").read_text())
            config = json.loads((folder / "estimator_config.json").read_text())
            metrics = json.loads((folder / "metrics.json").read_text())
            if (run.get("returncode") != 0 or not run.get("validated") or run.get("command") != job["command"]
                    or config.get("status") != "complete" or config.get("relative_l1") != preset["relative_l1"]
                    or config.get("relative_smooth") != preset["relative_smooth"] or metrics != record["metrics"]
                    or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in metrics.values())):
                raise RuntimeError("Validation evidence or metrics are inconsistent.")
            records.append(record)
    reconstructed = make_selection(out, manifest, records)
    if receipt["selected"] != reconstructed["selected"] or receipt["candidates"] != reconstructed["candidates"]:
        raise RuntimeError("Selected coefficients or candidate means violate the declared ranking.")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-jobs", type=int, default=0, help="Stop after N newly run jobs; zero means all36.")
    args = parser.parse_args()
    if args.max_jobs < 0:
        raise ValueError("--max-jobs must be nonnegative")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(out)
            return
        if (out / "selection.json").exists():
            verify_selection(out / "selection.json")
            print("Completed selection already verified; no outputs changed.", flush=True)
            return
        manifest = json.loads((out / "manifest.json").read_text())
        check_protocol(out, manifest)
        queue.check(manifest, checkpoints=True)
        executed, records = 0, []
        try:
            for job in manifest["jobs"]:
                ran = queue.run_case(out, job, manifest, args.resume)
                executed += int(ran)
                records.append(validate_case(out, job, manifest))
                queue.save(out / "validated_results.json", records)
                if args.max_jobs and executed >= args.max_jobs:
                    break
            queue.check(manifest, checkpoints=True)
            if len(records) != 36:
                queue.status(out, "calibration_partial", completed_jobs=len(records), total_jobs=36)
                return
            receipt = make_selection(out, manifest, records)
            candidate_path = out / "selection.candidate.json"
            queue.save(candidate_path, receipt)
            verify_selection(candidate_path)
            candidate_path.replace(out / "selection.json")
            queue.status(out, "complete", completed_jobs=36, total_jobs=36, selected=receipt["selected"])
        except BaseException as error:
            queue.status(out, "stopped_on_error", error=repr(error))
            raise


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    main()
