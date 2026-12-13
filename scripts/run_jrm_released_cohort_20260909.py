"""Run the matched test30 cohort on GPU0 using released weights and stepwise tracing.

Wait for unrelated GPU0 compute work; never pause or terminate it. Preserve prior
experiments, stop on failed/incomplete attempts, and resume only verified finished jobs.
"""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/jrm_released_weights_test30_20260909"
JRM = ROOT / "refs/jrm-adm"
JRM_PY = "/home/mirlab/anaconda3/envs/jrm_adm/bin/python"
FLOW_PY = "/home/mirlab/anaconda3/envs/flow_matching/bin/python"
CASE_SCRIPT = ROOT / "scripts/run_jrm_released_case_20260909.py"
REPORT_SCRIPT = ROOT / "scripts/report_jrm_released_20260909.py"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state(value, **kw):
    data = dict(state=value, coordinator_pid=os.getpid(), gpu=0,
                updated=time.strftime("%Y-%m-%d %H:%M:%S %z"), **kw)
    save(RUN / "status.json", data)
    print(json.dumps(data), flush=True)


def gpu_pids():
    out = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True)
    return {int(s.strip()) for s in out.splitlines() if s.strip().isdigit()}


def make_manifest():
    path = RUN / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    paths = set((JRM / "src").rglob("*.py")) | set((ROOT / "fm3d").glob("*.py"))
    paths |= {Path(__file__).resolve(), CASE_SCRIPT, REPORT_SCRIPT, JRM / "run_on_ours.py",
              JRM / "config/adm_jrm.yaml", ROOT / "scripts/score_jrm_native.py",
              ROOT / "scripts/run_posterior3d.py", ROOT / "scripts/jrm_theta_convert.py",
              ROOT / "logs/fm3d_databridge/ckpt_iter500000.pth"}
    verification = json.loads((RUN / "released_weight_verification.json").read_text())
    weights = JRM / "weights/model_state_dict.pth"
    assert digest(weights) == verification["local_sha256"]
    paths.add(weights)
    cases = {}
    for i in range(30):
        case = JRM / "data/ours_cohort" / f"p{i:02d}.pt"
        stat = case.stat()
        cases[str(case.relative_to(ROOT))] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    manifest = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %z"), patients=list(range(30)),
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)},
        cases=cases, official_weights=verification,
        protocol=dict(views=360, volume=[224]*3, gamma=10000., angle_batch=36, prior_zflip=True,
                      inference_seed=42, update_schedule="released", prior_calls=100,
                      image_updates=[15]*10+[10]*90, motion_updates=[10]*10+[5]*90,
                      motion_control_points=30, simulated_motion="Akima 10 mm/10 deg peak-to-peak",
                      motion_seeds=list(range(1000,1030))),
        scope="Released checkpoint evaluation at 360 views with restored default gamma=10000; historical gamma=33000 results remain separate. Not a weight-only causal ablation.",
        training_overlap="Public training patient identities unavailable; disjointness from our test30 unverified.",
        history="Initial zero pose plus all100 completed sampling updates, original affines and converted poses.",
        timing="Instrumented full-process inference and sampler times; scoring separately timed; contention tracked.",
        existing_public_p14="Preserved separately: prior diagnostic used paper update counts and has no pose history.",
        current_manuscript="Retains original retrained baseline until complete replacement is reviewed.")
    save(path, manifest)
    return manifest


def verify(manifest):
    for rel, sha in manifest["source_sha256"].items():
        if digest(ROOT / rel) != sha:
            raise RuntimeError(f"Frozen source/input changed: {rel}")
    for rel, old in manifest["cases"].items():
        stat = (ROOT / rel).stat()
        if (stat.st_size, stat.st_mtime_ns) != (old["bytes"], old["mtime_ns"]):
            raise RuntimeError(f"Frozen exchange case changed: {rel}")


def wait_gpu(patient, phase):
    last = None
    quiet = 0
    while quiet < 2:
        ids = gpu_pids()
        if ids != last:
            state("waiting_for_gpu0", patient=patient, next_phase=phase, other_compute_pids=sorted(ids))
            last = ids
        quiet = quiet + 1 if not ids else 0
        time.sleep(10 if not ids else 20)


def report():
    with (RUN / "reporting.log").open("a") as log:
        subprocess.run([FLOW_PY, str(REPORT_SCRIPT), "--run-dir", str(RUN), "--report"],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)


def measured(command, patient, phase, inputs, manifest):
    wait_gpu(patient, phase)
    verify(manifest)
    path = RUN / "jobs" / patient / f"{phase}.json"
    if path.exists():
        raise RuntimeError(f"An earlier attempt exists: {path}")
    info = dict(command=command, cwd=str(ROOT), gpu=0, start_unix=time.time(), **inputs)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    extra = set()
    with (RUN / f"{patient}_{phase}.log").open("w") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        info["pid"] = proc.pid
        save(path, info)
        state("running", patient=patient, phase=phase, worker_pid=proc.pid)
        progress_seen = -1
        try:
            while proc.poll() is None:
                extra |= gpu_pids() - {proc.pid}
                progress = RUN / "traces" / patient / "progress.json"
                if phase == "inference" and progress.exists():
                    pr = json.loads(progress.read_text())
                    step = pr["completed_steps"]
                    if step != progress_seen:
                        state("running", patient=patient, phase=phase, worker_pid=proc.pid,
                              completed_steps=step, rpe_zero_mean_mm=pr["rpe_zero_mean_mm"],
                              other_compute_pids=sorted(extra))
                        if step > 0 and (step // 5 != max(progress_seen,0) // 5 or step == 100):
                            report()
                        progress_seen = step
                time.sleep(15)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()
            raise
        finally:
            info.update(returncode=proc.poll(), end_unix=time.time(),
                        elapsed_seconds=time.time()-info["start_unix"],
                        isolated_gpu=not extra, concurrent_compute_pids=sorted(extra))
            save(path, info)
    if proc.returncode:
        raise RuntimeError(f"{patient} {phase} failed with {proc.returncode}; preserve logs and partial trace.")
    return info


def main():
    RUN.mkdir(exist_ok=True)
    with (RUN / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = make_manifest()
        verify(manifest)
        completed = []
        for i in manifest["patients"]:
            tag = f"p{i:02d}"
            ip = RUN / "jobs" / tag / "inference.json"
            result = RUN / "recon" / f"{tag}_result.pt"
            progress = RUN / "traces" / tag / "progress.json"
            if ip.exists():
                job = json.loads(ip.read_text())
                if job.get("returncode") != 0 or not result.exists() or not progress.exists():
                    raise RuntimeError(f"Existing incomplete/failed inference for {tag}; inspect before retry.")
                assert json.loads(progress.read_text())["complete"]
            else:
                if result.exists() or progress.exists():
                    raise RuntimeError(f"Untracked artifacts for {tag}; refusing overwrite.")
                verify(manifest)
                case = JRM / "data/ours_cohort" / f"{tag}.pt"
                measured([JRM_PY, "-u", str(CASE_SCRIPT), "--patient", str(i), "--run-dir", str(RUN)],
                         tag, "inference", dict(case_sha256=digest(case)), manifest)
                verify(manifest)
                assert result.exists() and json.loads(progress.read_text())["complete"]
            sp = RUN / "scores" / f"{tag}.json"
            sj = RUN / "jobs" / tag / "scoring.json"
            if sp.exists():
                assert sj.exists() and json.loads(sj.read_text()).get("returncode") == 0
            else:
                verify(manifest)
                measured([FLOW_PY, "-u", str(REPORT_SCRIPT), "--run-dir", str(RUN), "--score", str(i)],
                         tag, "scoring", {}, manifest)
                verify(manifest)
                assert sp.exists()
            completed.append(tag)
            report()
            state("patient_complete", patient=tag, completed_patients=completed, expected_patients=30)
        state("complete", completed_patients=completed, report=str(RUN / "report.md"),
              next_action="Review full-cohort results and update manuscript baseline provenance, tables and figures together.")


if __name__ == "__main__":
    def stop(signum, frame):
        raise SystemExit(f"signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except BaseException as error:
        state("stopped_on_error", reason=f"{type(error).__name__}: {error}")
        raise
