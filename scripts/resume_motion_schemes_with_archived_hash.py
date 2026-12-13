"""Finish the two spline arms, reusing the existing 30-patient hash control.

Wait for the original queue's current child to finish before handing off its lock.
Frozen experiment code, selections, archived controls and completed runs are preserved.
"""
from pathlib import Path
import datetime
import fcntl
import json
import os
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_motion_scheme_ablation as driver

OUT = ROOT / "data/motion_scheme_ablation_20260908"
STATE = OUT / "reuse_status.json"
OLD_PID = 482060
SCHEMES = ("akima_gd", "bspline_rmsprop")


def status(state, **kwargs):
    row = dict(state=state, updated=datetime.datetime.now().astimezone().isoformat(),
               coordinator_pid=os.getpid(), gpu=1, hash_control_source="archived_main_cohort", **kwargs)
    driver.save(STATE, row)
    print(json.dumps(row), flush=True)


def original_running():
    path = Path(f"/proc/{OLD_PID}/cmdline")
    if not path.exists():
        return False
    command = path.read_bytes().split(b"\0")
    return str(ROOT / "scripts/run_motion_scheme_ablation.py").encode() in command


def handoff():
    status("waiting_for_current_run", original_coordinator_pid=OLD_PID)
    while original_running():
        current = json.loads((OUT / "status.json").read_text())
        safe = current["state"] in {"waiting_for_gpu1", "complete", "stopped_on_error"}
        if current["state"] == "running":
            path = OUT / current["job"] / "job.json"
            job = json.loads(path.read_text())
            # The old coordinator writes returncode only after its child has exited.
            safe = job.get("returncode") is not None
        if safe:
            if original_running():
                os.kill(OLD_PID, signal.SIGTERM)
            break
        time.sleep(0.2)
    deadline = time.monotonic() + 60
    while original_running():
        if time.monotonic() > deadline:
            raise RuntimeError("Original coordinator did not exit after the completed run; no new jobs launched.")
        time.sleep(0.2)


def main():
    if STATE.exists() and json.loads(STATE.read_text()).get("state") == "complete":
        return
    handoff()
    with (OUT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((OUT / "manifest.json").read_text())
        selection = json.loads((OUT / "selection.json").read_text())
        driver.check_sources(manifest)
        provenance = dict(
            created=datetime.datetime.now().astimezone().isoformat(),
            reason="User requested reuse of the existing hash-MLP cohort; redundant fresh hash test runs are auxiliary.",
            archived_control="data/fm3d_test30_databridge",
            test_patients=list(range(30)), continued_schemes=list(SCHEMES),
            original_manifest_sha256=driver.digest(OUT / "manifest.json"),
            frozen_selection_sha256=driver.digest(OUT / "selection.json"),
            continuation_script_sha256=driver.digest(Path(__file__)),
        )
        driver.save(OUT / "reuse_manifest.json", provenance)
        driver.save(OUT / "status.json", dict(
            state="continued_with_archived_hash_control",
            updated=datetime.datetime.now().astimezone().isoformat(),
            continued_status=str(STATE.relative_to(ROOT)),
            note="The current run was allowed to finish. Remaining fresh hash runs are omitted; spline runs continue.",
        ))
        driver.status = status
        status("continuing_splines", archived_hash_controls=30)
        for i in range(30):
            for scheme in SCHEMES:
                driver.run_job("test", scheme, selection[scheme]["lr"], i, manifest)
        status("complete", test_patients=30, completed_spline_runs=60, archived_hash_controls=30,
               final_report="docs/arxiv/codex_review/arxiv_by_codex/pending_motion_scheme_20260909/final_results.md")


def stop(*_):
    raise SystemExit("signal SIGTERM")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except BaseException as exc:
        status("stopped_on_error", error=repr(exc))
        raise
