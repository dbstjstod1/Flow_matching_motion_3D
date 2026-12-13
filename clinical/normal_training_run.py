"""Prepare gated normal-only native-FOV ROI bridges, then launch GPU training.

Run in a detached process after the cohort gates and ROI code tests complete.
All child GPU work is restricted to the selected physical GPU by the launcher.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def source_hashes():
    paths = [*Path("clinical").glob("*.py"), Path("fm3d/prior_patch.py"), Path("fm3d/unet_3d.py")]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--patch", type=int, default=64)
    p.add_argument("--patches", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261019)
    p.add_argument("--require-all-cases", action="store_true",
                   help="Stop if any requested normal case lacks training qualification")
    args = p.parse_args()
    if min(args.draws, args.steps, args.patch, args.patches) < 1:
        raise ValueError("Draws, steps and patch dimensions must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("Launch this requested run with CUDA_VISIBLE_DEVICES=0")
    root, output = Path(args.root).resolve(), Path(args.output).resolve()
    state_path = root / "pipeline_status.json"
    if state_path.exists() or output.exists():
        raise FileExistsError("Choose new pipeline and model output paths")
    gates = json.loads((root / "gates/status.json").read_text())
    split = json.loads((root / "normal_only_split.json").read_text())
    candidates = [r["case_id"] for r in split["cases"]]
    if gates["status"] not in {"passed", "blocked"} or set(gates["cases"]) != set(candidates):
        raise ValueError("All normal candidate gates must finish before launching")
    accepted = [cid for cid in candidates if gates["cases"][cid]["status"] == "passed"]
    excluded = {cid: gates["cases"][cid] for cid in candidates if cid not in accepted}
    if args.require_all_cases and excluded:
        raise ValueError(f"Requested all normal cases, but qualifications failed: {sorted(excluded)}")
    if not accepted:
        raise ValueError("No normal cases passed reconstruction validation")
    split["cases"] = [r for r in split["cases"] if r["case_id"] in accepted]
    split["excluded_normal_cases"] = excluded
    split["note"] += " Full-resolution synthetic-training qualification is required for every selected case."
    split_path = root / "training_split.json"
    if split_path.exists():
        raise FileExistsError(split_path)
    atomic_json(split_path, split)
    cache_dir = root / "cache"
    cache_dir.mkdir(exist_ok=False)
    state = {"schema": "clinical_fm3d.normal-training-pipeline.v1", "status": "running",
             "phase": "preparing", "pid": os.getpid(), "physical_gpu": 0,
             "started_utc": datetime.now(timezone.utc).isoformat(),
             "normal_candidate_case_ids": candidates, "training_case_ids": accepted,
             "excluded_normal_cases": excluded, "completed_caches": [],
             "configuration": {"draws_per_case": args.draws, "stratified_times": True,
                               "steps": args.steps, "patch": args.patch, "patches": args.patches,
                               "base": 32, "lr": 1e-4, "mu_scale": .02,
                               "motion": "Akima10, Thies amplitude sampling up to5mm/5deg",
                               "prior_roi": "native physical grid; CBCT FOV; saved z[0:320]",
                               "operator": "full-support isotropic full-resolution, all views and detector",
                               "seed": args.seed,
                               "initialization": "fresh model and optimizer; no checkpoint resume",
                               "training_qualification": "purpose-specific; measured residual retained as diagnostic"},
             "training_output": str(output), "source_sha256": source_hashes()}

    def save():
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(state_path, state)

    def child(command, log):
        if source_hashes() != state["source_sha256"]:
            raise RuntimeError("Clinical learning implementation changed after launch")
        with log.open("x") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            state["child_pid"] = process.pid
            state["active_command"] = command
            state["active_log"] = str(log)
            save()
            code = process.wait()
        if code:
            raise RuntimeError(f"Child exited {code}; see {log}")

    try:
        save()
        for index, cid in enumerate(accepted):
            state["active_case"] = cid
            cache = cache_dir / f"{cid}.pt"
            command = [sys.executable, "-u", "-m", "clinical.prepare", "--case", cid,
                       "--gate", gates["cases"][cid]["gate_report"], "--split", str(split_path),
                       "--out", str(cache), "--draws", str(args.draws), "--seed", str(args.seed+1009*index),
                       "--device", "cuda:0", "--nodes", "10", "--trans-mm-p2p", "5", "--rot-deg-p2p", "5",
                       "--roi-native-top320", "--stratified-times"]
            print(json.dumps({"phase": "preparing", "case": cid, "draws": args.draws}), flush=True)
            child(command, root / f"prepare_{cid}.log")
            state["completed_caches"].append({"case_id": cid, "path": str(cache), "bytes": cache.stat().st_size})
            save()
        state.pop("active_case", None)
        state["phase"] = "training"
        command = [sys.executable, "-u", "-m", "clinical.train", "--cache-dir", str(cache_dir),
                   "--split", str(split_path), "--output", str(output), "--mu-scale", "0.02",
                   "--patch", str(args.patch), "--base", "32", "--steps", str(args.steps),
                   "--patches", str(args.patches), "--lr", "0.0001", "--seed", str(args.seed),
                   "--device", "cuda:0", "--log-every", "20", "--save-every", "100"]
        print(json.dumps({"phase": "training", "cases": accepted, "steps": args.steps}), flush=True)
        child(command, root / "training.log")
        state.update(status="completed", phase="completed")
        save()
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__ == "__main__":
    main()
