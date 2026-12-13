"""Run full-resolution synthetic-training qualifications for a normal-only split."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from .data import case_fingerprint, close_case, load_case, require_gate
from .train import validate_split


def write_status(path, value):
    value["updated_utc"] = datetime.now(timezone.utc).isoformat()
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--package", default="data/motion3d_dataset")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--volume-bin", type=int, default=1,
                   help="isotropic reconstruction grid bin for the whole cohort (1 = native full resolution)")
    args = p.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    rows = validate_split(json.loads(Path(args.split).read_text()))
    if any(row["split"] != "train" for row in rows.values()):
        raise ValueError("This run requires a normal-only training split")
    fingerprints = {}
    for cid in rows:
        sample = load_case(args.package, cid)
        try:
            if int(sample["label"]) != 0:
                raise ValueError(f"Non-normal case in training cohort: {cid}")
            fingerprints[cid] = case_fingerprint(sample)
        finally:
            close_case(sample)
    status = {"schema": "clinical_fm3d.normal-cohort-gates.v1", "status": "running",
              "pid": os.getpid(), "device": args.device, "case_ids": list(rows), "cases": {}}
    status_path = root / "status.json"
    write_status(status_path, status)
    for cid in rows:
        status["active_case"] = cid
        write_status(status_path, status)
        gate_path = root / cid / "gate.json"
        command = [sys.executable, "-u", "-m", "clinical.gate", "--package", args.package,
                   "--case", cid, "--out", str(gate_path.parent), "--device", args.device,
                   "--backend", "leap", "--fdk-mode", "source_native", "--grid-policy", "isotropic",
                   "--volume-bin", str(args.volume_bin), "--detector-bin", "1", "--view-stride", "1",
                   "--purpose", "training",
                   "--convention", f"data/clinical_validation/conventions/{cid}.source.json"]
        print(json.dumps({"case": cid, "stage": "full_resolution_gate", "purpose": "training",
                          "device": args.device}), flush=True)
        with (root / f"{cid}.log").open("x") as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
        record = {"gate_report": str(gate_path), "reused": False, "returncode": code,
                  "purpose": "training"}
        try:
            gate = require_gate(gate_path, cid, fingerprints[cid], purpose="training")
            if gate["settings"]["volume_bin"] != args.volume_bin:
                raise ValueError("Full-resolution gate required")
            record.update(status="passed", reference=gate["native_reference_comparison"],
                          projection=gate["projection_consistency"])
        except (ValueError, RuntimeError, OSError) as exc:
            record.update(status="blocked", error=str(exc))
        status["cases"][cid] = record
        print(json.dumps({"case": cid, **record}), flush=True)
        write_status(status_path, status)
    status.pop("active_case", None)
    status["status"] = "passed" if all(r["status"] == "passed" for r in status["cases"].values()) else "blocked"
    write_status(status_path, status)
    if status["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
