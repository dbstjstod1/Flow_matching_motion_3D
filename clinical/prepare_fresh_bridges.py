"""Freeze unseen synthetic-motion patches using the original clinical operator.

Training anatomy and original source provenance are retained. Only deterministic
patches and the whole-ROI context are saved: full bridge volumes stay transient.
Reservations are independent of the training bank; future random collisions are
not programmatically excluded by the running trainer and are stated explicitly.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import time

import torch

from .bridge_bank import _validate_payload
from .evaluate_fixed_bridges import FORMAT, TIME_BINS, extract_patches
from .model import ModelConfig
from .online_bridge import OnlineBridgeSource
from .train import atomic_json, atomic_write, file_sha256
from .train_cached import read_checkpoint
from .train_online import canonical_sha256


SCOPE = ("Unseen synthetic motion/time seeds on training normal anatomy at dataset creation; "
         "not held-out patients, clinical ground truth, or a prospective clinical validation")
RESERVATION_FORMAT = "clinical_fm3d.fixed-fresh-motion-reservation.v1"
_DRAW_NAME = re.compile(r"^draw_(\d{19})\.(?:json|ready\.json|meta\.json|pt)$")


def case_and_time(case_ids, draw_seed):
    """Exactly reproduce the original source's first two CPU RNG operations."""
    generator = torch.Generator(device="cpu").manual_seed(draw_seed)
    cid = case_ids[int(torch.randint(len(case_ids), (), generator=generator))]
    return cid, float(torch.rand(1, generator=generator)[0])


def plan_draws(case_ids, excluded, *, seed=20261020, entries_per_case=1):
    if entries_per_case not in (1, 3):
        raise ValueError("Use one balanced-time draw or all three time bins per case")
    if (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63
            or not case_ids or len(case_ids) != len(set(case_ids))):
        raise ValueError("Seed and unique case identifiers must be valid")
    rng, used, result = random.Random(seed), set(excluded), []
    for index, cid in enumerate(case_ids):
        bins = TIME_BINS if entries_per_case == 3 else [TIME_BINS[index % len(TIME_BINS)]]
        for label, lo, hi in bins:
            for _ in range(100000):
                draw_seed = rng.randrange(2**63)
                if draw_seed in used:
                    continue
                actual_cid, actual_time = case_and_time(case_ids, draw_seed)
                if actual_cid == cid and lo <= actual_time < hi:
                    result.append({"case_id": cid, "draw_seed": draw_seed,
                                   "requested_time_bin": label, "time": actual_time})
                    used.add(draw_seed)
                    break
            else:
                raise RuntimeError("Could not reserve a fresh draw for the requested case/time bin")
    return result


def _collect_record_seeds(record, seeds):
    """Accept only actual bridge identity fields, never the cached-selection RNG."""
    for key in ("draw_seed", "actual_motion_draw_seed"):
        value = record.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**63:
            seeds.add(value)
    for key in ("cache_draw_seeds", "pending_draw_seeds", "active_draw_seeds"):
        for value in record.get(key, []):
            if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**63:
                seeds.add(value)


def collect_seen_seeds(bank_dir, checkpoint, history_paths=()):
    """Read requests, published entries, producer history and training snapshots."""
    root, seeds, evidence = Path(bank_dir), set(), []
    for directory in ("entries", "requests", "failures"):
        for path in (root / directory).glob("draw_*"):
            match = _DRAW_NAME.match(path.name)
            if match:
                seeds.add(int(match.group(1)))
    state = checkpoint.get("training_state", {})
    bank = state.get("bank_state", {})
    _collect_record_seeds(bank, seeds)
    for record in bank.get("entries", []) + bank.get("active_records", []) + state.get("cache_recipes", []):
        _collect_record_seeds(record, seeds)
    for record in state.get("history", []):
        _collect_record_seeds(record, seeds)
    paths = list(dict.fromkeys(Path(path).resolve() for path in history_paths))
    for path in paths:
        if not path.exists():
            continue
        contents = path.read_bytes()
        parsed = 0
        for line in contents.splitlines():
            try:
                record = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                # A concurrently written final JSONL line is also covered by queued jobs.
                continue
            if isinstance(record, dict):
                _collect_record_seeds(record, seeds)
                parsed += 1
        evidence.append({"path": str(path), "snapshot_bytes": len(contents), "records": parsed,
                         "snapshot_sha256": hashlib.sha256(contents).hexdigest()})
    return seeds, evidence


def build(args):
    if args.patches_per_entry < 1 or not 0 < args.min_mask_fraction <= 1:
        raise ValueError("Patch count and FOV support fraction must be positive")
    if args.threads < 1:
        raise ValueError("CPU thread count must be positive")
    torch.set_num_threads(args.threads)
    output, bank_dir = Path(args.output).resolve(), Path(args.bank_dir).resolve()
    checkpoint, checkpoint_sha = read_checkpoint(args.checkpoint)
    worker = json.loads((bank_dir / "worker.json").read_text())
    provenance = checkpoint["provenance"]
    config = ModelConfig(**checkpoint["model_config"])
    case_ids = tuple(provenance["training_case_ids"])
    histories = [bank_dir.parent / "producer.log", bank_dir.parent / "training.log",
                 bank_dir.parent / "pilot_training.log", Path(args.checkpoint).resolve().parent / "history.jsonl",
                 Path(worker["source"]["work_dir"]).resolve().parent / "training.log"]
    histories.extend(Path(path) for path in args.training_history)
    excluded, evidence = collect_seen_seeds(bank_dir, checkpoint, histories)
    planned = plan_draws(case_ids, excluded, seed=args.seed, entries_per_case=args.entries_per_case)
    output.mkdir(parents=True, exist_ok=False)
    reservation = {"format": RESERVATION_FORMAT, "scope": SCOPE,
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "snapshot_step": int(checkpoint["step"]), "snapshot_checkpoint_sha256": checkpoint_sha,
        "source_sha256": worker["expected_source_sha256"], "excluded_draw_seeds_count": len(excluded),
        "excluded_draw_seeds_sha256": canonical_sha256(sorted(excluded)), "history_snapshots": evidence,
        "draws": planned, "future_training_exclusion_enforced": False,
        "reservation_note": ("Stored outside the training bank; never submitted as training jobs. "
            "Current queued and historical training seeds are excluded and checked again after generation. "
            "The unchanged trainer does not read this reservation; a future random seed collision is possible.")}
    atomic_json(output / "reservation.json", reservation)
    dataset = {"format": FORMAT, "scope": SCOPE, "model_config": asdict(config),
        "snapshot_checkpoint_sha256": checkpoint_sha, "snapshot_step": int(checkpoint["step"]),
        "patch_seed": args.seed, "minimum_mask_fraction": args.min_mask_fraction,
        "entries": [], "patches": [], "generation_kind": "fresh original-operator draws outside training bank",
        "reservation": reservation}
    source = None
    started = time.monotonic()
    try:
        source = OnlineBridgeSource(**worker["source"], device=args.device)
        source.prepare_seeds()
        if (source.provenance != provenance["online_source_provenance"]
                or canonical_sha256(source.provenance) != worker["expected_source_sha256"]):
            raise ValueError("Fresh validation source differs from the training checkpoint/producer")
        if tuple(source.case_ids) != case_ids:
            raise ValueError("Checkpoint case order differs from the original draw RNG contract")
        dataset.update(source_provenance=source.provenance,
                       source_sha256=canonical_sha256(source.provenance),
                       volume_shape_zyx=list(source._roi.mask.shape))
        rng = torch.Generator(device="cpu").manual_seed(args.seed)
        for selection in planned:
            seed = selection["draw_seed"]
            entry_started = time.monotonic()
            current_excluded, _ = collect_seen_seeds(bank_dir, checkpoint, histories)
            if seed in current_excluded:
                raise ValueError("Reserved motion seed appeared in training before validation generation")
            print(json.dumps({"phase": "fresh_bridge_start", **selection,
                              "index": len(dataset["entries"])+1, "total": len(planned)}), flush=True)
            payload = source.draw(seed)
            _validate_payload(payload, source, seed, has_mask=True)
            if payload["case_id"] != selection["case_id"] or float(payload["time"][0]) != selection["time"]:
                raise ValueError("Actual operator draw does not reproduce the reserved case/time RNG")
            context, patches = extract_patches(payload, config, provenance, rng,
                count=args.patches_per_entry, minimum_fraction=args.min_mask_fraction)
            theta = payload["theta_mm_rad"][0]
            peak = theta.amax(0)-theta.amin(0)
            entry = {**selection, "actual_time_bin": selection["requested_time_bin"],
                "requested_bin_available": True, "signature": payload["metadata"]["draw_signature"],
                "context": context, "translation_peak_to_peak_mm": peak[:3].tolist(),
                "rotation_peak_to_peak_deg": torch.rad2deg(peak[3:]).tolist(),
                "unseen_training_draw_seed_at_generation": True,
                "full_bridge_saved": False}
            for patch in patches:
                patch["entry_index"] = len(dataset["entries"])
            dataset["entries"].append(entry)
            dataset["patches"].extend(patches)
            del payload, theta, peak
            source.release_gpu()
            print(json.dumps({"phase": "fresh_patches_ready", "case_id": selection["case_id"],
                "entries": len(dataset["entries"]), "patches": len(dataset["patches"]),
                "seconds": time.monotonic()-entry_started}), flush=True)
        final_excluded, final_evidence = collect_seen_seeds(bank_dir, checkpoint, histories)
        if final_excluded & {selection["draw_seed"] for selection in planned}:
            raise ValueError("Reserved validation motion appeared in training during generation")
        dataset["reservation"].update(final_exclusion_check_utc=datetime.now(timezone.utc).isoformat(),
                                      final_excluded_draw_seeds_count=len(final_excluded),
                                      final_history_snapshots=final_evidence)
        atomic_write(output / "dataset.pt", lambda stream: torch.save(dataset, stream))
        manifest = {"format": FORMAT, "scope": SCOPE, "dataset_sha256": file_sha256(output / "dataset.pt"),
            "source_sha256": dataset["source_sha256"], "snapshot_step": dataset["snapshot_step"],
            "snapshot_checkpoint_sha256": checkpoint_sha, "model_config": dataset["model_config"],
            "patch_seed": args.seed, "patches": len(dataset["patches"]),
            "entries": [{key: value for key,value in entry.items() if key != "context"} for entry in dataset["entries"]],
            "patch_coordinates": [{"entry_index": patch["entry_index"], "coords_zyx": patch["coords_zyx"]}
                                  for patch in dataset["patches"]],
            "reservation": dataset["reservation"], "generation_seconds": time.monotonic()-started,
            "full_bridge_volumes_saved": False, "generation_device": args.device}
        atomic_json(output / "manifest.json", manifest)
        atomic_json(output / "reservation.json", dataset["reservation"])
        return manifest
    finally:
        if source is not None:
            source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bank-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--entries-per-case", type=int, choices=(1, 3), default=1,
                        help="1: rotate three time bins across cases; 3: all three bins for each case")
    parser.add_argument("--patches-per-entry", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--min-mask-fraction", type=float, default=.9)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--training-history", action="append", default=[],
                        help="Additional JSONL actual-draw history to exclude; may repeat")
    args = parser.parse_args()
    report = build(args)
    print(json.dumps({"phase": "fresh_dataset_saved", "dataset": str(Path(args.output)/"dataset.pt"),
                      "entries": len(report["entries"]), "patches": report["patches"]}), flush=True)


if __name__ == "__main__":
    main()
