"""Continue clinical FM training with a bounded, persistent float32 bridge bank.

The physical bridge and CQ500 optimizer are unchanged. Unlike online training,
the active cache reuses stored motion/time draws while a separate producer adds
fresh draws at a declared, slower cadence. This is an explicit sampling change.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .model import CHECKPOINT_FORMAT, ModelConfig, build_model, validate_volume_shape
from .train import atomic_json, atomic_write, file_sha256
from .train_online import (ONLINE_STATE_FORMAT, StopRequest, accumulated_update,
    canonical_sha256, cosine_lr, global_rng_state, prepare_entry, restore_global_rng,
    sample_plan, source_hashes as online_source_hashes, update_ema)

CACHED_STATE_FORMAT = "clinical_fm3d.cached-training-state.v1"


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    result = online_source_hashes()
    for name in ("clinical/train_cached.py", "clinical/bridge_bank.py"):
        result[name] = file_sha256(root / name)
    return result


def original_provenance(source):
    provenance = {key: copy.deepcopy(source[key]) for key in
        ("method", "split_sha256", "training_case_ids", "data_fingerprints",
         "acquisition_domains", "prior_domains", "roi_implementation_sha256",
         "network_domain_kind", "development_only")}
    provenance.update(bridge_source_kind="online_operator", online_source_provenance=source,
        online_source_sha256=canonical_sha256(source),
        target="synthetic-motion reconstruction tangent; no paired clinical clean ground truth")
    return provenance


def init_weights_record(path):
    """Identity of an external warm start (e.g. the CQ500 1 mm prior); None = random init."""
    if not path:
        return None
    path = Path(path).resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    kind = "ema" if isinstance(checkpoint, dict) and "ema" in checkpoint else "state_dict"
    if kind == "state_dict" and "state_dict" not in checkpoint:
        raise ValueError("Warm-start checkpoint must carry 'ema' (CQ500 trainer) or 'state_dict' (clinical) weights")
    return {"path": str(path), "sha256": file_sha256(path), "weights_kind": kind,
            "source_iter": checkpoint.get("iter", checkpoint.get("step")),
            "normalisation_note": "weights are reused as-is; the clinical ModelConfig mu_scale/mu_offset must reproduce the source net units"}


def load_init_weights(model, record):
    checkpoint = torch.load(record["path"], map_location="cpu", weights_only=False)
    weights = checkpoint[record["weights_kind"]]
    weights = {key.replace("_orig_mod.", ""): value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)


def original_identity(args, config, provenance, device):
    """Reconstruct every field required by the unmodified online trainer."""
    record = init_weights_record(getattr(args, "init_weights", None))
    extra = {"init_weights": record} if record is not None else {}
    return {**extra, "model_config": asdict(config), "provenance": provenance,
        "steps": args.steps, "batch": args.batch, "microbatch": args.microbatch,
        "cache": args.cache, "refresh": args.refresh, "seed": args.seed,
        "lr": args.lr, "lr_final": args.lr_final, "ema": args.ema,
        "amp": args.amp, "amp_dtype": "float16", "compile": args.compile,
        "grad_clip": args.grad_clip, "min_mask_fraction": args.min_mask_fraction,
        "optimizer": {"name": "AdamW", "betas": [.9, .95], "weight_decay": .01, "eps": 1e-8},
        "device_type": device.type, "training_sources": online_source_hashes(),
        "sampling": "uniform cache draw and supported patch; mixed batch; random slot replacement",
        "loss": "total supported-voxel MSE over the effective batch"}


def delivery_strategy(args):
    return {"format": "clinical_fm3d.persistent-bridge-delivery.v1",
        "storage_dtype": "float32", "max_bank_entries": args.max_bank_entries,
        "warm_entries_per_case": args.bank_min_per_case,
        "active_cache_entries": args.cache, "active_refresh_every_steps": args.refresh,
        "fresh_commit_every_steps": args.fresh_every, "producer_prefetch": args.prefetch,
        "bank_root": str(Path(args.bank_dir).resolve()),
        "bank_sampling": "uniform case, then uniform stored entry for that case",
        "fresh_sampling": "deterministic balanced case order; independent motion/time draw",
        "statistical_change": "stored draws may repeat; fresh motion/time is not regenerated at every active-cache refresh",
        "physics": "unchanged original analytic Joseph tangent and source-native FDK"}


def read_checkpoint(path):
    """Hash and load the same inode even if a producer atomically replaces path."""
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    return checkpoint, digest.hexdigest()


def require_continuation(checkpoint, expected_identity):
    state = checkpoint.get("training_state", {})
    if (checkpoint.get("format") != CHECKPOINT_FORMAT or checkpoint.get("smoke_only") is not False
            or checkpoint.get("weights_kind") != "ema" or state.get("format") != ONLINE_STATE_FORMAT
            or state.get("identity") != expected_identity
            or checkpoint.get("model_config") != expected_identity["model_config"]
            or checkpoint.get("provenance") != expected_identity["provenance"]):
        raise ValueError("Continuation requires the unchanged original online model, source/data, optimizer recipe and source hashes")
    return state


def run_training(args, *, source_factory=None, bank_factory=None):
    args.lowpass_sigma_mm = float(getattr(args, "lowpass_sigma_mm", 0.) or 0.)
    if (min(args.steps, args.batch, args.microbatch, args.cache, args.refresh, args.save_every,
            args.log_every, args.max_bank_entries, args.bank_min_per_case, args.fresh_every,
            args.prefetch, args.bank_wait_timeout) < 1 or args.microbatch > args.batch
            or not 0 <= args.min_mask_fraction <= 1 or not 0 <= args.ema < 1
            or not all(math.isfinite(v) for v in (args.lr, args.lr_final, args.grad_clip))
            or not 0 < args.lr_final <= args.lr or args.grad_clip < 0 or args.max_steps_this_run < 0
            or not math.isfinite(args.lowpass_sigma_mm) or args.lowpass_sigma_mm < 0
            or (args.resume and args.continue_from)):
        raise ValueError("Invalid cached training, schedule, bank or continuation settings")
    device = torch.device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("FP16 AMP requires CUDA; CPU tests must disable AMP")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no clinical training was started")
    config = ModelConfig(mu_scale=args.mu_scale, mu_offset=args.mu_offset, patch=args.patch, base=args.base)
    output = Path(args.output).resolve()
    if args.resume:
        if not (output / "clinical_last.pt").is_file():
            raise FileNotFoundError("Resume requires output/clinical_last.pt")
    else:
        output.mkdir(parents=True, exist_ok=False)
    import fcntl
    lock = (output / ".training.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError("Another process owns this cached training output")
    started, source, bank = time.monotonic(), None, None
    resume_accepted = not args.resume
    report = {"format": "clinical_fm3d.cached-training-report.v1", "status": "initializing",
        "requested_total_steps": args.steps, "completed_steps": 0,
        "clinical_correction_accuracy": "not measured; development synthetic-bridge training",
        "checkpoint": str(output / "clinical_last.pt")}

    def progress(phase, **details):
        update = {"phase": phase, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds_this_process": time.monotonic() - started, **details}
        report.update(phase=phase, progress=update)
        if resume_accepted:
            atomic_json(output / "training_report.json", report)
        print(json.dumps(update, allow_nan=False), flush=True)

    try:
        with StopRequest() as stop:
            if source_factory is None:
                from .online_bridge import OnlineBridgeSource
                source_factory = OnlineBridgeSource
            if bank_factory is None:
                from .bridge_bank import PersistentBridgeBank
                bank_factory = PersistentBridgeBank
            progress("qualifying_original_source")
            source_options = {"lowpass_sigma_mm": args.lowpass_sigma_mm} if args.lowpass_sigma_mm > 0 else {}
            if getattr(args, "network_grid", "native") != "native":
                source_options["network_grid"] = args.network_grid
                if getattr(args, "network_pad_z", 0):
                    source_options["network_pad_z"] = int(args.network_pad_z)
                if getattr(args, "network_extra_slices", 0):
                    source_options["network_extra_slices"] = int(args.network_extra_slices)
                if getattr(args, "network_center_z", False):
                    source_options["network_center_z"] = True
            if getattr(args, "bridge_mode", "synthetic_tangent") != "synthetic_tangent":
                source_options["bridge_mode"] = args.bridge_mode
            source = source_factory(package=args.package, split_path=args.split, gates_path=args.gates,
                work_dir=args.seed_cache, device="cpu", seed=args.seed,
                trans_mm=args.trans_mm, rot_deg=args.rot_deg, nodes=args.nodes, **source_options)
            source.prepare_seeds()
            source.release_gpu()
            source_provenance = source.provenance
            provenance = original_provenance(source_provenance)
            if (not provenance["training_case_ids"] or len(provenance["prior_domains"]) != 1
                    or provenance["method"] not in ("data_tangent_analytic", "measured_fdk_tangent_exact")):
                raise ValueError("Cached training requires qualified cases and one native prior domain")
            validate_volume_shape(provenance["prior_domains"][0]["volume_shape_zyx"], config)
            expected_original = original_identity(args, config, provenance, device)
            state, previous, lineage = None, None, None
            if args.continue_from:
                previous, parent_sha = read_checkpoint(args.continue_from)
                state = require_continuation(previous, expected_original)
                lineage = {"format": "clinical_fm3d.training-continuation.v1",
                    "parent_checkpoint": str(Path(args.continue_from).resolve()),
                    "parent_checkpoint_sha256": parent_sha, "parent_step": int(previous["step"]),
                    "parent_training_identity_sha256": canonical_sha256(state["identity"]),
                    "preserved": ["raw_model", "ema", "optimizer", "scaler", "completed_step",
                        "cosine_schedule", "sample_rng", "draw_rng", "global_rng", "history", "case_counts", "active_cache_recipes"],
                    "changed": "persistent balanced bank delivery with independently scheduled fresh bridge generation"}
            elif args.resume:
                previous, _ = read_checkpoint(output / "clinical_last.pt")
                state = previous.get("training_state", {})
                lineage = state.get("continuation")
            strategy = delivery_strategy(args)
            provenance.update(bridge_delivery=strategy, continuation=lineage)
            identity = copy.deepcopy(expected_original)
            identity.update(provenance=provenance, training_sources=source_hashes(),
                sampling="uniform supported patches from active cache; balanced persistent-bank draws; ordered fresh commits",
                bridge_delivery=strategy)
            if args.resume and (previous.get("format") != CHECKPOINT_FORMAT
                    or previous.get("smoke_only") is not False or previous.get("weights_kind") != "ema"
                    or state.get("format") != CACHED_STATE_FORMAT or state.get("identity") != identity
                    or previous.get("model_config") != asdict(config) or previous.get("provenance") != provenance):
                raise ValueError("Cached resume model, source/data, schedule, bank or training implementation changed")
            report.update(model_config=asdict(config), provenance=provenance, resume_identity=identity,
                          save_every=args.save_every, log_every=args.log_every, continuation=lineage)
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            sample_rng = torch.Generator().manual_seed(args.seed + 1)
            draw_rng = torch.Generator().manual_seed(args.seed + 2)
            model = build_model(config, device).train()
            if identity.get("init_weights") and state is None:
                load_init_weights(model, identity["init_weights"])
                progress("warm_start_loaded", source=identity["init_weights"]["path"],
                         source_iter=identity["init_weights"]["source_iter"])
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .95), weight_decay=.01)
            scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
            completed = checkpoint_step = successful = skipped_count = refresh_count = fresh_commits = 0
            previous_seconds = 0.
            history, cache = [], []
            timings = {"fresh_commit_seconds": 0., "producer_wait_seconds": 0.,
                       "cached_refresh_seconds": 0., "optimization_seconds": 0., "timed_updates": 0}
            patch_counts = {cid: 0 for cid in provenance["training_case_ids"]}
            original_draw_counts, delivery_counts = dict(patch_counts), dict(patch_counts)
            if state is not None:
                model.load_state_dict(state["raw_state_dict"], strict=True)
                ema.load_state_dict(previous["state_dict"], strict=True)
                optimizer.load_state_dict(state["optimizer"])
                scaler.load_state_dict(state["scaler"])
                completed = checkpoint_step = int(previous["step"])
                successful, skipped_count = state["successful_updates"], state["skipped_updates"]
                refresh_count = state["refresh_count"]
                previous_seconds, history = float(state["elapsed_seconds"]), list(state["history"])
                patch_counts = dict(state["patch_samples_per_case"])
                original_draw_counts = dict(state["draws_per_case"])
                delivery_counts = dict(state.get("cached_deliveries_per_case", delivery_counts))
                fresh_commits = int(state.get("bank_fresh_commits", 0))
                timings.update(state.get("timing_totals", {}))
                if not 0 <= completed <= args.steps or len(state["cache_recipes"]) != args.cache:
                    raise ValueError("Checkpoint step or active cache size is inconsistent")
            bank = bank_factory(source, args.bank_dir, max_entries=args.max_bank_entries,
                min_per_case=args.bank_min_per_case, fresh_every=args.fresh_every,
                prefetch=args.prefetch, seed=args.seed, wait_timeout=args.bank_wait_timeout)
            if args.resume:
                progress("restoring_persistent_bank", completed_steps=completed)
                bank.restore(state["bank_state"])
            else:
                progress("preparing_persistent_bank", completed_steps=completed,
                         warm_entries_per_case=args.bank_min_per_case)
                parent_seeds = [r["draw_seed"] for r in state["cache_recipes"]] if state is not None else []
                bank.set_active_draw_seeds(parent_seeds)
                bank.prepare(parent_draw_seeds=parent_seeds)

            def from_payload(payload):
                seed = payload["metadata"]["draw_signature"]["draw_seed"]
                return prepare_entry(payload, config, provenance, seed)

            if state is None:
                for _ in range(args.cache):
                    selection_seed = int(torch.randint(0, 2**63-1, (), generator=draw_rng))
                    entry = from_payload(bank.draw_cached(selection_seed))
                    cache.append(entry)
                    delivery_counts[entry["payload"]["case_id"]] += 1
            else:
                for recipe in state["cache_recipes"]:
                    entry = from_payload(bank.get(recipe["draw_seed"]))
                    if entry["recipe"] != recipe:
                        raise ValueError("Stored active bridge identity differs from the checkpoint")
                    cache.append(entry)
                sample_rng.set_state(state["sample_rng"].cpu())
                draw_rng.set_state(state["draw_rng"].cpu())
                restore_global_rng(state["global_rng"], device)
            bank.set_active_draw_seeds([c["recipe"]["draw_seed"] for c in cache])
            resume_accepted = True
            network = torch.compile(model) if args.compile else model
            history_path = output / "history.jsonl"
            atomic_write(history_path, lambda stream: stream.write(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in history).encode()))
            started_at_step = completed

            def publish(status):
                nonlocal checkpoint_step
                if source_hashes() != identity["training_sources"]:
                    raise RuntimeError("Cached training implementation changed; checkpoint not replaced")
                elapsed = previous_seconds + time.monotonic() - started
                bank_state = bank.snapshot_state()
                train_state = {"format": CACHED_STATE_FORMAT, "identity": identity,
                    "raw_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "sample_rng": sample_rng.get_state(), "draw_rng": draw_rng.get_state(),
                    "global_rng": global_rng_state(device), "cache_recipes": [c["recipe"] for c in cache],
                    "refresh_count": refresh_count, "successful_updates": successful, "skipped_updates": skipped_count,
                    "history": history, "patch_samples_per_case": patch_counts,
                    "draws_per_case": original_draw_counts, "cached_deliveries_per_case": delivery_counts,
                    "bank_fresh_commits": fresh_commits, "bank_state": bank_state,
                    "continuation": lineage, "elapsed_seconds": elapsed, "timing_totals": timings}
                payload = {"format": CHECKPOINT_FORMAT, "model_config": asdict(config),
                    "state_dict": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                    "step": completed, "smoke_only": False, "provenance": provenance,
                    "weights_kind": "ema", "training_state": train_state}
                atomic_write(output / "clinical_last.pt", lambda stream: torch.save(payload, stream))
                checkpoint_step = completed
                bank.checkpoint_committed(bank_state, active_draw_seeds=[c["recipe"]["draw_seed"] for c in cache])
                report.update(status=status, phase="training" if status == "running" else status,
                    completed_steps=completed, last_checkpoint_step=checkpoint_step,
                    successful_optimizer_updates=successful, skipped_optimizer_updates=skipped_count,
                    elapsed_seconds=elapsed, patch_samples_per_case=patch_counts,
                    draws_per_case=original_draw_counts, cached_deliveries_per_case=delivery_counts,
                    draw_count_semantics="draws_per_case preserves original online-generated counts; cached deliveries are counted separately",
                    rolling_cache=[c["recipe"] for c in cache], refresh_count=refresh_count,
                    bank_fresh_commits=fresh_commits, last_history=history[-1] if history else None,
                    timing_totals=timings, stop_signal=stop.signum)
                atomic_json(output / "training_report.json", report)

            # Commit a reviewable migration before taking its first optimizer step.
            if not args.resume:
                publish("initialized")
            report.update(status="running", completed_steps=completed, last_checkpoint_step=checkpoint_step)
            progress("training", completed_steps=completed, effective_batch=args.batch,
                     microbatch=args.microbatch, patch=config.patch)
            with history_path.open("a", buffering=1) as log:
                for step in range(completed + 1, args.steps + 1):
                    if (stop.signum is not None or args.initialize_only
                            or (args.max_steps_this_run and completed-started_at_step >= args.max_steps_this_run)):
                        break
                    if step % args.fresh_every == 0:
                        fresh_started = time.monotonic()
                        progress("committing_fresh_bridge", completed_steps=completed)
                        commit = bank.advance(step)
                        commit_seconds = time.monotonic()-fresh_started
                        timings["fresh_commit_seconds"] += commit_seconds
                        timings["producer_wait_seconds"] += float((commit or {}).get("producer_wait_seconds", 0.))
                        fresh_commits += 1
                        progress("training", completed_steps=completed, bank_fresh_commits=fresh_commits,
                                 fresh_commit_seconds=commit_seconds,
                                 producer_wait_seconds=float((commit or {}).get("producer_wait_seconds", 0.)))
                    if step % args.refresh == 0:
                        draw_started = time.monotonic()
                        slot = int(torch.randint(len(cache), (), generator=sample_rng))
                        selection_seed = int(torch.randint(0, 2**63-1, (), generator=draw_rng))
                        entry = from_payload(bank.draw_cached(selection_seed))
                        cache[slot] = entry
                        bank.set_active_draw_seeds([c["recipe"]["draw_seed"] for c in cache])
                        delivery_counts[entry["payload"]["case_id"]] += 1
                        refresh_count += 1
                        refresh_seconds = time.monotonic()-draw_started
                        timings["cached_refresh_seconds"] += refresh_seconds
                        progress("training", completed_steps=completed, refreshed_slot=slot,
                            case_id=entry["payload"]["case_id"], draw_seed=entry["recipe"]["draw_seed"],
                            bank_selection_seed=selection_seed, refresh_duration_seconds=refresh_seconds)
                    lr = cosine_lr(step, args.steps, args.lr, args.lr_final)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    update_started = time.monotonic()
                    plan, total_valid = sample_plan(cache, config, sample_rng, args.batch, args.min_mask_fraction)
                    stats = accumulated_update(model, network, optimizer, scaler, cache, plan, total_valid,
                        config, device, micro_size=args.microbatch, amp=args.amp, amp_dtype=torch.float16,
                        grad_clip=args.grad_clip)
                    if stats["optimizer_step_skipped"]:
                        skipped_count += 1
                        actual_decay = None
                    else:
                        successful += 1
                        actual_decay = update_ema(ema, model, step, args.ema)
                    for index, _ in plan:
                        patch_counts[cache[index]["payload"]["case_id"]] += 1
                    update_seconds = time.monotonic()-update_started
                    timings["optimization_seconds"] += update_seconds
                    timings["timed_updates"] += 1
                    completed = step
                    save_now = step == started_at_step+1 or step % args.save_every == 0 or step == args.steps
                    if save_now or step % args.log_every == 0 or stats["optimizer_step_skipped"]:
                        row = {"step": step, "lr": lr, **stats, "ema_decay": actual_decay,
                            "effective_batch": args.batch, "microbatch": args.microbatch,
                            "valid_voxel_fraction": total_valid / (args.batch * config.patch**3),
                            "successful_optimizer_updates": successful, "skipped_optimizer_updates": skipped_count,
                            "cache_case_ids": [c["payload"]["case_id"] for c in cache],
                            "cache_draw_seeds": [c["recipe"]["draw_seed"] for c in cache],
                            "batch_case_counts": {cid: sum(cache[i]["payload"]["case_id"] == cid for i, _ in plan)
                                                  for cid in patch_counts},
                            "patch_samples_per_case": dict(patch_counts), "draws_per_case": dict(original_draw_counts),
                            "cached_deliveries_per_case": dict(delivery_counts), "bank_fresh_commits": fresh_commits,
                            "update_seconds": update_seconds, "timing_totals": dict(timings),
                            "elapsed_seconds": previous_seconds + time.monotonic() - started}
                        history.append(row)
                        log.write(json.dumps(row, allow_nan=False) + "\n")
                        print(json.dumps(row, allow_nan=False), flush=True)
                    if save_now:
                        publish("running")
            publish("completed" if completed == args.steps else "stopped")
            return report
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if resume_accepted:
            atomic_json(output / "training_report.json", report)
        raise
    finally:
        try:
            if bank is not None:
                bank.close()
            if source is not None:
                source.close()
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="data/motion3d_dataset")
    for name in ("split", "gates", "seed-cache", "bank-dir", "output"):
        parser.add_argument("--"+name, required=True)
    for name, default in (("steps", 500000), ("batch", 4), ("microbatch", 4), ("patch", 84),
            ("base", 32), ("cache", 8), ("refresh", 12), ("nodes", 10), ("seed", 20261019),
            ("save-every", 2000), ("log-every", 50), ("max-steps-this-run", 0),
            ("max-bank-entries", 128), ("bank-min-per-case", 2), ("fresh-every", 36),
            ("prefetch", 4), ("bank-wait-timeout", 900), ("threads", 4)):
        parser.add_argument("--"+name, type=int, default=default)
    for name, default in (("lr", 1e-4), ("lr-final", 1e-6), ("ema", .999), ("grad-clip", 0.),
            ("min-mask-fraction", .9), ("mu-scale", .02), ("mu-offset", 0.),
            ("trans-mm", 15.), ("rot-deg", 20.)):
        parser.add_argument("--"+name, type=float, default=default)
    parser.add_argument("--lowpass-sigma-mm", type=float, default=0.,
                        help="network-domain Gaussian low-pass applied by the ROI to bridge image and tangent "
                             "(0 = off; the stored prior domain records it and inference re-applies it)")
    parser.add_argument("--network-grid", choices=("native", "operator"), default="native",
                        help="'native': 320x512x512 native ROI (default); 'operator': the gate's (binned) isotropic "
                             "reconstruction grid itself, e.g. volume_bin 2 for the 1 mm-class experiment")
    parser.add_argument("--init-weights", default=None,
                        help="warm start from an external checkpoint ('ema' of the CQ500 trainer or a clinical 'state_dict'); "
                             "pair with --mu-scale/--mu-offset that reproduce the source net units (CQ500: 0.03/0.03)")
    parser.add_argument("--network-pad-z", type=int, default=0,
                        help="operator-grid domain only: zero-pad the network volume below the saved slab to this many "
                             "slices (e.g. 256 for a 256^3 problem); 0 = slab depth only")
    parser.add_argument("--network-extra-slices", type=int, default=0,
                        help="operator-grid domain only: keep this many operator slices BELOW the saved slab (scanner FOV cylinder mask)")
    parser.add_argument("--network-center-z", action="store_true",
                        help="operator-grid domain only: centre slab+extra slices in the zero-padded network volume")
    parser.add_argument("--bridge-mode", choices=("synthetic_tangent", "measured_fdk"), default="synthetic_tangent",
                        help="synthetic_tangent: FDK of the forward-projected seed (v8); measured_fdk: FDK of the RAW measured projections "
                             "with perturbed matrices and the exact VD tangent (2026-10-24 plan)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continue-from")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initialize-only", action="store_true", help="Validate and commit continuation without an optimizer update")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        result = run_training(args)
        print(json.dumps({k: result[k] for k in ("status", "completed_steps", "checkpoint")}, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Clinical cached training stopped: {exc}\n")


if __name__ == "__main__":
    main()
