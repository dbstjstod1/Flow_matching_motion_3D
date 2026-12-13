"""Clinical operator-bridge training with the adopted CQ500 optimization recipe.

Each update mixes the configured patch batch from changing operator-generated volume pairs.
Microbatches accumulate one loss normalized by the total number of supported
voxels, not a mean of differently masked microbatch means. Only the normal FDK
seed cache is stored on disk; rolling bridge tensors are regenerated on resume
from their recorded seeds. Neither these seeds nor static synthetic endpoints
are paired clean clinical ground truth.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from fm3d.prior_patch import make_tile_inputs, tile_coords, volume_context
from .model import CHECKPOINT_FORMAT, ModelConfig, build_model, validate_volume_shape
from .train import atomic_json, atomic_write, file_sha256, supported_patch_coords

ONLINE_STATE_FORMAT = "clinical_fm3d.online-training-state.v1"


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("clinical/train_online.py", "clinical/online_bridge.py", "clinical/train.py",
             "clinical/model.py", "clinical/prepare.py", "clinical/roi.py",
             "fm3d/prior_patch.py", "fm3d/unet_3d.py")
    return {name: file_sha256(root / name) for name in names if (root / name).is_file()}


def cosine_lr(step, steps, initial, final):
    return final + .5 * (initial - final) * (1 + math.cos(math.pi * min(step, steps) / steps))


@torch.no_grad()
def update_ema(ema, model, step, decay):
    actual = min(decay, (1 + step) / (10 + step))
    for destination, source in zip(ema.parameters(), model.parameters()):
        destination.mul_(actual).add_(source, alpha=1 - actual)
    for destination, source in zip(ema.buffers(), model.buffers()):
        destination.copy_(source)
    return actual


def global_rng_state(device):
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "numpy": {"name": numpy_state[0], "keys": torch.from_numpy(numpy_state[1].copy()),
                      "position": numpy_state[2], "has_gauss": numpy_state[3],
                      "cached_gaussian": numpy_state[4]}}


def restore_global_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state["name"], numpy_state["keys"].cpu().numpy(),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    if device.type == "cuda":
        if state["torch_cuda"] is None:
            raise ValueError("CUDA resume is missing its selected-device RNG state")
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), device)


class StopRequest:
    """Signal handlers only set a flag; publication follows a complete update."""
    def __init__(self):
        self.signum = None
        self.previous = {}

    def __enter__(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            self.previous[signum] = signal.signal(signum, self._handle)
        return self

    def _handle(self, signum, frame):
        self.signum = signum

    def __exit__(self, *args):
        for signum, previous in self.previous.items():
            signal.signal(signum, previous)


def prepare_entry(payload, config, provenance, draw_seed):
    """Keep one CPU bridge pair and its small, reusable context image."""
    x, velocity, times, mask = (payload[key] for key in ("x_t_mu", "velocity_mu", "time", "mask"))
    if (x.device.type != "cpu" or velocity.device.type != "cpu" or mask.device.type != "cpu"
            or x.dtype != torch.float32 or velocity.dtype != torch.float32
            or x.ndim != 4 or x.shape[0] != 1 or velocity.shape != x.shape
            or tuple(mask.shape) != tuple(x.shape[-3:]) or mask.dtype != torch.bool
            or times.shape != (1,) or not torch.isfinite(times).all()
            or not 0 <= float(times[0]) <= 1 or not mask.any()):
        raise ValueError("Online source must return one finite-time float32 CPU volume/tangent and binary FOV mask")
    validate_volume_shape(x.shape[-3:], config)
    metadata = payload["metadata"]
    if (metadata.get("prior_domain") not in provenance["prior_domains"]
            or metadata.get("acquisition_domain") not in provenance["acquisition_domains"]):
        raise ValueError("Online draw domain differs from the qualified source")
    signature = metadata.get("draw_signature")
    if (not isinstance(signature, dict) or signature.get("draw_seed") != draw_seed
            or signature.get("case_id") != payload["case_id"]
            or payload["case_id"] not in provenance["training_case_ids"]
            or signature.get("time") != float(times[0])):
        raise ValueError("Online draw lacks its deterministic identity signature")
    context = (config.to_net(volume_context(x[:, None], (config.patch,) * 3))
               if config.context else None)
    return {"payload": payload, "context": context,
            "recipe": {"draw_seed": int(draw_seed), "signature": copy.deepcopy(signature)}}


def sample_plan(cache, config, rng, batch, minimum_fraction):
    """Alternate random cache/origin picks, then group by cache as in CQ500."""
    groups = {}
    for _ in range(batch):
        index = int(torch.randint(len(cache), (), generator=rng))
        payload = cache[index]["payload"]
        coord = supported_patch_coords(payload["mask"], payload["mask"].shape,
                                       config.patch, 1, rng, minimum_fraction)[0]
        groups.setdefault(index, []).append(coord)
    plan, total = [], 0
    for index, coords in groups.items():
        mask = cache[index]["payload"]["mask"]
        for coord in coords:
            z, y, x = coord
            count = int(mask[z:z+config.patch, y:y+config.patch, x:x+config.patch].sum())
            if count <= 0:
                raise ValueError("An online training patch has no supported voxels")
            total += count
            plan.append((index, coord))
    return plan, total


def microbatch(cache, plan, config, device):
    """Crop only the requested patches; whole volumes remain on the CPU."""
    groups = {}
    for index, coord in plan:
        groups.setdefault(index, []).append(coord)
    inputs, targets, weights, times = [], [], [], []
    psize = (config.patch,) * 3
    for index, coords in groups.items():
        entry = cache[index]
        payload = entry["payload"]
        x = config.to_net(make_tile_inputs(payload["x_t_mu"][:, None], coords, psize, None))
        if config.context:
            positions = tile_coords(coords, psize, payload["mask"].shape, "cpu")
            x = torch.cat([x, entry["context"].expand(len(coords), -1, -1, -1, -1), positions], dim=1)
        inputs.append(x)
        targets.append(config.tangent_to_net(make_tile_inputs(payload["velocity_mu"][:, None], coords, psize, None)))
        weights.append(make_tile_inputs(payload["mask"][None, None], coords, psize, None).float())
        times.append(torch.full((len(coords),), float(payload["time"][0])))
    return tuple(torch.cat(values).to(device=device, dtype=torch.float32)
                 for values in (inputs, targets, weights, times))


def accumulated_update(model, network, optimizer, scaler, cache, plan, total_valid,
                       config, device, *, micro_size, amp, amp_dtype, grad_clip=0.):
    """One optimizer attempt, with exactly one denominator across all microbatches."""
    optimizer.zero_grad(set_to_none=True)
    numerator = torch.zeros((), device=device, dtype=torch.float64)
    for start in range(0, len(plan), micro_size):
        inputs, targets, weights, times = microbatch(cache, plan[start:start+micro_size], config, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
            prediction = network(inputs, times)
            summed_error = ((prediction.float() - targets).square() * weights).sum()
            contribution = summed_error / total_valid
        if not torch.isfinite(contribution):
            raise FloatingPointError("Non-finite online clinical velocity loss")
        scaler.scale(contribution).backward()
        numerator.add_(summed_error.detach().double())
    scaler.unscale_(optimizer)
    norms = [torch.linalg.vector_norm(p.grad.detach()) for p in model.parameters() if p.grad is not None]
    grad_norm = torch.linalg.vector_norm(torch.stack(norms))
    if not amp and not torch.isfinite(grad_norm):
        raise FloatingPointError("Non-finite non-AMP online clinical gradient")
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=not amp)
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skipped = scaler.get_scale() < previous_scale
    return {"synthetic_tangent_mse": float(numerator / total_valid),
            "gradient_norm_before_clip": float(grad_norm) if torch.isfinite(grad_norm) else None,
            "optimizer_step_skipped": bool(skipped), "scaler_scale": float(scaler.get_scale())}


def run_training(args, *, source_factory=None):
    if (min(args.steps, args.batch, args.microbatch, args.cache, args.refresh, args.save_every,
            args.log_every) < 1 or args.microbatch > args.batch
            or not 0 <= args.min_mask_fraction <= 1 or not 0 <= args.ema < 1
            or not all(math.isfinite(v) for v in (args.lr, args.lr_final, args.grad_clip))
            or not 0 < args.lr_final <= args.lr or args.grad_clip < 0 or args.max_steps_this_run < 0):
        raise ValueError("Invalid online training batch, schedule, EMA, cache or patch-support settings")
    device = torch.device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("The CQ500 FP16 AMP recipe requires CUDA; CPU tests must use --no-amp")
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
        raise ValueError("Another process owns this online training output")
    started, source = time.monotonic(), None
    resume_accepted = not args.resume
    report = {"format": "clinical_fm3d.online-training-report.v1", "status": "initializing",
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
            progress("qualifying_source")
            lowpass = float(getattr(args, "lowpass_sigma_mm", 0.) or 0.)
            if not math.isfinite(lowpass) or lowpass < 0:
                raise ValueError("lowpass_sigma_mm must be a finite non-negative number")
            source_options = {"lowpass_sigma_mm": lowpass} if lowpass > 0 else {}
            source = source_factory(package=args.package, split_path=args.split, gates_path=args.gates,
                                    work_dir=args.seed_cache, device=args.device, seed=args.seed,
                                    trans_mm=args.trans_mm, rot_deg=args.rot_deg, nodes=args.nodes,
                                    **source_options)
            seed_started = time.monotonic()
            progress("preparing_normal_FDK_seeds")
            source.prepare_seeds()
            source.release_gpu()
            source_provenance = source.provenance
            progress("normal_FDK_seeds_ready", duration_seconds=time.monotonic()-seed_started,
                     cases=len(source_provenance["training_case_ids"]))
            provenance = {key: copy.deepcopy(source_provenance[key]) for key in
                          ("method", "split_sha256", "training_case_ids", "data_fingerprints",
                           "acquisition_domains", "prior_domains", "roi_implementation_sha256",
                           "network_domain_kind", "development_only")}
            provenance.update(bridge_source_kind="online_operator", online_source_provenance=source_provenance,
                              online_source_sha256=canonical_sha256(source_provenance),
                              target="synthetic-motion reconstruction tangent; no paired clinical clean ground truth")
            if (not provenance["training_case_ids"] or len(provenance["prior_domains"]) != 1
                    or provenance["method"] != "data_tangent_analytic"):
                raise ValueError("Online training requires qualified cases, a single native prior domain and analytic tangents")
            validate_volume_shape(provenance["prior_domains"][0]["volume_shape_zyx"], config)
            identity = {"model_config": asdict(config), "provenance": provenance,
                        "steps": args.steps, "batch": args.batch, "microbatch": args.microbatch,
                        "cache": args.cache, "refresh": args.refresh, "seed": args.seed,
                        "lr": args.lr, "lr_final": args.lr_final, "ema": args.ema,
                        "amp": args.amp, "amp_dtype": "float16", "compile": args.compile,
                        "grad_clip": args.grad_clip, "min_mask_fraction": args.min_mask_fraction,
                        "optimizer": {"name": "AdamW", "betas": [.9, .95], "weight_decay": .01, "eps": 1e-8},
                        "device_type": device.type, "training_sources": source_hashes(),
                        "sampling": "uniform cache draw and supported patch; mixed batch; random slot replacement",
                        "loss": "total supported-voxel MSE over the effective batch"}
            report.update(model_config=asdict(config), provenance=provenance, resume_identity=identity,
                          save_every=args.save_every, log_every=args.log_every)
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            sample_rng = torch.Generator().manual_seed(args.seed + 1)
            draw_rng = torch.Generator().manual_seed(args.seed + 2)
            model = build_model(config, device).train()
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .95), weight_decay=.01)
            scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
            completed = checkpoint_step = successful = skipped_count = refresh_count = 0
            previous_seconds = 0.
            history, cache = [], []
            patch_counts = {cid: 0 for cid in provenance["training_case_ids"]}
            draw_counts = dict(patch_counts)
            state = None
            if args.resume:
                previous = torch.load(output / "clinical_last.pt", map_location="cpu", weights_only=True)
                state = previous.get("training_state", {})
                if (previous.get("format") != CHECKPOINT_FORMAT or previous.get("smoke_only") is not False
                        or state.get("format") != ONLINE_STATE_FORMAT or state.get("identity") != identity):
                    raise ValueError("Online resume model, source/data, schedule or training implementation changed")
                model.load_state_dict(state["raw_state_dict"], strict=True)
                ema.load_state_dict(previous["state_dict"], strict=True)
                optimizer.load_state_dict(state["optimizer"])
                scaler.load_state_dict(state["scaler"])
                completed = checkpoint_step = int(previous["step"])
                successful, skipped_count = state["successful_updates"], state["skipped_updates"]
                refresh_count = state["refresh_count"]
                previous_seconds, history = float(state["elapsed_seconds"]), list(state["history"])
                patch_counts, draw_counts = dict(state["patch_samples_per_case"]), dict(state["draws_per_case"])
                if not 0 <= completed <= args.steps or len(state["cache_recipes"]) != args.cache:
                    raise ValueError("Online checkpoint step or rolling cache size is inconsistent")

            def draw_entry(seed):
                try:
                    payload = source.draw(seed)
                finally:
                    source.release_gpu()
                return prepare_entry(payload, config, provenance, seed)

            if state is None:
                for index in range(args.cache):
                    draw_started = time.monotonic()
                    progress("warming_bridge_cache", completed_draws=index, total_draws=args.cache)
                    entry = draw_entry(int(torch.randint(0, 2**63-1, (), generator=draw_rng)))
                    cache.append(entry)
                    draw_counts[entry["payload"]["case_id"]] += 1
                    progress("bridge_cache_draw_ready", completed_draws=index+1, total_draws=args.cache,
                             case_id=entry["payload"]["case_id"], draw_seed=entry["recipe"]["draw_seed"],
                             duration_seconds=time.monotonic()-draw_started)
            else:
                for index, recipe in enumerate(state["cache_recipes"]):
                    draw_started = time.monotonic()
                    progress("regenerating_resume_cache", completed_draws=index, total_draws=args.cache)
                    entry = draw_entry(recipe["draw_seed"])
                    if entry["recipe"] != recipe:
                        raise ValueError("Regenerated online cache identity differs from the checkpoint")
                    cache.append(entry)
                    progress("resume_cache_draw_ready", completed_draws=index+1, total_draws=args.cache,
                             case_id=entry["payload"]["case_id"], duration_seconds=time.monotonic()-draw_started)
                sample_rng.set_state(state["sample_rng"].cpu())
                draw_rng.set_state(state["draw_rng"].cpu())
                restore_global_rng(state["global_rng"], device)
            resume_accepted = True
            network = torch.compile(model) if args.compile else model
            history_path = output / "history.jsonl"
            atomic_write(history_path, lambda stream: stream.write(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in history).encode()))
            started_at_step = completed

            def publish(status):
                nonlocal checkpoint_step
                if source_hashes() != identity["training_sources"]:
                    raise RuntimeError("Online training implementation changed; checkpoint not replaced")
                elapsed = previous_seconds + time.monotonic() - started
                train_state = {"format": ONLINE_STATE_FORMAT, "identity": identity,
                    "raw_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "sample_rng": sample_rng.get_state(), "draw_rng": draw_rng.get_state(),
                    "global_rng": global_rng_state(device), "cache_recipes": [c["recipe"] for c in cache],
                    "refresh_count": refresh_count, "successful_updates": successful, "skipped_updates": skipped_count,
                    "history": history, "patch_samples_per_case": patch_counts, "draws_per_case": draw_counts,
                    "elapsed_seconds": elapsed}
                payload = {"format": CHECKPOINT_FORMAT, "model_config": asdict(config),
                    "state_dict": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                    "step": completed, "smoke_only": False, "provenance": provenance,
                    "weights_kind": "ema", "training_state": train_state}
                atomic_write(output / "clinical_last.pt", lambda stream: torch.save(payload, stream))
                checkpoint_step = completed
                report.update(status=status, phase="training" if status == "running" else status,
                              completed_steps=completed, last_checkpoint_step=checkpoint_step,
                              successful_optimizer_updates=successful, skipped_optimizer_updates=skipped_count,
                              elapsed_seconds=elapsed, patch_samples_per_case=patch_counts,
                              draws_per_case=draw_counts, rolling_cache=[c["recipe"] for c in cache],
                              refresh_count=refresh_count, last_history=history[-1] if history else None,
                              stop_signal=stop.signum)
                atomic_json(output / "training_report.json", report)

            report.update(status="running", completed_steps=completed, last_checkpoint_step=checkpoint_step)
            progress("training", completed_steps=completed, effective_batch=args.batch,
                     microbatch=args.microbatch, patch=config.patch)
            with history_path.open("a", buffering=1) as log:
                for step in range(completed + 1, args.steps + 1):
                    if stop.signum is not None or (args.max_steps_this_run and completed-started_at_step >= args.max_steps_this_run):
                        break
                    if step % args.refresh == 0:
                        draw_started = time.monotonic()
                        slot = int(torch.randint(len(cache), (), generator=sample_rng))
                        progress("refreshing_bridge_cache", completed_steps=completed, replacing_slot=slot)
                        entry = draw_entry(int(torch.randint(0, 2**63-1, (), generator=draw_rng)))
                        cache[slot] = entry
                        draw_counts[entry["payload"]["case_id"]] += 1
                        refresh_count += 1
                        progress("training", completed_steps=completed, refreshed_slot=slot,
                                 case_id=entry["payload"]["case_id"], draw_seed=entry["recipe"]["draw_seed"],
                                 refresh_duration_seconds=time.monotonic()-draw_started)
                    lr = cosine_lr(step, args.steps, args.lr, args.lr_final)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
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
                    completed = step
                    save_now = step == 1 or step % args.save_every == 0 or step == args.steps
                    if save_now or step % args.log_every == 0 or stats["optimizer_step_skipped"]:
                        row = {"step": step, "lr": lr, **stats, "ema_decay": actual_decay,
                            "effective_batch": args.batch, "microbatch": args.microbatch,
                            "valid_voxel_fraction": total_valid / (args.batch * config.patch**3),
                            "successful_optimizer_updates": successful, "skipped_optimizer_updates": skipped_count,
                            "cache_case_ids": [c["payload"]["case_id"] for c in cache],
                            "cache_draw_seeds": [c["recipe"]["draw_seed"] for c in cache],
                            "batch_case_counts": {cid: sum(cache[i]["payload"]["case_id"] == cid for i, _ in plan)
                                                  for cid in patch_counts},
                            "patch_samples_per_case": dict(patch_counts), "draws_per_case": dict(draw_counts),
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
            if source is not None:
                source.close()
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="data/motion3d_dataset")
    parser.add_argument("--split", required=True)
    parser.add_argument("--gates", required=True)
    parser.add_argument("--seed-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--batch", type=int, default=4,
                        help="Adapted large-patch batch; 64 restores the original CQ500 patch count")
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--patch", type=int, default=84)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--cache", type=int, default=8)
    parser.add_argument("--refresh", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-final", type=float, default=1e-6)
    parser.add_argument("--ema", type=float, default=.999)
    parser.add_argument("--grad-clip", type=float, default=0., help="0 reproduces the unclipped CQ500 optimizer")
    parser.add_argument("--min-mask-fraction", type=float, default=.9)
    parser.add_argument("--mu-scale", type=float, default=.02)
    parser.add_argument("--mu-offset", type=float, default=0.)
    parser.add_argument("--trans-mm", type=float, default=15.)
    parser.add_argument("--rot-deg", type=float, default=20.)
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-steps-this-run", type=int, default=0,
                        help="Optional bounded pilot; preserves the full cosine schedule for exact resume")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        print(json.dumps(run_training(args), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Clinical online training stopped: {exc}\n")


if __name__ == "__main__":
    main()
