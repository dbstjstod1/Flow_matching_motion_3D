"""Train an isolated clinical patch velocity field from gated operator bridge caches.

Targets are synthetic motion tangents of nominal reconstructions of labelled
normal clinical volumes. Neither the MAR volume nor the pre-MAR baseline is a
paired motion-free clinical ground truth. This is not a motion classifier.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace

import torch

from fm3d.prior_patch import make_tile_inputs, sample_patch_coords, tile_coords, volume_context
from .model import (CACHE_FORMAT, CHECKPOINT_FORMAT, METHODS, ModelConfig, build_model, domain_compatible, load_checkpoint,
                    prior_step, save_checkpoint, validate_volume_shape)


SPLIT_FORMAT = "clinical_fm3d.split.v1"
ROI_CACHE_FORMAT = "clinical_fm3d.bridge-cache.roi.v2"
TRAINING_STATE_FORMAT = "clinical_fm3d.training-state.v1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_split(split: dict) -> dict[str, dict]:
    """Require explicit patient groups for held-out claims, never infer identities."""
    if split.get("schema") != SPLIT_FORMAT or not isinstance(split.get("development_only"), bool):
        raise ValueError("Split needs schema=clinical_fm3d.split.v1 and development_only boolean")
    rows = split.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Split cases must be a nonempty explicit list")
    result, group_splits = {}, {}
    for row in rows:
        cid, role, group = row.get("case_id"), row.get("split"), row.get("patient_group_id")
        if not isinstance(cid, str) or not cid or cid in result or role not in {"train", "val", "test"}:
            raise ValueError("Each case must occur once with train, val, or test split")
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError("patient_group_id must be a reviewed identifier or null")
        if not split["development_only"] and group is None:
            raise ValueError("Patient groups are required for held-out evaluation; use development_only otherwise")
        if group:
            previous = group_splits.setdefault(group, role)
            if previous != role:
                raise ValueError(f"Patient group {group!r} crosses splits")
        result[cid] = row
    if not any(row["split"] == "train" for row in result.values()):
        raise ValueError("Split has no training cases")
    if split["development_only"] and any(row["split"] == "val" for row in result.values()):
        raise ValueError("Development-only runs cannot report a patient-held-out validation score")
    if not split["development_only"] and not any(row["split"] == "val" for row in result.values()):
        raise ValueError("Non-development training requires a patient-disjoint validation subset")
    return result


def validate_cache_header(payload: dict) -> None:
    """Check routing/provenance fields without scanning large tensor payloads."""
    if payload.get("format") not in {CACHE_FORMAT, ROI_CACHE_FORMAT} or payload.get("method") not in METHODS:
        raise ValueError("Unsupported cache: expected a named clinical data-tangent bridge")
    if payload.get("smoke_only", False):
        raise ValueError("Smoke data cannot enter clinical training")
    for field in ("case_id", "data_fingerprint", "gate_sha256", "gate_report"):
        if not isinstance(payload.get(field), str) or not payload[field]:
            raise ValueError(f"Clinical cache lacks {field}")


def validate_cache(payload: dict, config: ModelConfig) -> None:
    validate_cache_header(payload)
    x, velocity, times = (payload.get(key) for key in ("x_t_mu", "velocity_mu", "time"))
    if not all(isinstance(item, torch.Tensor) for item in (x, velocity, times)):
        raise ValueError("Cache requires x_t_mu, velocity_mu, time tensors")
    if x.ndim != 4 or x.shape != velocity.shape or times.shape != (x.shape[0],) or not x.shape[0]:
        raise ValueError("Cache tensors must be matching [N,D,H,W] and time [N]")
    validate_volume_shape(x.shape[-3:], config)
    if any(not tensor.is_floating_point() or not all(torch.isfinite(chunk).all()
                                                   for chunk in tensor.reshape(-1).split(8*1024*1024))
           for tensor in (x, velocity, times)):
        raise ValueError("Bridge tensors must contain finite floating-point values")
    if not torch.all((times >= 0) & (times <= 1)):
        raise ValueError("Bridge times must lie in [0,1]")
    mask = payload.get("mask")
    if mask is not None:
        if (not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(x.shape[-3:])
                or not torch.isfinite(mask).all() or not torch.all((mask == 0) | (mask == 1))
                or not mask.any()):
            raise ValueError("Optional cache mask must be a nonempty binary [D,H,W] tensor")
    if payload["method"] == "finite_difference_data_tangent":
        if payload.get("metadata", {}).get("derivative_convergence_passed") is not True:
            raise ValueError("Finite-difference caches require a passing derivative-convergence check")
    domain = payload.get("metadata", {}).get("acquisition_domain")
    if not isinstance(domain, dict) or domain.get("format") != "clinical_fm3d.acquisition-domain.v1":
        raise ValueError("Cache lacks its calibrated acquisition/voxel-spacing domain")
    prior_domain = payload.get("metadata", {}).get("prior_domain")
    if payload["format"] == ROI_CACHE_FORMAT:
        from .roi import validate_prior_domain
        validate_prior_domain(prior_domain, mask, domain)
        if payload["metadata"].get("roi_implementation_sha256") != file_sha256(Path(__file__).with_name("roi.py")):
            raise ValueError("ROI implementation changed since bridge preparation")
        # The network context sees all ROI voxels, including those outside its
        # loss mask. Enforce the same masked input as inference extraction.
        flat_mask = mask.reshape(-1).bool()
        for tensor in (x, velocity):
            for volume in tensor:
                flat = volume.reshape(-1)
                for start in range(0, flat.numel(), 8*1024*1024):
                    stop = min(start + 8*1024*1024, flat.numel())
                    if torch.count_nonzero(flat[start:stop][~flat_mask[start:stop]]):
                        raise ValueError("ROI bridge values and tangents must be zero outside the FOV mask")
        shape_domain = prior_domain
    else:
        if prior_domain is not None:
            raise ValueError("A cropped prior domain requires the explicit ROI cache format")
        shape_domain = domain
    if list(x.shape[-3:]) != shape_domain.get("volume_shape_zyx"):
        raise ValueError("Cache tensor grid disagrees with the recorded acquisition domain")


def supported_patch_coords(mask, shape, patch, patches, rng, minimum_fraction):
    """Uniform origin proposals; retain sufficient FOV coverage where possible."""
    if mask is None or minimum_fraction <= 0:
        return sample_patch_coords(shape, patch, patches, generator=rng)
    coords = []
    for _ in range(patches):
        best_coord, best_count = None, -1
        for _ in range(64):
            coord = sample_patch_coords(shape, patch, 1, generator=rng)[0]
            z, y, x = coord
            count = int(mask[z:z+patch, y:y+patch, x:x+patch].sum())
            if count > best_count:
                best_coord, best_count = coord, count
            if count >= minimum_fraction * patch**3:
                break
        if best_count == 0:
            # Sparse supports may have no tile meeting the requested occupancy.
            # Preserve a nonzero loss; the actual occupancy is logged per batch.
            supported = int(mask.reshape(-1).argmax())
            depth, height, width = mask.shape
            centre = (supported // (height*width), (supported//width) % height, supported % width)
            best_coord = tuple(max(0, min(c-patch//2, n-patch)) for c, n in zip(centre, shape))
        coords.append(best_coord)
    return coords


def training_batch(payload, config: ModelConfig, rng: torch.Generator, *, patches: int, device,
                   min_mask_fraction: float = .25):
    """Read CPU-mapped patches plus whole-prior-domain context; transfer only these."""
    index = int(torch.randint(len(payload["time"]), (), generator=rng))
    x = payload["x_t_mu"][index][None, None]
    target = payload["velocity_mu"][index][None, None]
    mask = payload.get("mask")
    coords = supported_patch_coords(mask, x.shape[-3:], config.patch, patches, rng, min_mask_fraction)
    psize = (config.patch,) * 3
    inputs = config.to_net(make_tile_inputs(x, coords, psize, None).to(device=device, dtype=torch.float32))
    if config.context:
        # The affine intensity map commutes with linear context interpolation.
        context = config.to_net(volume_context(x, psize).to(device=device, dtype=torch.float32))
        position = tile_coords(coords, psize, x.shape[-3:], device)
        inputs = torch.cat([inputs, context.expand(patches, -1, -1, -1, -1), position], dim=1)
    targets = config.tangent_to_net(make_tile_inputs(target, coords, psize, None).to(device=device, dtype=torch.float32))
    weights = (torch.ones_like(targets) if mask is None else make_tile_inputs(
        mask[None, None], coords, psize, None).to(device=device, dtype=torch.float32))
    time = torch.full((patches,), float(payload["time"][index]), device=device)
    return inputs, targets, weights, time


def weighted_loss(model, batch):
    inputs, target, mask, time = batch
    # Skip unsupported voxels explicitly; denominator counts supported voxels.
    count = mask.sum()
    if count <= 0:
        raise ValueError("Sampled training patches contain no supported voxels")
    loss = ((model(inputs, time) - target).square() * mask).sum() / count
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite clinical velocity training loss")
    return loss


def load_caches(args, config, split, rows):
    from .data import case_fingerprint, close_case, load_case, require_gate
    paths = sorted(Path(args.cache_dir).glob("*.pt"))
    if not paths:
        raise ValueError("No .pt bridge caches in cache directory; run clinical.prepare first")
    selected, hashes, methods = {"train": [], "val": []}, {}, set()
    normal_review = set(split.get("reviewed_normal_case_ids", []))
    accept_provisional = split.get("accept_provisional_normal_labels") is True
    for path in paths:
        cache = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        cid = cache.get("case_id")
        if cid not in rows or rows[cid]["split"] == "test":
            continue
        validate_cache_header(cache)
        sample = load_case(args.package, cid)
        try:
            if int(sample["label"]) != 0:
                raise ValueError(f"Training/validation cache {cid} is not labelled normal")
            if cid not in normal_review and not accept_provisional:
                raise ValueError(f"{cid}: normal label requires review or explicit provisional-label acceptance")
            recorded_group = sample.get("metadata", {}).get("patient_group_id")
            if recorded_group and rows[cid]["patient_group_id"] != recorded_group:
                raise ValueError(f"{cid}: split patient group disagrees with the dataset")
            fingerprint = case_fingerprint(sample)
            if cache["data_fingerprint"] != fingerprint:
                raise ValueError(f"Stale cache for {cid}: dataset fingerprint changed")
            gate_path = Path(cache["gate_report"])
            if not gate_path.is_absolute():
                gate_path = path.parent / gate_path
            if file_sha256(gate_path) != cache["gate_sha256"]:
                raise ValueError(f"Stale gate report for cache {cid}")
            gate = require_gate(gate_path, cid, fingerprint, purpose="training")
            if cache["format"] == ROI_CACHE_FORMAT:
                from .roi import ClinicalROI
                from .runtime import computational_grid
                grid = computational_grid(sample, gate)
                roi = ClinicalROI.from_sample(sample, SimpleNamespace(**grid))
                if cache.get("metadata", {}).get("prior_domain") != roi.prior_domain:
                    raise ValueError(f"{cid}: cached prior ROI does not match the actual case crop/FOV/spacing")
                if cache["metadata"].get("operator_settings") != gate["settings"]:
                    raise ValueError(f"{cid}: cache operator settings differ from the bound reconstruction gate")
        finally:
            close_case(sample)
        # A failed reconstruction gate must stop before reading/scanning the
        # potentially multi-gigabyte bridge tensors, as well as before training.
        validate_cache(cache, config)
        selected[rows[cid]["split"]].append(cache)
        hashes[str(path.resolve())] = file_sha256(path)
        methods.add(cache["method"])
    expected = {cid for cid, row in rows.items() if row["split"] in selected}
    present = {cache["case_id"] for caches in selected.values() for cache in caches}
    if expected != present:
        raise ValueError(f"Missing gated train/val caches: {sorted(expected - present)}")
    if len(methods) != 1:
        raise ValueError("A clinical training run must use exactly one named bridge method")
    return selected, hashes, methods.pop()


def atomic_write(path, writer):
    """Publish a complete file in place; a failed save leaves the old file intact."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, value):
    encoded = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda stream: stream.write(encoded))


def training_source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("clinical/train.py", "clinical/model.py", "clinical/roi.py",
             "fm3d/prior_patch.py", "fm3d/unet_3d.py")
    return {name: file_sha256(root / name) for name in names if (root / name).exists()}


def save_training_checkpoint(path, model, config, optimizer, rng, chooser, *,
                             identity, provenance, step, history, elapsed_seconds):
    """One atomic inference-compatible artifact also carries complete resume state."""
    device = next(model.parameters()).device
    state = {"format": TRAINING_STATE_FORMAT, "identity": identity,
             "optimizer": optimizer.state_dict(), "patch_rng": rng.get_state(),
             "case_rng": chooser.getstate(), "torch_rng_cpu": torch.get_rng_state(),
             # Touch only the selected training GPU, never other visible devices.
             "torch_rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
             "history": history, "elapsed_seconds": float(elapsed_seconds)}
    payload = {"format": CHECKPOINT_FORMAT, "model_config": asdict(config),
               "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
               "step": int(step), "smoke_only": False, "provenance": provenance,
               "training_state": state}
    atomic_write(path, lambda stream: torch.save(payload, stream))


def restore_training_checkpoint(payload, model, optimizer, rng, chooser, identity):
    state = payload.get("training_state", {})
    if (payload.get("format") != CHECKPOINT_FORMAT or payload.get("smoke_only") is not False
            or state.get("format") != TRAINING_STATE_FORMAT):
        raise ValueError("Resume requires a full clinical training-state checkpoint")
    if state.get("identity") != identity:
        raise ValueError("Resume model, data, split, ROI, optimizer settings, or training sources changed")
    step = payload.get("step")
    if not isinstance(step, int) or step < 1:
        raise ValueError("Training checkpoint has no completed optimizer step")
    model.load_state_dict(payload["state_dict"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    rng.set_state(state["patch_rng"].cpu())
    chooser.setstate(state["case_rng"])
    torch.set_rng_state(state["torch_rng_cpu"].cpu())
    device = next(model.parameters()).device
    if device.type == "cuda":
        if state["torch_rng_cuda"] is None:
            raise ValueError("CUDA training checkpoint lacks its device RNG state")
        torch.cuda.set_rng_state(state["torch_rng_cuda"].cpu(), device)
    return step, list(state["history"]), float(state["elapsed_seconds"])


def run_training(args):
    save_every = getattr(args, "save_every", 100)
    log_every = getattr(args, "log_every", 100)
    minimum_fraction = getattr(args, "min_mask_fraction", .25)
    resume = getattr(args, "resume", False)
    if (args.steps < 1 or args.patches < 1 or not math.isfinite(args.lr) or args.lr <= 0
            or min(save_every, log_every) < 1 or not 0 <= minimum_fraction <= 1):
        raise ValueError("Positive steps, patches, learning/save/log rates and mask fraction in [0,1] are required")
    config = ModelConfig(mu_scale=args.mu_scale, mu_offset=args.mu_offset,
                         patch=args.patch, base=args.base)
    split = json.loads(Path(args.split).read_text())
    rows = validate_split(split)
    caches, cache_hashes, method = load_caches(args, config, split, rows)
    all_caches = caches["train"] + caches["val"]
    roi_kinds = {cache["format"] == ROI_CACHE_FORMAT for cache in all_caches}
    if len(roi_kinds) != 1:
        raise ValueError("Full-support and cropped-ROI bridge caches cannot be mixed")
    is_roi = roi_kinds == {True}
    domains, prior_domains = [], []
    for cache in caches["train"]:
        domain = cache["metadata"]["acquisition_domain"]
        if not any(domain_compatible(domain, known) for known in domains):
            domains.append(domain)
        if is_roi and cache["metadata"]["prior_domain"] not in prior_domains:
            prior_domains.append(cache["metadata"]["prior_domain"])
    if is_roi and len(prior_domains) != 1:
        raise ValueError("One run requires the same physical prior grid, crop, FOV mask and context contract")
    for cache in caches["val"]:
        if not any(domain_compatible(cache["metadata"]["acquisition_domain"], domain) for domain in domains):
            raise ValueError("Validation cache lies outside the training acquisition domain; define a separate domain-shift experiment")
        if is_roi and cache["metadata"]["prior_domain"] not in prior_domains:
            raise ValueError("Validation prior ROI differs from training")
    spacings = [domain["spacing_xyz_mm"] for domain in (prior_domains if is_roi else domains)]
    if any(any(abs(a / b - 1) > .01 for a, b in zip(spacing, spacings[0])) for spacing in spacings):
        raise ValueError("Training cache voxel spacings differ by >1%; create separate validated resolution runs")
    provenance = {"method": method, "cache_sha256": cache_hashes,
                  "split_sha256": file_sha256(args.split), "split": split,
                  "training_case_ids": sorted({cache["case_id"] for cache in caches["train"]}),
                  "data_fingerprints": {cache["case_id"]: cache["data_fingerprint"] for cache in all_caches},
                  "development_only": split["development_only"], "seed": args.seed,
                  "acquisition_domains": domains, "prior_domains": prior_domains,
                  "network_domain_kind": "native_roi" if is_roi else "full_support",
                  "cache_metadata": {cache["case_id"]: cache["metadata"] for cache in all_caches},
                  "target": "synthetic-motion reconstruction tangent; no paired clinical clean ground truth"}
    if is_roi:
        provenance["roi_implementation_sha256"] = file_sha256(Path(__file__).with_name("roi.py"))
    identity = {"model_config": asdict(config), "provenance": provenance,
                "lr": args.lr, "patches": args.patches, "seed": args.seed,
                "min_mask_fraction": minimum_fraction, "device_type": torch.device(args.device).type,
                "sampling": "uniform case, uniform shard/draw, uniform patch proposals with FOV occupancy rejection",
                "optimizer": "AdamW defaults; gradient norm clipping 1.0", "training_sources": training_source_hashes()}
    output = Path(args.output)
    if resume:
        if not (output / "clinical_last.pt").is_file():
            raise FileNotFoundError("--resume requires output/clinical_last.pt")
    else:
        output.mkdir(parents=True, exist_ok=False)
    # Avoid two processes updating the same run, including simultaneous resumes.
    import fcntl
    lock = (output / ".training.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError("Another process owns this training output directory")
    started = time.monotonic()
    completed = checkpoint_step = 0
    previous_seconds = 0.
    history, validation = [], None
    report = {"format": "clinical_fm3d.training-report.v1", "status": "initializing",
              "model_config": asdict(config), "provenance": provenance, "history": history,
              "requested_total_steps": args.steps, "resume_identity": identity,
              "checkpoint": str((output / "clinical_last.pt").resolve()),
              "save_every": save_every, "log_every": log_every,
              "clinical_correction_accuracy": "not measured"}
    initialized = False
    try:
        torch.manual_seed(args.seed)
        rng, chooser = torch.Generator().manual_seed(args.seed), random.Random(args.seed)
        model = build_model(config, args.device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if resume:
            payload = torch.load(output / "clinical_last.pt", map_location="cpu", weights_only=True)
            completed, history, previous_seconds = restore_training_checkpoint(
                payload, model, optimizer, rng, chooser, identity)
            checkpoint_step = completed
            if args.steps < completed:
                raise ValueError("Requested total steps precede the resumed checkpoint")
            report["history"] = history
        # A checkpoint is authoritative: discard uncheckpointed log tail on resume.
        history_path = output / "history.jsonl"
        atomic_write(history_path, lambda stream: stream.write(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in history).encode()))
        initialized = True
        case_shards = {}
        for cache in caches["train"]:
            case_shards.setdefault(cache["case_id"], []).append(cache)
        case_ids = sorted(case_shards)
        report["training_pairs_per_case"] = {cid: sum(len(c["time"]) for c in case_shards[cid]) for cid in case_ids}

        def publish(status):
            nonlocal checkpoint_step
            elapsed = previous_seconds + time.monotonic() - started
            if training_source_hashes() != identity["training_sources"]:
                raise RuntimeError("Training implementation changed during this run; checkpoint not replaced")
            save_training_checkpoint(output / "clinical_last.pt", model, config, optimizer, rng, chooser,
                                     identity=identity, provenance=provenance, step=completed,
                                     history=history, elapsed_seconds=elapsed)
            checkpoint_step = completed
            report.update(status=status, completed_steps=completed, last_checkpoint_step=checkpoint_step,
                          elapsed_seconds=elapsed, validation=validation)
            atomic_json(output / "training_report.json", report)

        report.update(status="running", completed_steps=completed, last_checkpoint_step=checkpoint_step)
        atomic_json(output / "training_report.json", report)
        with history_path.open("a", buffering=1) as log:
            for step in range(completed + 1, args.steps + 1):
                case_id = chooser.choice(case_ids)
                cache = chooser.choice(case_shards[case_id])
                batch = training_batch(cache, config, rng, patches=args.patches, device=args.device,
                                       min_mask_fraction=minimum_fraction)
                optimizer.zero_grad(set_to_none=True)
                loss = weighted_loss(model, batch)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                completed = step
                save_now = step == 1 or step % save_every == 0 or step == args.steps
                if save_now or step % log_every == 0:
                    row = {"step": step, "case_id": case_id, "synthetic_tangent_mse": float(loss.detach()),
                           "gradient_norm_before_clip": float(grad_norm),
                           "valid_voxel_fraction": float(batch[2].mean()),
                           "elapsed_seconds": previous_seconds + time.monotonic() - started}
                    history.append(row)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    print(json.dumps(row), flush=True)
                if save_now:
                    publish("running")
        if caches["val"]:
            model.eval()
            val_rng = torch.Generator().manual_seed(args.seed + 1)
            with torch.no_grad():
                values = [float(weighted_loss(model, training_batch(cache, config, val_rng,
                           patches=args.patches, device=args.device, min_mask_fraction=minimum_fraction)))
                          for cache in caches["val"]]
            validation = {"synthetic_tangent_mse": sum(values) / len(values),
                          "clinical_correction_accuracy": "not measured"}
        publish("completed")
        return report
    except BaseException as exc:
        # Never serialize a possibly interrupted optimizer update. Resume from
        # the last atomically completed checkpoint, replaying only later steps.
        if initialized:
            report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                          completed_steps=completed, last_checkpoint_step=checkpoint_step,
                          error=f"{type(exc).__name__}: {exc}")
            atomic_json(output / "training_report.json", report)
        raise
    finally:
        lock.close()


def smoke_test(output: str | Path):
    """CPU optimizer + patch/context + ODE + checkpoint contract; no clinical claims."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    torch.manual_seed(17)
    rng = torch.Generator().manual_seed(17)
    config = ModelConfig(mu_scale=0.02, patch=8, base=8, ch_mults=(1, 2), num_res_blocks=1)
    model = build_model(config).train()
    payload = {"x_t_mu": torch.rand((2, 12, 12, 12), generator=rng) * 0.03,
               "velocity_mu": torch.randn((2, 12, 12, 12), generator=rng) * 0.002,
               "time": torch.tensor([0.25, 0.75]), "mask": torch.ones(12, 12, 12)}
    before = model.out_conv.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = weighted_loss(model, training_batch(payload, config, rng, patches=2, device="cpu"))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    change = float((model.out_conv.weight.detach() - before).abs().max())
    if change <= 0 or not torch.isfinite(norm):
        raise AssertionError("Smoke optimizer did not produce a finite parameter update")
    model.eval()
    expected = prior_step(model, config, payload["x_t_mu"][0], 0.0, 0.5)
    checkpoint = output / "SMOKE_ONLY.pt"
    save_checkpoint(checkpoint, model, config, provenance={"method": "tensor_smoke_only"}, step=1, smoke_only=True)
    loaded, loaded_config, _ = load_checkpoint(checkpoint, allow_smoke=True)
    actual = prior_step(loaded, loaded_config, payload["x_t_mu"][0], 0.0, 0.5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    try:
        load_checkpoint(checkpoint)
    except ValueError:
        blocked = True
    else:
        raise AssertionError("Smoke weights escaped the clinical checkpoint guard")
    report = {"format": "clinical_fm3d.network-smoke.v1", "passed": True, "smoke_only": True,
              "loss": float(loss.detach()), "gradient_norm": float(norm),
              "maximum_parameter_update": change, "output_shape": list(actual.shape),
              "checkpoint_roundtrip_max_error": float((actual - expected).abs().max()),
              "clinical_inference_rejected_smoke_checkpoint": blocked,
              "scope": "Synthetic CPU network/data path only; no projection/reconstruction or clinical accuracy claim"}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--package", default="data/motion3d_dataset")
    parser.add_argument("--cache-dir")
    parser.add_argument("--split")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mu-scale", type=float)
    parser.add_argument("--mu-offset", type=float, default=0.0)
    parser.add_argument("--patch", type=int, default=32)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--patches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=100,
                        help="Atomically update clinical_last.pt after step 1, every N steps, and completion")
    parser.add_argument("--resume", action="store_true",
                        help="Resume optimizer/RNG/history from output/clinical_last.pt; --steps is the total target")
    parser.add_argument("--min-mask-fraction", type=float, default=.25,
                        help="Minimum valid FOV fraction for patch proposals; observed occupancy is logged")
    args = parser.parse_args(argv)
    if args.smoke:
        return smoke_test(args.output)
    if not args.cache_dir or not args.split or args.mu_scale is None or args.log_every < 1:
        parser.error("Clinical training requires --cache-dir, --split, --mu-scale and positive --log-every")
    try:
        return run_training(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"Clinical training blocked: {exc}\n")


if __name__ == "__main__":
    main()
