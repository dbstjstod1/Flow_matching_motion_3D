"""Fixed actual-motion qualitative monitoring, isolated from live training.

This deliberately evaluates only the learned prior. It neither estimates motion
parameters nor compares the result with a clean clinical ground truth. The full
native ROI is integrated with the existing clinical prior_step implementation;
display slices do not restrict the reconstruction or change its resolution.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch

from .data import file_sha256
from .model import inference_domain_report, load_checkpoint, prior_step, require_domain, validate_volume_shape
from .roi import validate_prior_domain


INPUT_FORMAT = "clinical.actual_motion_monitor_input.v1"
REPORT_FORMAT = "clinical.actual_motion_monitor_report.v1"
PROGRESS_FORMAT = "clinical.actual_motion_monitor_progress.v1"
PROTOCOL_FORMAT = "clinical.actual_motion_monitor_protocol.v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_monitor_input(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema_version") != INPUT_FORMAT:
        raise ValueError("Expected a versioned actual-motion monitoring input")
    x, mask = payload.get("initial_roi_mu"), payload.get("fov_mask")
    if isinstance(x, torch.Tensor) and x.ndim == 4 and x.shape[0] == 1:
        x = x[0]
    if isinstance(mask, torch.Tensor) and mask.ndim == 4 and mask.shape[0] == 1:
        mask = mask[0]
    if (not isinstance(x, torch.Tensor) or x.ndim != 3 or x.dtype != torch.float32
            or not isinstance(mask, torch.Tensor) or mask.shape != x.shape or mask.dtype != torch.bool):
        raise ValueError("Monitoring input requires float32 native [D,H,W] attenuation and a bool FOV mask")
    if not torch.isfinite(x).all() or not mask.any() or torch.count_nonzero(x[~mask]):
        raise ValueError("Monitoring input must be finite, with nonempty FOV and zero attenuation outside it")
    validate_prior_domain(payload.get("prior_domain"), mask, payload.get("acquisition_domain"))
    spacing = payload.get("spacing_zyx_mm")
    expected = payload["prior_domain"]["spacing_xyz_mm"][::-1]
    if (not isinstance(spacing, (list, tuple)) or len(spacing) != 3
            or not all(math.isfinite(float(n)) and float(n) > 0 for n in spacing)
            or not np.allclose(spacing, expected, rtol=0, atol=1e-10)):
        raise ValueError("Display spacing must equal the validated native prior spacing in zyx order")
    proof = payload.get("source_provenance", {})
    if (not payload.get("case_id") or not payload.get("case_fingerprint")
            or not isinstance(proof, dict) or proof.get("reconstruction_validated") is not True
            or proof.get("purpose") != "prior_only_qualitative_monitor"
            or not proof.get("gate_report_sha256") or not proof.get("operator_source_hashes")):
        raise ValueError("Monitoring input is missing its case identity or reconstruction preparation provenance")
    payload["initial_roi_mu"], payload["fov_mask"] = x.contiguous(), mask.contiguous()
    return payload


PRIOR_DOMAIN_SHIFT_INVARIANTS = ("format", "policy", "volume_shape_zyx", "lowpass_sigma_mm", "extract", "lift",
                                 "context", "intensity_outside_fov_mu", "center_convention")


def require_checkpoint_domains(payload, checkpoint, config, *, allow_shift=False):
    """Strict by default; `allow_shift` is an explicit research view of a different acquisition.

    Under the override the acquisition may differ (reported, never silently), but the
    network-domain contract the weights were trained on must still hold: same ROI policy,
    shape, low-pass sigma and extraction/lift semantics. Only the FOV mask and the physical
    spacing may differ, and both are recorded in the returned report.
    """
    provenance = checkpoint.get("provenance", {})
    trained_prior = provenance.get("prior_domains", [])
    shift = payload.get("domain_shift")
    if not allow_shift:
        if isinstance(shift, dict) and shift.get("override_requested") is True:
            raise ValueError("This monitor input was prepared with --allow-domain-shift; pass the same flag to evaluate it")
        require_domain(payload["acquisition_domain"], provenance.get("acquisition_domains", []))
        if payload["prior_domain"] not in trained_prior:
            raise ValueError("Monitoring native ROI/FOV contract differs from checkpoint training")
        report = None
    else:
        if not (isinstance(shift, dict) and shift.get("override_requested") is True):
            raise ValueError("--allow-domain-shift requires a monitor input prepared with the same explicit override")
        report = inference_domain_report(payload["acquisition_domain"], provenance.get("acquisition_domains", []),
                                         allow_shift=True)
        mine = payload["prior_domain"]
        if not any(all(mine.get(key) == trained.get(key) for key in PRIOR_DOMAIN_SHIFT_INVARIANTS)
                   for trained in trained_prior):
            raise ValueError("Domain-shift monitoring still requires the trained ROI policy, shape, low-pass and "
                             "extraction/lift contract; only FOV mask and physical spacing may differ")
        report["prior_domain_differences"] = [
            {"training_domain_index": index,
             "differences": {key: {"monitor": mine.get(key), "training": trained.get(key)}
                             for key in sorted(set(mine) | set(trained)) if mine.get(key) != trained.get(key)}}
            for index, trained in enumerate(trained_prior)]
    if checkpoint.get("weights_kind") != "ema":
        raise ValueError("Actual-motion monitoring requires explicitly identified EMA checkpoint weights")
    if payload["case_id"] in provenance.get("training_case_ids", []):
        raise ValueError("The actual-motion monitoring case must not belong to the normal training cohort")
    validate_volume_shape(payload["initial_roi_mu"].shape, config)
    return report


def evaluation_identity(payload, input_sha256, *, ode_steps, batch, slices_zyx,
                        window_mu=(0., .045), delta_window_mu=.01):
    if ode_steps < 1 or batch < 1:
        raise ValueError("ODE steps and patch batch must be positive")
    shape = payload["initial_roi_mu"].shape
    slices = tuple(int(n) // 2 for n in shape) if slices_zyx is None else tuple(slices_zyx)
    if len(slices) != 3 or any(type(i) is not int or i < 0 or i >= n for i, n in zip(slices, shape)):
        raise ValueError("Display slice indices must lie inside the native zyx ROI")
    if not (len(window_mu) == 2 and all(math.isfinite(v) for v in window_mu)
            and window_mu[0] < window_mu[1] and math.isfinite(delta_window_mu) and delta_window_mu > 0):
        raise ValueError("Display attenuation windows must be finite and ordered")
    root = Path(__file__).resolve().parents[1]
    sources = {name: file_sha256(root / name) for name in
               ("clinical/monitor_eval.py", "clinical/model.py", "clinical/roi.py", "fm3d/prior_patch.py")}
    return {"format": PROTOCOL_FORMAT, "mode": "prior_only_qualitative_monitor",
            "case_id": payload["case_id"], "input_artifact_sha256": input_sha256,
            "prior_domain": payload["prior_domain"], "acquisition_domain": payload["acquisition_domain"],
            "ode_steps": int(ode_steps), "patch_batch": int(batch), "slices_zyx": list(slices),
            "window_mu": list(window_mu), "delta_window_mu": float(delta_window_mu),
            "integration": "Euler t=0..1; existing clinical.model.prior_step",
            "patch_blending": "trained patch size; half-patch stride; single deterministic Hann grid",
            "network_precision": "float32; no autocast", "resampling": "none",
            "fov_after_each_step": "zero outside validated native FOV",
            "implementation_sha256": sources}


def require_fixed_json(path, value, name):
    path = Path(path)
    if path.exists():
        if canonical_sha256(json.loads(path.read_text())) != canonical_sha256(value):
            raise ValueError(f"{name} changed; use a separate monitoring output directory")
    else:
        atomic_json(path, value)


def snapshot_checkpoint(source, directory):
    """Copy one opened inode so atomic replacement by training cannot mix bytes."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="checkpoint_snapshot.", suffix=".pt", dir=directory)
    try:
        with open(source, "rb") as reader, os.fdopen(fd, "wb") as writer:
            before = os.fstat(reader.fileno())
            shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
            after = os.fstat(reader.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Checkpoint changed in place while copying; only atomic training publication is supported")
        snapshot = Path(temporary)
        return snapshot, file_sha256(snapshot)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


@torch.no_grad()
def integrate_prior(model, config, initial, mask, *, ode_steps, batch, progress=None):
    if ode_steps < 1 or batch < 1:
        raise ValueError("ODE steps and patch batch must be positive")
    if initial.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError("Native initial volume and FOV must have identical shapes")
    volume = initial.clone()
    volume.masked_fill_(~mask, 0.)
    for index in range(ode_steps):
        started = time.monotonic()
        volume = prior_step(model, config, volume, index / ode_steps, 1 / ode_steps, batch=batch)
        volume.masked_fill_(~mask, 0.)
        if not torch.isfinite(volume).all():
            raise FloatingPointError("The prior produced non-finite native attenuation")
        if progress:
            progress(index + 1, volume, time.monotonic() - started)
    return volume


def comparison_png(path, initial, result, payload, identity, *, checkpoint_step, ode_completed):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    z, y, x = identity["slices_zyx"]
    sz, sy, sx = payload["spacing_zyx_mm"]
    selectors = ((z, slice(None), slice(None)), (slice(None), y, slice(None)),
                 (slice(None), slice(None), x))
    aspects = (sy / sx, sz / sx, sz / sy)
    labels = (f"Axial: saved z={z}", f"Coronal: y={y}", f"Sagittal: x={x}")
    figure, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    for row, (selector, aspect, label) in enumerate(zip(selectors, aspects, labels)):
        source = initial[selector].detach().float().cpu().numpy()
        target = result[selector].detach().float().cpu().numpy()
        for column, array in enumerate((source, target, target - source)):
            axis = axes[row, column]
            if column == 2:
                artist = axis.imshow(array, cmap="coolwarm", vmin=-identity["delta_window_mu"],
                                     vmax=identity["delta_window_mu"], aspect=aspect, interpolation="nearest")
            else:
                artist = axis.imshow(array, cmap="gray", vmin=identity["window_mu"][0],
                                     vmax=identity["window_mu"][1], aspect=aspect, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_ylabel(label)
            if row == 0:
                axis.set_title(("Measured FDK input", "Prior-only result", "Result - input")[column])
            if row == 2:
                figure.colorbar(artist, ax=axis, fraction=.035, pad=.02, label="attenuation / mm")
    partial = "FINAL" if ode_completed == identity["ode_steps"] else "PARTIAL"
    shifted = isinstance(payload.get("domain_shift"), dict) and payload["domain_shift"].get("override_requested") is True
    figure.suptitle(f"Case {payload['case_id']} | EMA training step {checkpoint_step:,}\n"
                   f"{partial}: prior-only, no ground truth | Euler {ode_completed}/{identity['ode_steps']}\n"
                   "Full native ROI; no motion fitting or projection data correction"
                   + ("\nDOMAIN SHIFT (research view): acquisition differs from the training cohort" if shifted else ""),
                   fontsize=12)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    figure.savefig(temporary, dpi=125, facecolor="white")
    plt.close(figure)
    os.replace(temporary, path)


@torch.no_grad()
def attenuation_change_metrics(initial, result, mask):
    squared = absolute = total = negative = 0.
    for start in range(0, initial.shape[0], 16):
        support = mask[start:start + 16]
        difference = (result[start:start + 16] - initial[start:start + 16])[support]
        squared += float(difference.double().square().sum())
        absolute += float(difference.double().abs().sum())
        total += int(support.sum())
        negative += int((result[start:start + 16][support] < 0).sum())
    return {"eval/severe_motion/change_rmse_mu": math.sqrt(squared / total),
            "eval/severe_motion/change_mae_mu": absolute / total,
            "eval/severe_motion/negative_fraction_in_fov": negative / total}


def evaluate_snapshot(snapshot, checkpoint_sha256, payload, output, identity, *,
                      device="cuda:0", save_volume=False, allow_shift=False):
    """Finish a fixed native-volume evaluation before publishing a completed report."""
    model = volume = initial = mask = None
    started = time.monotonic()
    output = Path(output)
    report = None
    try:
        # All validation occurs on CPU before the GPU is allocated.
        model, config, checkpoint = load_checkpoint(snapshot, device="cpu")
        domain_report = require_checkpoint_domains(payload, checkpoint, config, allow_shift=allow_shift)
        step = checkpoint.get("step")
        if type(step) is not int or step < 1:
            raise ValueError("Monitoring checkpoint must have a positive integer training step")
        contract = {"model_config": checkpoint["model_config"],
                    "training_provenance_sha256": canonical_sha256(checkpoint["provenance"]),
                    "weights_kind": checkpoint["weights_kind"]}
        require_fixed_json(output / "checkpoint_contract.json", contract, "Checkpoint training contract")
        destination = output / f"step_{step:07d}"
        destination.mkdir(parents=True, exist_ok=True)
        report_path = destination / "report.json"
        if report_path.exists():
            previous = json.loads(report_path.read_text())
            if previous.get("checkpoint_sha256") != checkpoint_sha256:
                raise ValueError("An existing monitoring step has different checkpoint bytes")
            if previous.get("evaluation_identity") != identity:
                raise ValueError("An existing monitoring step has a different evaluation protocol")
            if previous.get("status") == "completed":
                return previous
        stable_checkpoint = destination / "ema_checkpoint.pt"
        if stable_checkpoint.exists():
            if file_sha256(stable_checkpoint) != checkpoint_sha256:
                raise ValueError("A previous checkpoint snapshot at this step has changed")
            Path(snapshot).unlink(missing_ok=True)
        else:
            os.replace(snapshot, stable_checkpoint)
        report = {"format": REPORT_FORMAT, "status": "running", "step": step,
                  "checkpoint_step": step, "case_id": payload["case_id"],
                  "checkpoint_sha256": checkpoint_sha256,
                  "checkpoint_snapshot": str(stable_checkpoint.resolve()),
                  "evaluation_identity": identity, "model_config": checkpoint["model_config"],
                  "source_provenance": payload["source_provenance"],
                  "case_fingerprint": payload["case_fingerprint"],
                  "mode": "prior_only_qualitative_monitor", "ground_truth_available": False,
                  "domain_shift": domain_report,
                  "motion_parameters_estimated": False, "projection_data_consistency": False,
                  "quality_claim": "Not measured; changes from the input are not accuracy metrics",
                  "started_at_utc": utc_now(), "ode_completed": 0,
                  "images": {}, "scalars": {}, "history": []}
        atomic_json(report_path, report)
        del checkpoint
        target_device = torch.device(device)
        model = model.to(target_device).eval()
        initial = payload["initial_roi_mu"].to(target_device)
        mask = payload["fov_mask"].to(target_device)
        if target_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(target_device)

        def progress(completed, value, elapsed):
            report["ode_completed"] = completed
            report["history"].append({"ode_step": completed, "seconds": elapsed})
            report["elapsed_seconds"] = time.monotonic() - started
            if completed in {1, 5, 10} and completed != identity["ode_steps"]:
                path = destination / f"progress_ode_{completed:02d}.png"
                # Publish only after the complete PNG was atomically replaced.
                # TensorBoard can log these separate partial tags without making
                # the still-running full evaluation appear completed.
                partial = {"format": PROGRESS_FORMAT, "status": "partial", "step": step,
                           "checkpoint_step": step, "case_id": payload["case_id"],
                           "checkpoint_sha256": checkpoint_sha256,
                           "evaluation_identity": identity, "ode_completed": completed,
                           "total_ode_steps": identity["ode_steps"],
                           "images": {f"eval/severe_motion/progress_ode_{completed:02d}": path.name},
                           "scalars": {}}
                partial_path = path.with_suffix(".json")
                if partial_path.exists():
                    published = json.loads(partial_path.read_text())
                    if not path.exists() or file_sha256(path) != published.get("image_sha256"):
                        raise ValueError("Published partial PNG changed or disappeared")
                    partial["image_sha256"] = published["image_sha256"]
                else:
                    comparison_png(path, payload["initial_roi_mu"], value, payload, identity,
                                   checkpoint_step=step, ode_completed=completed)
                    partial["image_sha256"] = file_sha256(path)
                require_fixed_json(partial_path, partial, "Published partial evaluation")
                report["latest_progress_image"] = path.name
            atomic_json(report_path, report)
            print(json.dumps({"phase": "evaluation", "checkpoint_step": step,
                              "ode_step": completed, "ode_steps": identity["ode_steps"],
                              "seconds": elapsed}), flush=True)

        volume = integrate_prior(model, config, initial, mask, ode_steps=identity["ode_steps"],
                                 batch=identity["patch_batch"], progress=progress)
        report["scalars"] = attenuation_change_metrics(initial, volume, mask)
        comparison_png(destination / "comparison.png", payload["initial_roi_mu"], volume,
                       payload, identity, checkpoint_step=step, ode_completed=identity["ode_steps"])
        if save_volume:
            np.save(destination / "prior_only_roi_mu.npy", volume.cpu().numpy(), allow_pickle=False)
            report["volume"] = "prior_only_roi_mu.npy"
        if target_device.type == "cuda":
            report["cuda_peak_allocated_gib"] = torch.cuda.max_memory_allocated(target_device) / 2**30
            report["cuda_peak_reserved_gib"] = torch.cuda.max_memory_reserved(target_device) / 2**30
        report.update(status="completed", completed_at_utc=utc_now(),
                      elapsed_seconds=time.monotonic() - started,
                      images={"eval/severe_motion/comparison": "comparison.png"})
        atomic_json(report_path, report)
        atomic_json(output / "latest_evaluation.json", report)
        return report
    except BaseException as exc:
        if report is not None:
            report.update(status="failed", failed_at_utc=utc_now(),
                          failure={"type": type(exc).__name__, "message": str(exc)})
            atomic_json(report_path, report)
        raise
    finally:
        del model, volume, initial, mask
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.empty_cache()


def checkpoint_step(path):
    # Open once: training replaces the path atomically while this file remains readable.
    with open(path, "rb") as stream:
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    value = checkpoint.get("step")
    if type(value) is not int or value < 1:
        raise ValueError("Latest checkpoint has an invalid training step")
    return value


def evaluation_due(step, attempted_steps, every):
    if every < 1:
        raise ValueError("Monitoring interval must be positive")
    if not attempted_steps:
        return True
    latest = max(attempted_steps)
    return step > latest and step // every > latest // every


def run(args):
    torch.set_num_threads(args.threads)
    if args.every < 1 or not 1 <= args.poll_seconds <= 60 or args.threads < 1:
        raise ValueError("Monitoring interval/threads must be positive; poll interval must be 1..60 seconds")
    if args.device.startswith("cuda") and args.device not in ("cuda", "cuda:0"):
        raise ValueError("This clinical monitoring job is restricted to GPU0")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".monitor.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another evaluator already owns this monitoring output") from exc
        payload = load_monitor_input(args.input)
        input_sha = file_sha256(args.input)
        identity = evaluation_identity(payload, input_sha, ode_steps=args.ode_steps, batch=args.batch_size,
                                       slices_zyx=args.slices_zyx,
                                       window_mu=(args.window_min, args.window_max),
                                       delta_window_mu=args.delta_window)
        require_fixed_json(output / "evaluation_identity.json", identity, "Fixed monitoring input/protocol")
        attempted = set()
        for path in output.glob("step_*/report.json"):
            report = json.loads(path.read_text())
            if report.get("evaluation_identity") != identity:
                raise ValueError("Saved evaluations differ from the fixed monitoring protocol")
            if report.get("status") in ("completed", "failed"):
                attempted.add(int(report["checkpoint_step"]))
        while True:
            snapshot = None
            if Path(args.checkpoint).exists():
                step = checkpoint_step(args.checkpoint)
                if not args.watch or evaluation_due(step, attempted, args.every):
                    if file_sha256(args.input) != input_sha:
                        raise ValueError("Fixed monitoring input changed while the watcher was running")
                    try:
                        snapshot, digest = snapshot_checkpoint(args.checkpoint, output)
                        report = evaluate_snapshot(snapshot, digest, payload, output, identity,
                                                   device=args.device, save_volume=args.save_volume,
                                                   allow_shift=args.allow_domain_shift)
                        attempted.add(int(report["checkpoint_step"]))
                        print(json.dumps({"phase": "evaluation_completed", "step": report["step"],
                                          "case_id": report["case_id"], "output": str(output)}), flush=True)
                    finally:
                        if snapshot is not None:
                            snapshot.unlink(missing_ok=True)
                    if not args.watch:
                        return report
            elif not args.watch:
                raise FileNotFoundError(args.checkpoint)
            time.sleep(args.poll_seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ode-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--slices-zyx", type=int, nargs=3)
    parser.add_argument("--window-min", type=float, default=0.)
    parser.add_argument("--window-max", type=float, default=.045)
    parser.add_argument("--delta-window", type=float, default=.01)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--every", type=int, default=10000)
    parser.add_argument("--poll-seconds", type=float, default=30.)
    parser.add_argument("--save-volume", action="store_true")
    parser.add_argument("--allow-domain-shift", action="store_true",
                        help="evaluate a monitor input prepared with --allow-domain-shift (different acquisition; "
                             "reported as a research view, never a validated result)")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
