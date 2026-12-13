"""Test clinical reconstruction before enabling training or measured inference.

Diagnostic runs use the existing CPU reference with explicit native conventions.
They always remain blocked for production. No alignment or fitted
intensity gain is used to improve the reference comparison.

Synthetic training requires reconstruction/derivative integrity; the measured
forward residual is recorded separately. Measured inference additionally requires
the original 25% residual limit. Neither result classifies patient motion.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import time

import numpy as np
import torch

from clinical.data import (ARRAY_KEYS, DEFAULT_PACKAGE, PURPOSE_GATE_SCHEMA, GATE_THRESHOLDS,
                           PURPOSE_GATE_CHECKS, case_fingerprint,
                           close_case, file_sha256, load_case, operator_source_hashes,
                           read_json, set_gate_purposes, write_json_new)
from clinical.runtime import build_operator, load_inputs, reference_overlap, physical_support_report


def comparison(result, reference, mask):
    good = mask & np.isfinite(result) & np.isfinite(reference)
    if np.count_nonzero(good) < 32:
        raise ValueError("Insufficient valid overlap with the stored reconstruction")
    left, right = result[good].astype(np.float64), reference[good].astype(np.float64)
    error = left - right
    denominator = np.linalg.norm(right)
    if denominator == 0 or min(np.std(left), np.std(right)) == 0:
        raise ValueError("Reference or reconstruction is empty/constant inside its FOV")
    return {"voxels": int(good.sum()), "rmse_native_mu": float(np.sqrt(np.mean(error**2))),
            "relative_rmse": float(np.linalg.norm(error) / denominator),
            "correlation": float(np.corrcoef(left, right)[0, 1]),
            "mean_error_native_mu": float(error.mean()),
            "reference_mean_native_mu": float(right.mean()),
            "reconstruction_mean_native_mu": float(left.mean()),
            "alignment_applied": False, "fitted_intensity_scale_applied": False}


def save_montage(path, result, reference, mask, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = reference[mask]
    lo, hi = np.percentile(values, [5, 99])
    d, h, w = reference.shape
    indices = [(d // 2, slice(None), slice(None)),
               (slice(None), h // 2, slice(None)),
               (slice(None), slice(None), w // 2)]
    figure, axes = plt.subplots(3, 3, figsize=(10, 8))
    difference = result - reference
    diff_max = max(float(np.percentile(np.abs(difference[mask]), 99)), 1e-8)
    for row, index in enumerate(indices):
        for col, array in enumerate((reference, result, difference)):
            axes[row, col].imshow(array[index], cmap="gray" if col < 2 else "coolwarm",
                                  vmin=lo if col < 2 else -diff_max,
                                  vmax=hi if col < 2 else diff_max, origin="lower")
            axes[row, col].axis("off")
    for ax, title in zip(axes[0], ("Stored native FDK crop", "Candidate reconstruction", "Difference (no fitted gain)")):
        ax.set_title(title, fontsize=10)
    figure.suptitle(f"Diagnostic only | relative RMSE={metrics['relative_rmse']:.3f}, correlation={metrics['correlation']:.3f}")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def gradient_probe(sample, gate):
    """Check the deployed derivative with two fixed, resolvable CUDA secants.

    CUDA tex3D interpolation quantizes fractions, so very small differences on
    this coarse phantom are dominated by quantization. The continuous derivative
    must match both larger fixed secants and its autograd contraction; thresholds
    stay unchanged. See gradient_diagnostic/ for the original step sweep.
    """
    from fm3d.rigid_motion import bridge_P_and_dP, params_to_Pmot

    settings = dict(gate["settings"], volume_bin=16, detector_bin=16, fdk_mode="legacy",
                    view_stride=max(1, sample["projections"].shape[0] // 4), backend="leap")
    device = gate.get("execution_environment", {}).get("requested_device", "cuda")
    op = build_operator(sample, {"settings": settings}, device)
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n, device=device)
                              for n in op.volume_shape_zyx], indexing="ij")
    volume = .02 * torch.exp(-((x - .13)**2 + 1.4 * (y + .08)**2 + 1.8*z**2) / .15)
    theta = torch.zeros((op.n_views, 6), device=device)
    theta[:, 0] = torch.linspace(-2, 2, op.n_views, device=device)
    theta[:, 4] = torch.linspace(.015, -.015, op.n_views, device=device)
    scalar = torch.tensor(.3, device=device, requires_grad=True)
    p = params_to_Pmot(theta * scalar, op.P_nom)
    projected = op.project(volume, p)
    # Energy-like contraction avoids the nearly cancelling oscillatory objective
    # whose 7e-7 derivative was smaller than CUDA finite-difference noise.
    probe = projected.detach()
    objective = (projected * probe).mean()
    derivative, = torch.autograd.grad(objective, scalar)
    secants = []
    with torch.no_grad():
        p, pdot = bridge_P_and_dP(theta, op.P_nom, torch.tensor(.3, device=device))
        _, analytic = op.project_tangent(volume, p, pdot)
        analytic_scalar = (analytic * probe).mean()
        contraction_relative = float((derivative - analytic_scalar).abs() /
                                     torch.maximum(derivative.abs(), analytic_scalar.abs()).clamp_min(1e-10))
        for step in (.1, .05):
            positive = op.project(volume, params_to_Pmot(theta * (.3 + step), op.P_nom))
            negative = op.project(volume, params_to_Pmot(theta * (.3 - step), op.P_nom))
            fd = (positive - negative) / (2 * step)
            relative = float((analytic - fd).norm() / fd.norm().clamp_min(1e-12))
            fd_scalar = (fd * probe).mean()
            grad_relative = float((derivative - fd_scalar).abs() /
                                  torch.maximum(derivative.abs(), fd_scalar.abs()).clamp_min(1e-10))
            secants.append({"step": step, "directional_tangent_relative_error": relative,
                            "autograd_direction_relative_error": grad_relative})
    relative = max(row["directional_tangent_relative_error"] for row in secants)
    grad_relative = max(row["autograd_direction_relative_error"] for row in secants)
    return {"directional_tangent_relative_error": relative,
            "autograd_direction_relative_error": grad_relative,
            "autograd_tangent_contraction_relative_error": contraction_relative,
            "finite_difference_secants": secants,
            "objective": "mean(projected * stop_gradient(projected))",
            "autograd_direction": float(derivative),
            "passed": bool(np.isfinite(relative) and np.isfinite(grad_relative)
                           and np.isfinite(contraction_relative) and abs(float(derivative)) > 1e-10
                           and relative < .1 and grad_relative < .1 and contraction_relative < .1),
            "volume_shape_zyx": list(op.volume_shape_zyx),
            "scope": "smooth phantom, representative calibrated views; not clinical motion accuracy"}


def projection_comparison(predicted, measured, valid):
    """Measure A(FDK(y))-y without conflating its magnitude with data validity."""
    if (predicted.shape != measured.shape or valid.shape != measured.shape
            or valid.dtype != torch.bool or measured.numel() == 0):
        raise ValueError("Projection values and boolean support must have matching nonempty shapes")
    measured_finite = bool(torch.isfinite(measured).all())
    predicted_finite = bool(torch.isfinite(predicted).all())
    if not measured_finite or not predicted_finite:
        raise ValueError("Nonfinite measured or forward-projected data")
    # Count in integers so exactly 95/100 rays is not rounded below 0.95 in fp32.
    fraction = int(valid.sum()) / valid.numel()
    if not bool(valid.any()) or fraction < GATE_THRESHOLDS["projection_valid_fraction_min"]:
        raise ValueError(f"Insufficient valid projection support ({fraction:.3%}; minimum 95%)")
    measured_norm = measured[valid].norm()
    if not bool(torch.isfinite(measured_norm)) or float(measured_norm) <= 1e-12:
        raise ValueError("Measured projections are empty or have nonfinite norm on the valid support")
    relative = float((predicted[valid] - measured[valid]).norm() / measured_norm)
    if not np.isfinite(relative):
        raise ValueError("Nonfinite projection residual")
    return {"relative_rmse": relative, "valid_fraction": fraction,
            "measured_valid_l2": float(measured_norm), "measured_finite": measured_finite,
            "predicted_finite": predicted_finite, "fitted_scale_applied": False}


def run(args):
    purpose = getattr(args, "purpose", "inference")
    if purpose not in PURPOSE_GATE_CHECKS:
        raise ValueError("Gate purpose must be training or inference")
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    start_source_hashes = operator_source_hashes()
    sample = load_case(args.package, args.case)
    settings = {"volume_bin": args.volume_bin, "detector_bin": args.detector_bin,
                "view_stride": args.view_stride, "backend": args.backend,
                "fdk_mode": args.fdk_mode,
                "grid_policy": args.grid_policy,
                "convention": read_json(args.convention) if args.convention else {"rotation_sign": 1}}
    checks = dict.fromkeys(PURPOSE_GATE_CHECKS["inference"], False)
    report = {"schema": PURPOSE_GATE_SCHEMA, "case_id": args.case, "status": "blocked",
              "data_fingerprint": case_fingerprint(sample), "settings": settings,
              "timestamp": datetime.now(timezone.utc).isoformat(), "checks": checks,
              "execution_environment": {"python": platform.python_version(),
                                        "torch": str(torch.__version__), "numpy": np.__version__,
                                        "cuda_build": torch.version.cuda,
                                        "cuda_available": torch.cuda.is_available(),
                                        "requested_device": args.device},
              "thresholds": dict(GATE_THRESHOLDS),
              "projection_residual_role": "measured-inference model check; not a motion label or synthetic-training exclusion",
              "permitted_purposes": [], "blockers": []}
    try:
        print("Checking complete NPY file hashes...", flush=True)
        hashes = {key: file_sha256(sample["_paths"][key]) for key in ARRAY_KEYS}
        checks["payload_integrity"] = all(hashes[key] == sample["metadata"]["arrays"][key]["npy_sha256"]
                                           for key in ARRAY_KEYS)
        report["npy_sha256"] = hashes
        if not checks["payload_integrity"]:
            raise ValueError("Packaged NPY file checksum mismatch")
        checks["full_acquisition"] = args.detector_bin == args.view_stride == 1
        checks["full_scan_supported"] = abs(sample["metadata"]["projection_geometry"]["scan_angle_degrees"] - 360) < 1e-4
        checks["leap_cuda_backend"] = args.backend == "leap" and args.device.startswith("cuda") and torch.cuda.is_available()
        op = build_operator(sample, report, args.device)
        checks["coordinate_convention"] = op.geometry_adapter.verified
        report["geometry_evidence"] = op.geometry_adapter.evidence
        report["operator"] = op.describe()
        report["computational_grid"] = physical_support_report(
            sample, op.volume_shape_zyx, op.spacing_xyz_mm)
        checks["full_volume_support"] = report["computational_grid"]["full_support_preserved"]
        print(f"Reconstructing full support {op.volume_shape_zyx}, backend={args.backend}...", flush=True)
        inputs = load_inputs(sample, report, args.device)
        with torch.no_grad():
            reconstructed = op.fdk(inputs["projections"])
        if not torch.isfinite(reconstructed).all():
            raise ValueError("Nonfinite FDK reconstruction")
        recon = reconstructed.cpu().numpy()
        result, reference, mask = reference_overlap(sample, recon, report)
        metrics = comparison(result, reference, mask)
        report["native_reference_comparison"] = metrics
        checks["native_reference_agreement"] = (metrics["relative_rmse"] <= GATE_THRESHOLDS["reference_relative_rmse_max"]
                                                  and metrics["correlation"] >= GATE_THRESHOLDS["reference_correlation_min"])
        np.save(output / "full_reconstruction_mu.npy", recon, allow_pickle=False)
        np.savez_compressed(output / "reference_overlap.npz", reconstruction=result,
                            reference=reference, mask=mask)
        save_montage(output / "reference_comparison.png", result, reference, mask, metrics)
        print(f"Reference overlap: {metrics}", flush=True)
        if args.backend == "leap":
            with torch.no_grad():
                predicted = op.project(reconstructed)
                valid = inputs["mask"] & op.valid_projection_mask
                measured = inputs["projections"]
                report["projection_consistency"] = projection_comparison(predicted, measured, valid)
            checks["projection_data_integrity"] = True
            checks["projection_consistency"] = (report["projection_consistency"]["relative_rmse"]
                                                 <= GATE_THRESHOLDS["projection_relative_rmse_max"])
            report["gradient_probe"] = gradient_probe(sample, report)
            checks["operator_geometry_gradient"] = report["gradient_probe"]["passed"]
        else:
            report["projection_consistency"] = {"status": "not_executed", "reason": "CPU reference is not the production Joseph/VD pair"}
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"], flush=True)
    finally:
        if case_fingerprint(sample) != report["data_fingerprint"]:
            checks["payload_integrity"] = False
            report["error"] = "Clinical files changed during validation"
        close_case(sample)
    end_source_hashes = operator_source_hashes()
    checks["operator_sources_stable"] = start_source_hashes == end_source_hashes
    set_gate_purposes(report, purpose)
    report["operator_source_hashes"] = start_source_hashes
    report["elapsed_seconds"] = time.monotonic() - started
    write_json_new(output / "gate.json", report)
    print(f"Gate purpose={purpose}, status={report['status']}; {output / 'gate.json'}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--case", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--purpose", choices=("training", "inference"), default="inference",
                        help="Training requires synthetic-bridge integrity; inference also requires measured forward fit")
    parser.add_argument("--backend", choices=("leap", "torch_reference"), default="leap")
    parser.add_argument("--fdk-mode", choices=("source_native", "legacy"), default="source_native",
                        help="Source-derived clinical filtering or explicit legacy FM3D comparison")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--grid-policy", choices=("isotropic", "native"), default="isotropic",
                        help="Isotropic full physical support for LEAP; native anisotropic grid is CPU diagnostic only")
    parser.add_argument("--volume-bin", type=int, default=2)
    parser.add_argument("--detector-bin", type=int, default=1)
    parser.add_argument("--view-stride", type=int, default=1)
    parser.add_argument("--convention", help="Explicit source-verified convention JSON; absent means diagnostic candidate")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    report = run(args)
    raise SystemExit(0 if report["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
