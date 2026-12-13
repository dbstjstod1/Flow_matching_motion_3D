"""Clinical measured-projection predictor / rigid-motion fit / FDK correction.

Uses the shared U-Net, overlap patch predictor, rigid projection-matrix composition,
and existing FDK operator. Motion is bounded piecewise-linear knot interpolation
with first-view gauge fixed. It is fitted to measured projections using geometry
gradients; this is an explicit simpler parameterization than the legacy estimator.
The data correction is the legacy filtered-residual form with a monotone measured
residual line search. No claim of an exact adjoint or paired clean clinical target.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fm3d.rigid_motion import params_to_Pmot
from .model import acquisition_domain, inference_domain_report, load_checkpoint, prior_step, validate_volume_shape
from .roi import ClinicalROI


@torch.no_grad()
class NetworkDomainState:
    """Track the network-domain image L(volume) across consecutive prior steps.

    The prior's own updates are added in the network domain exactly as during
    training (one application of L to the bridge), while external full-grid
    changes (data corrections) are mapped through the linear L. Re-extracting
    the lifted volume at every step would apply L to an already L-filtered delta
    (a double low-pass under the low-pass ROI policy), which training never saw.
    """

    def __init__(self, roi, volume):
        self.roi = roi
        self.network = roi.extract(volume) if roi is not None else None

    def prior(self, model, config, volume, t, dt, *, batch=4):
        if self.roi is None:
            return prior_step(model, config, volume, t, dt, batch=batch)
        updated = prior_step(model, config, self.network, t, dt, batch=batch)
        lifted = volume + self.roi.lift_delta(updated - self.network)
        self.network = updated
        return lifted

    def external_update(self, before, after):
        """Register a full-grid change made outside the prior (e.g. a data step)."""
        if self.roi is not None and after is not before:
            self.network = self.network + self.roi.extract(after - before)


def prior_step_full_volume(model, config, volume, t, dt, *, batch=4, roi=None):
    """One prior step on the full grid, lifting only its supported ROI delta."""
    return NetworkDomainState(roi, volume).prior(model, config, volume, t, dt, batch=batch)


def motion_from_knots(controls: torch.Tensor, views: int, trans_mm_p2p: float,
                      rot_deg_p2p: float) -> torch.Tensor:
    """Return [V,6] [mm,rad], bounded by half-swing with the first pose zero."""
    if controls.ndim != 2 or controls.shape[1] != 6 or controls.shape[0] < 1 or views < 2:
        raise ValueError("Motion controls must be [knots-1,6], with >=2 views and knots")
    if trans_mm_p2p < 0 or rot_deg_p2p < 0:
        raise ValueError("Motion amplitudes are nonnegative peak-to-peak values")
    limits = controls.new_tensor([trans_mm_p2p / 2] * 3 + [math.radians(rot_deg_p2p) / 2] * 3)
    nodes = torch.cat([torch.zeros_like(controls[:1]), torch.tanh(controls)], dim=0) * limits
    return F.interpolate(nodes.T[None], size=views, mode="linear", align_corners=True)[0].T


def projection_loss(predicted, measured, mask):
    if predicted.shape != measured.shape or mask.shape != measured.shape:
        raise ValueError("Measured, predicted and valid-mask projection shapes must match")
    count = mask.sum()
    if count <= 0:
        raise ValueError("No valid measured rays remain for motion/data consistency")
    result = ((predicted - measured).square() * mask).sum() / count
    if not torch.isfinite(result):
        raise FloatingPointError("Non-finite measured-projection residual")
    return result


def refine_motion(op, volume, measured, mask, controls, *, iters: int, lr: float,
                  trans_mm_p2p: float, rot_deg_p2p: float, smoothness: float = 1e-3):
    """Bounded differentiable pose fit; retain the best measured residual iterate."""
    if iters < 1:
        return controls.detach(), []
    if not getattr(op, "supports_geometry_grad", False):
        raise ValueError("This operator has no validated geometry gradient for blind motion fitting")
    parameter = torch.nn.Parameter(controls.detach().clone())
    optimizer = torch.optim.Adam([parameter], lr=lr)
    best, best_loss, trace = controls.detach().clone(), float("inf"), []
    for iteration in range(iters + 1):
        theta = motion_from_knots(parameter, measured.shape[0], trans_mm_p2p, rot_deg_p2p)
        P = params_to_Pmot(theta, op.P_nom)
        loss = projection_loss(op.project(volume.detach(), P), measured, mask)
        scalar = float(loss.detach())
        if scalar < best_loss:
            best, best_loss = parameter.detach().clone(), scalar
        trace.append(scalar)
        if iteration == iters:
            break
        optimizer.zero_grad(set_to_none=True)
        # Smooth normalized controls, keeping mm/radian scales out of this penalty.
        bounded = torch.cat([torch.zeros_like(parameter[:1]), torch.tanh(parameter)], dim=0)
        penalty = (bounded[2:] - 2 * bounded[1:-1] + bounded[:-2]).square().mean() if len(bounded) > 2 else 0.0
        objective = loss / measured.square().mul(mask).sum().div(mask.sum()).clamp_min(1e-12) + smoothness * penalty
        objective.backward()
        torch.nn.utils.clip_grad_norm_([parameter], 1.0, error_if_nonfinite=True)
        optimizer.step()
    return best, trace


@torch.no_grad()
def fdk_data_step(op, volume, measured, mask, P, *, step: float = 0.25,
                  backtracks: int = 5):
    """One filtered residual step accepted only when measured ray MSE decreases."""
    predicted = op.project(volume, P)
    before = projection_loss(predicted, measured, mask)
    correction = op.fdk((measured - predicted) * mask, P)
    if not torch.isfinite(correction).all():
        raise FloatingPointError("Non-finite FDK data correction")
    eta = step
    for _ in range(backtracks + 1):
        candidate = (volume + eta * correction).clamp_min(0)
        after = projection_loss(op.project(candidate, P), measured, mask)
        if after <= before:
            return candidate, {"mse_before": float(before), "mse_after": float(after), "accepted_step": eta}
        eta *= 0.5
    return volume, {"mse_before": float(before), "mse_after": float(before), "accepted_step": 0.0}


def run_inference(args):
    from .data import case_fingerprint, close_case, file_sha256, load_case, require_gate
    from .runtime import build_operator, load_inputs

    if (args.ode_steps < 1 or args.motion_iters < 0 or args.knots < 2 or args.patch_batch < 1
            or args.trans_mm_p2p < 0 or args.rot_deg_p2p < 0 or args.motion_lr <= 0
            or args.motion_smoothness < 0 or not 0 < args.dc_step <= 1):
        raise ValueError("Invalid inference step, motion, patch, or correction configuration")
    if args.motion_iters == 0 and not args.prior_only:
        raise ValueError("Blind inference needs motion iterations; choose --prior-only for the explicit diagnostic")
    sample = load_case(args.package, args.case)
    try:
        fingerprint = case_fingerprint(sample)
        gate = require_gate(args.gate, args.case, fingerprint, purpose="inference")
        model, config, checkpoint = load_checkpoint(args.checkpoint, device=args.device)
        checkpoint_sha256 = file_sha256(args.checkpoint)
        op = build_operator(sample, gate, device=args.device)
        domain = acquisition_domain(sample, gate, op)
        domain_report = inference_domain_report(
            domain, checkpoint["provenance"]["acquisition_domains"],
            allow_shift=getattr(args, "allow_domain_shift", False))
        prior_domains = checkpoint["provenance"].get("prior_domains", [])
        roi = ClinicalROI.from_sample_for_domain(sample, op, prior_domains[0]) if prior_domains else None
        if roi is not None:
            roi.require_prior_domains(prior_domains)
        if not args.prior_only and not getattr(op, "supports_geometry_grad", False):
            raise ValueError("Blind clinical inference requires the validated LEAP geometry-gradient backend")
        inputs = load_inputs(sample, gate, device=args.device)
    finally:
        # The operator owns copied geometry and load_inputs owns the measurement
        # tensor. Raw clinical memory maps must close on both success and failure.
        close_case(sample)
    measured = inputs["projections"]
    mask = inputs["mask"].to(dtype=measured.dtype, device=measured.device)
    mask = mask * op.valid_projection_mask.to(dtype=measured.dtype, device=measured.device)
    if not torch.isfinite(measured).all() or not mask.any():
        raise ValueError("Measured projections are non-finite or have no valid ray support")
    with torch.no_grad():
        initial = op.fdk(measured).detach()
    validate_volume_shape(roi.mask.shape if roi else initial.shape, config)
    if not torch.isfinite(initial).all():
        raise FloatingPointError("Initial measured FDK is non-finite")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    volume = initial.clone()
    controls = torch.zeros(args.knots - 1, 6, device=measured.device)
    history = []
    network_state = NetworkDomainState(roi, volume)
    for index in range(args.ode_steps):
        t, dt = index / args.ode_steps, 1 / args.ode_steps
        predicted = network_state.prior(model, config, volume, t, dt, batch=args.patch_batch)
        if args.prior_only:
            volume = predicted
            history.append({"step": index + 1, "t": t, "mode": "prior_only_diagnostic"})
        else:
            controls, trace = refine_motion(
                op, predicted, measured, mask, controls, iters=args.motion_iters,
                lr=args.motion_lr, trans_mm_p2p=args.trans_mm_p2p,
                rot_deg_p2p=args.rot_deg_p2p, smoothness=args.motion_smoothness)
            theta = motion_from_knots(controls, measured.shape[0], args.trans_mm_p2p, args.rot_deg_p2p)
            P = params_to_Pmot(theta, op.P_nom)
            volume, correction = fdk_data_step(op, predicted, measured, mask, P, step=args.dc_step)
            network_state.external_update(predicted, volume)
            history.append({"step": index + 1, "t": t, "motion_fit_mse": trace,
                            "data_correction": correction})
        print(json.dumps(history[-1]), flush=True)
    theta = motion_from_knots(controls, measured.shape[0], args.trans_mm_p2p, args.rot_deg_p2p)
    with torch.no_grad():
        before = float(projection_loss(op.project(initial), measured, mask))
        after = float(projection_loss(op.project(volume, params_to_Pmot(theta, op.P_nom)), measured, mask))
    np.save(output / "initial_fdk_mu.npy", initial.cpu().numpy(), allow_pickle=False)
    np.save(output / "reconstruction_mu.npy", volume.cpu().numpy(), allow_pickle=False)
    np.save(output / "motion_theta_mm_rad.npy", theta.detach().cpu().numpy(), allow_pickle=False)
    training_ids = checkpoint["provenance"].get("training_case_ids", [])
    report = {"format": "clinical_fm3d.inference-report.v1", "case_id": args.case,
              "data_fingerprint": fingerprint, "gate_report": str(Path(args.gate).resolve()),
              "gate_report_sha256": gate["_report_sha256"],
              "checkpoint": str(Path(args.checkpoint).resolve()),
              "checkpoint_sha256": checkpoint_sha256,
              "operator_source_hashes": gate["operator_source_hashes"],
              "mode": "prior_only_diagnostic" if args.prior_only else "prior_motion_filtered_residual",
              "motion_parameterization": "bounded piecewise-linear knots; first-view pose fixed at zero",
              "target_units": "attenuation per mm; motion translations mm and rotations axis-angle radians",
              "reconstruction_shape_zyx": list(volume.shape),
              "operator_settings": gate.get("settings"),
              "acquisition_domain": domain,
              "prior_domain": roi.prior_domain if roi else None,
              "prior_update_support": "native cropped FOV delta lifted into full grid; zero outside ROI" if roi else "full computational grid",
              **domain_report,
              "development_only": checkpoint["provenance"].get("development_only", True),
              "case_used_for_training": args.case in training_ids,
              "measurement_residual_mse": {"initial": before, "final": after},
              "clinical_correction_accuracy": "not measured; no paired clean clinical ground truth",
              "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "history": history}
    (output / "inference_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="data/motion3d_dataset")
    parser.add_argument("--case", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ode-steps", type=int, default=30)
    parser.add_argument("--motion-iters", type=int, default=3)
    parser.add_argument("--knots", type=int, default=10)
    parser.add_argument("--trans-mm-p2p", type=float, default=5.0)
    parser.add_argument("--rot-deg-p2p", type=float, default=5.0)
    parser.add_argument("--motion-lr", type=float, default=0.03)
    parser.add_argument("--motion-smoothness", type=float, default=1e-3)
    parser.add_argument("--dc-step", type=float, default=0.25)
    parser.add_argument("--patch-batch", type=int, default=4)
    parser.add_argument("--prior-only", action="store_true",
                        help="Explicit prior-only diagnostic; performs no blind motion or data correction")
    parser.add_argument("--allow-domain-shift", action="store_true",
                        help="Allow an explicitly reported prior-domain research experiment only after "
                             "all reconstruction gates pass; preserves physical grid/values")
    args = parser.parse_args(argv)
    try:
        return run_inference(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"Clinical inference blocked: {exc}\n")


if __name__ == "__main__":
    main()
