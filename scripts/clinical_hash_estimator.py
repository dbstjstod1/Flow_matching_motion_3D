"""Clinical Hash-INR pose fitting adapted to the existing CQ500 projector interface.

Source of the objective and settings:
data/clinical_validation/20261024/normal8_measured_v9/clinical_loop_est.py
(latest normalized version, 2026-10-29). This module changes only pose fitting:
it does not load a clinical image prior or impose clinical ROI/scanner geometry.
Both pipelines initialize D0 from their initial loop image before the first prior
update. Clinical inference first applies three ADMM sweeps to FDK; the existing
CQ500 loop has no such initialization sweeps and starts from cold FDK. Accordingly,
the caller initializes CQ500 D0 from the full-resolution cold FDK. This preserves
the initial-loop normalization rule, not the clinical initialization procedure.
The same denominator and Adam state survive coarse-to-fine changes.
Relative L1 and smoothness coefficients may be selected on CQ500 validation
cases; their defaults reproduce the clinical values. The architecture, L2=0,
normalization rule, and optimizer settings remain fixed.
"""

from __future__ import annotations

import math

import torch

from fm3d.motion_estimation import NetMotionEstimator
from fm3d.projector_3d import forward_project_3d_batched


def scale_invariant_data_term(pred, target, weight=None):
    """Clinical L2SI; the gain is fitted jointly over the supplied view batch."""
    if weight is None:
        gain = (pred * target).sum() / pred.square().sum().clamp_min(1e-12)
        return (gain * pred - target).square().mean()
    gain = (pred * target * weight).sum() / (pred.square() * weight).sum().clamp_min(1e-12)
    return ((gain * pred - target).square() * weight).sum() / weight.sum()


def clinical_pose_penalty(theta, *, l1=1.0, l2=0.0, smooth=1e4):
    """Mean-form penalties in mm/degrees; smoothness is non-cyclic second difference."""
    units = theta.new_tensor([1.0, 1.0, 1.0, 180.0 / math.pi, 180.0 / math.pi, 180.0 / math.pi])
    physical = theta * units
    penalty = theta.new_zeros(())
    if l1:
        penalty = penalty + l1 * physical.abs().mean()
    if l2:
        penalty = penalty + l2 * physical.square().mean()
    if smooth and len(theta) >= 3:
        d2 = physical[2:] - 2 * physical[1:-1] + physical[:-2]
        penalty = penalty + smooth * d2.square().mean()
    return penalty


def validate_relative_coefficient(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}.")
    return value


def normalized_clinical_objective(data_term, theta, baseline, *,
                                  relative_l1=1.0, relative_smooth=1e4):
    """Match clinical detachment: gradient of D does not include the penalty multiplier."""
    relative_l1 = validate_relative_coefficient(relative_l1, "relative_l1")
    relative_smooth = validate_relative_coefficient(relative_smooth, "relative_smooth")
    penalty = clinical_pose_penalty(theta, l1=relative_l1, l2=0.0, smooth=relative_smooth)
    return (data_term + data_term.detach() * penalty) / baseline


class ClinicalHashEstimator(NetMotionEstimator):
    """Scan-specific L8 hash MLP with persistent Adam and fixed initial-loss normalization."""

    def __init__(self, cfg, P_nom, u_coords, v_coords, device, *, lr=1e-3,
                 loss="l2si", relative_l1=1.0, relative_smooth=1e4, **kwargs):
        self.relative_l1 = validate_relative_coefficient(relative_l1, "relative_l1")
        self.relative_smooth = validate_relative_coefficient(relative_smooth, "relative_smooth")
        if loss != "l2si" or not math.isclose(lr, 1e-3, rel_tol=0, abs_tol=1e-15):
            raise ValueError("The clinical estimator requires loss='l2si' and lr=1e-3.")
        fixed = dict(enc="hash", n_levels=8, base_resolution=16, per_level_scale=1.5,
                     trans_max_mm=10.0, rot_max_deg=10.0, opt="adam", decay=1.0,
                     smooth_w=0.0)
        for key, expected in fixed.items():
            supplied = kwargs.pop(key, expected)
            if supplied != expected:
                raise ValueError(f"Clinical estimator requires {key}={expected!r}, got {supplied!r}.")
        super().__init__(cfg, P_nom, u_coords, v_coords, device, lr=lr, loss=loss,
                         **fixed, **kwargs)
        self.loss_norm_D0 = None
        self.baseline_details = None
        self.refine_calls = 0
        self.optimizer_steps = 0

    @torch.no_grad()
    def initialize_baseline(self, image, y_meas, *, P_nom=None, u=None, v=None,
                            dx=None, dy=None, dz=None, chunk_views=40):
        """Fix CQ500 D0 at zero poses, using its full-grid cold-FDK loop input.

        As in the clinical code, fit a separate gain in each 40-view chunk and
        average the chunk losses weighted by their number of views. Explicit
        geometry arguments allow initialization while self is on a coarse grid.
        Clinical D0 instead sees its FDK after three initial ADMM sweeps; CQ500
        intentionally retains its original loop without those clinical sweeps.
        """
        if self.loss_norm_D0 is not None:
            raise RuntimeError("D0 is already fixed; do not recompute it after prior or grid updates.")
        if image.ndim != 3 or y_meas.ndim != 3 or y_meas.shape[0] != self.V:
            raise ValueError("Expected image [z,y,x] and measured projections [view,row,column].")
        if chunk_views < 1:
            raise ValueError("chunk_views must be positive.")
        P = self.P_nom if P_nom is None else P_nom
        u = self.u if u is None else u
        v = self.v if v is None else v
        dx = self.dx if dx is None else dx
        dy = self.dy if dy is None else dy
        dz = self.dz if dz is None else dz
        total = 0.0
        for start in range(0, self.V, chunk_views):
            stop = min(start + chunk_views, self.V)
            pred = forward_project_3d_batched(
                image[None, None], P[start:stop][None], u, v,
                dx=dx, dy=dy, dz=dz)[0]
            total += float(scale_invariant_data_term(pred, y_meas[start:stop])) * (stop - start)
        raw = total / self.V
        if not math.isfinite(raw) or raw < 0:
            raise FloatingPointError(f"Invalid initial data term {raw}.")
        self.loss_norm_D0 = max(raw, 1e-12)
        self.baseline_details = dict(
            image="cold zero-pose FDK before first prior update", pose="zero",
            initialization_adaptation="CQ500 starts from cold FDK without initial DC; clinical D0 is measured after three initial ADMM sweeps. Both use their initial loop image before the first prior update.",
            image_shape_zyx=list(image.shape), detector_shape_vu=list(y_meas.shape[1:]),
            voxel_spacing_xyz=[float(dx), float(dy), float(dz)],
            chunk_views=chunk_views, initial_data_term=raw,
            normalization_scope="fixed full-resolution value for all coarse/fine outer steps")
        return self.loss_norm_D0

    def refine_global(self, image, y_meas, iters=30, *, prox_anchor=None, prox_lam=0.0):
        if self.loss_norm_D0 is None:
            raise RuntimeError("Initialize D0 from the cold full-grid FDK before any prior/refinement update.")
        if prox_lam != 0:
            raise ValueError("An extra proximal pose penalty is not part of the clinical configuration.")
        opt = self._opt()
        last = None
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            theta = self._theta()
            if self.views_per_iter is None or self.views_per_iter >= self.V:
                pred, target = self._project(image, theta), y_meas
            else:
                views = torch.randperm(self.V, device=self.device, generator=self._vgen)[:self.views_per_iter]
                pred, target = self._project(image, theta, views), y_meas[views]
            data = scale_invariant_data_term(pred, target)
            objective = normalized_clinical_objective(
                data, theta, self.loss_norm_D0,
                relative_l1=self.relative_l1, relative_smooth=self.relative_smooth)
            objective.backward()
            opt.step()
            last = objective.detach()
            self.optimizer_steps += 1
        if any(not bool(torch.isfinite(p).all()) for p in self.net.parameters()):
            raise FloatingPointError("Non-finite clinical Hash-INR parameters.")
        self.refine_calls += 1
        return float(last) if last is not None else float("nan")

    @torch.no_grad()
    def pose_activity(self):
        """Describe the final output without changing fitting state or random generators.

        Identical poses flag a constant trajectory; this alone does not diagnose
        the cause (for example, inactive hidden ReLU units).
        """
        theta = self._theta().detach()
        physical = theta.double() * theta.new_tensor(
            [1.0, 1.0, 1.0, 180.0 / math.pi, 180.0 / math.pi, 180.0 / math.pi],
            dtype=torch.float64)
        unique_rows = int(torch.unique(theta, dim=0).shape[0])
        return dict(
            views=int(theta.shape[0]), unique_rows=unique_rows,
            all_views_identical=unique_rows == 1,
            units=["mm"] * 3 + ["degree"] * 3,
            peak_to_peak_mm_deg=(physical.amax(0)-physical.amin(0)).cpu().tolist(),
            mean_absolute_mm_deg=physical.abs().mean(0).cpu().tolist())

    def diagnostic_config(self):
        return dict(
            estimator="clinical_hash_inr_normalized", n_levels=8, base_resolution=16,
            per_level_scale=1.5, features_per_level=2, log2_hashmap_size=15,
            hidden_layers=4, hidden_width=64, activation="ReLU",
            input="(view_index/(V-1),0)", output="translation mm and rotation-vector radians",
            zero_initialized_output_head=True, tanh_bounds_mm_deg=[10.0, 10.0],
            optimizer="Adam", lr=self.lr0, persistent_optimizer_state=True,
            loss="L2SI", loss_norm_D0=self.loss_norm_D0,
            baseline_protocol="Initial-loop image before first prior update: cold FDK for CQ500, FDK plus three ADMM sweeps in clinical inference.",
            objective="(D + stopgrad(D) * (relative_l1*mean(abs(theta_mm_deg)) + relative_smooth*mean(second_difference(theta_mm_deg)^2)))/D0",
            relative_l1=self.relative_l1, relative_l2=0.0, relative_smooth=self.relative_smooth,
            views_per_iter=self.views_per_iter, baseline=self.baseline_details,
            refine_calls=self.refine_calls, optimizer_steps=self.optimizer_steps)
