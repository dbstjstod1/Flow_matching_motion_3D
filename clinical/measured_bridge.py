"""Measured-projection bridge (user plan 2026-10-24): Thies' "static data + perturbed matrices" regime on the clinical operator.

x_t = FDK(y; P((1-t) theta)) with y the case's RAW measured projections (no simulation); endpoint x_1 = FDK(y; P_nom) = the
FDK seed; velocity dx_t/dt = -dFDK/ds (EXACT VD tangent, no finite differences). This module is NOT in the gate's operator hash
list; it is in the online-bridge implementation hash.

source_native_fdk_tangent(op, y, theta, s): (x, dx/ds) of FDK(y; P(s*theta)) through the vendor-native filter chain.
The filter / per-view weights do not depend on P (they are detector-side), so the exact s-derivative is the VD
backprojection tangent (`leap_fdk_backproject_tangent`, the same kernel the CQ500 bridge uses) applied to the filtered,
rectified, weighted projections with dP/ds from `bridge_P_and_dP` (closed form on the axis-angle geodesic)."""
import torch, torch.nn.functional as F
from fm3d.rigid_motion import bridge_P_and_dP
from fm3d.leap_projector import leap_fdk_backproject_tangent


@torch.no_grad()
def source_native_fdk_tangent(op, y, theta, s: float):
    if op.fdk_mode != "source_native":
        raise ValueError("exact tangent is implemented for the source-native FDK chain")
    P, Pdot = bridge_P_and_dP(theta, op.P_nom, float(s))
    r = op.native_fdk_rectification; d, h, w = op.volume_shape_zyx; dx, dy, dz = op.spacing_xyz_mm
    du, dv = r.pitch_uv_mm; u0, v0 = r.offset_uv_mm
    x = torch.zeros((d, h, w), dtype=torch.float32, device=op.device); dxds = torch.zeros_like(x)
    for start, stop, filtered in op._native_filter.iter_chunks(y):
        grid, _ = op._grid(start, stop, to_native=False, rectification=r)
        rectified = F.grid_sample(filtered[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
        g = (rectified * op._native_bp_weight[start:stop, None, None])[None]
        n = stop - start; wgt = torch.ones(1, n, device=op.device); dwgt = torch.zeros(1, n, device=op.device)
        xv, tv = leap_fdk_backproject_tangent(g, P[None, start:stop], Pdot[None, start:stop], wgt, dwgt, D=d, H=h, W=w, dx=dx, dy=dy, dz=dz, du=du, dv=dv, u0=u0, v_off=v0)
        x += xv[0]; dxds += tv[0]
    return x, dxds                               # same convention as fm3d.projector_3d.fdk_conebeam_3d_tangent: kernel output used as is


@torch.no_grad()
def measured_bridge_pair(op, y, theta, t):
    """(x_t, dx_t/dt) of the measured-projection bridge. The VALUE is the deployed `op.fdk` (bit-consistent with the FDK seed
    endpoint); only the derivative comes from the tangent kernel (same convention as the CQ500 trainer)."""
    if not 0 <= float(t) <= 1:
        raise ValueError("Bridge time must be in [0,1]")
    from fm3d.rigid_motion import params_to_Pmot
    s = 1.0 - float(t)
    _, dxds = source_native_fdk_tangent(op, y, theta, s)
    x_t = op.fdk(y, params_to_Pmot(s * theta, op.P_nom))
    velocity = -dxds
    if not torch.isfinite(x_t).all() or not torch.isfinite(velocity).all():
        raise FloatingPointError("Non-finite measured clinical bridge")
    return x_t, velocity
