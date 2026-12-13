"""Accelerated drop-in for `operators.NativeFDK` (2026-12-01). Same model, same arithmetic.

Three changes, none of which alters the per-voxel/per-view mathematics:

1. FORWARD: the cached filtered views are held as one tensor and handed to LEAP's VD
   backprojector in large view groups (default 100) instead of 200 calls of 4 views. Each LEAP
   call re-sets the geometry and re-uploads a texture, so the 4-view chunking spent ~2/3 of
   the forward on call overhead. The folded 1/(sdd*dist) weight is the precomputed nominal one
   (rigid updates preserve sdd; `_check_rigid_intrinsics` enforces it).
2. BACKWARD: one launch for all views, and ONLY over voxels whose upstream gradient is nonzero.
   The loss sees the reconstruction through the ROI mask, so about half of the operator grid
   has an exactly zero upstream gradient and contributes exactly zero to every partial sum.
   Those voxels are compacted away (index list + compacted upstream) before the kernel runs.
3. The per-voxel kernel body is `operators._modular_vd_vjp` verbatim, except that the voxel
   index comes from the index list. Launch shape BLOCK=2048 / 4 warps (16 voxels per thread)
   is the measured optimum on an RTX A6000; 32 or more per thread is 10x slower.

Measured against the reference: the volume agrees to ~1e-6 relative (summation order). dL/dP
agrees to ~4e-4 relative; that residual is not summation order but the one-sided derivative of
the bilinear detector interpolation: a 1-ulp difference in a detector coordinate that sits on
a texel boundary selects the neighbouring cell's slope. With those derivative terms disabled
every launch shape agrees to 4e-7. The reference kernel carries the same ambiguity (it differs
from an fp64 evaluation of the model by 1.8e-3), and the original loop is itself not
bit-repeatable from run to run, so the end-to-end comparison is made against its rerun spread.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _modular_vd_vjp_compact(g2, src, mod, row, col, index, upstream_c, partial,
                            NA, NBA,
                            W: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                            NU: tl.constexpr, NV: tl.constexpr,
                            DX: tl.constexpr, DY: tl.constexpr, DZ: tl.constexpr,
                            DU: tl.constexpr, DV: tl.constexpr, BLOCK: tl.constexpr):
    """`operators._modular_vd_vjp` over a compacted list of active voxels."""
    b, v = tl.program_id(0), tl.program_id(1)
    k = b * BLOCK + tl.arange(0, BLOCK)
    keep = k < NA
    i = tl.load(index + k, mask=keep, other=0)
    x = ((i % W).to(tl.float32) - (W - 1) * .5) * DX
    y = (((i // W) % H).to(tl.float32) - (H - 1) * .5) * DY
    z = ((i // (H * W)).to(tl.float32) - (D - 1) * .5) * DZ
    px, py, pz = tl.load(src + v * 3), tl.load(src + v * 3 + 1), tl.load(src + v * 3 + 2)
    cx, cy, cz = tl.load(mod + v * 3), tl.load(mod + v * 3 + 1), tl.load(mod + v * 3 + 2)
    vx, vy, vz = tl.load(row + v * 3), tl.load(row + v * 3 + 1), tl.load(row + v * 3 + 2)
    ux, uy, uz = tl.load(col + v * 3), tl.load(col + v * 3 + 1), tl.load(col + v * 3 + 2)
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    pcx, pcy, pcz = px - cx, py - cy, pz - cz
    a = pcx * nx + pcy * ny + pcz * nz
    au, av = pcx * ux + pcy * uy + pcz * uz, pcx * vx + pcy * vy + pcz * vz
    rx, ry, rz = x - px, y - py, z - pz
    depth = rx * nx + ry * ny + rz * nz
    keep = keep & (tl.abs(depth) > 1.0e-8)
    iw = 1.0 / tl.where(tl.abs(depth) > 1.0e-8, depth, 1.0)
    length = -a * iw
    ru, rv = rx * ux + ry * uy + rz * uz, rx * vx + ry * vy + rz * vz
    ju, jv = (au + length * ru) / DU + (NU - 1) * .5, (av + length * rv) / DV + (NV - 1) * .5
    iu, iv = tl.floor(ju).to(tl.int32), tl.floor(jv).to(tl.int32)
    fu, fv = ju - iu, jv - iv
    base = v.to(tl.int64) * NV * NU + iv.to(tl.int64) * NU + iu
    uok0, uok1 = (iu >= 0) & (iu < NU), (iu + 1 >= 0) & (iu + 1 < NU)
    vok0, vok1 = (iv >= 0) & (iv < NV), (iv + 1 >= 0) & (iv + 1 < NV)
    t00 = tl.load(g2 + base, mask=keep & uok0 & vok0, other=0.0)
    t10 = tl.load(g2 + base + 1, mask=keep & uok1 & vok0, other=0.0)
    t01 = tl.load(g2 + base + NU, mask=keep & uok0 & vok1, other=0.0)
    t11 = tl.load(g2 + base + NU + 1, mask=keep & uok1 & vok1, other=0.0)
    val = (1 - fu) * (1 - fv) * t00 + fu * (1 - fv) * t10 + (1 - fu) * fv * t01 + fu * fv * t11
    gu, gv = (1 - fv) * (t10 - t00) + fv * (t11 - t01), (1 - fu) * (t01 - t00) + fu * (t11 - t10)
    rho2 = ru * ru + rv * rv
    distance = tl.sqrt(tl.maximum(length * length * rho2 + a * a, 1.0e-30))
    weight = a * distance * iw * iw
    upstream = tl.load(upstream_c + k, mask=keep, other=0.0)
    # Reverse the weight and detector interpolation before the geometry dot products.
    hju, hjv = upstream * weight * gu, upstream * weight * gv
    hw = upstream * val
    ha = hw * distance * iw * iw
    hd = hw * a * iw * iw
    hb = -2 * hw * weight * iw
    ht = hju * ru / DU + hjv * rv / DV + hd * length * rho2 / distance
    hru = hju * length / DU + hd * length * length * ru / distance
    hrv = hjv * length / DV + hd * length * length * rv / distance
    ha = ha + hd * a / distance - ht * iw
    hb = hb - ht * length * iw
    hau, hav = hju / DU, hjv / DV
    hpcx, hpcy, hpcz = ha * nx + hau * ux + hav * vx, ha * ny + hau * uy + hav * vy, ha * nz + hau * uz + hav * vz
    hrx, hry, hrz = hb * nx + hru * ux + hrv * vx, hb * ny + hru * uy + hrv * vy, hb * nz + hru * uz + hrv * vz
    hnx, hny, hnz = ha * pcx + hb * rx, ha * pcy + hb * ry, ha * pcz + hb * rz
    hux = hau * pcx + hru * rx + vy * hnz - vz * hny
    huy = hau * pcy + hru * ry + vz * hnx - vx * hnz
    huz = hau * pcz + hru * rz + vx * hny - vy * hnx
    hvx = hav * pcx + hrv * rx + hny * uz - hnz * uy
    hvy = hav * pcy + hrv * ry + hnz * ux - hnx * uz
    hvz = hav * pcz + hrv * rz + hnx * uy - hny * ux
    out = partial + (v.to(tl.int64) * NBA + b) * 12
    tl.store(out + 0, tl.sum(tl.where(keep, hpcx - hrx, 0.0), 0))
    tl.store(out + 1, tl.sum(tl.where(keep, hpcy - hry, 0.0), 0))
    tl.store(out + 2, tl.sum(tl.where(keep, hpcz - hrz, 0.0), 0))
    tl.store(out + 3, tl.sum(tl.where(keep, -hpcx, 0.0), 0))
    tl.store(out + 4, tl.sum(tl.where(keep, -hpcy, 0.0), 0))
    tl.store(out + 5, tl.sum(tl.where(keep, -hpcz, 0.0), 0))
    tl.store(out + 6, tl.sum(tl.where(keep, hvx, 0.0), 0))
    tl.store(out + 7, tl.sum(tl.where(keep, hvy, 0.0), 0))
    tl.store(out + 8, tl.sum(tl.where(keep, hvz, 0.0), 0))
    tl.store(out + 9, tl.sum(tl.where(keep, hux, 0.0), 0))
    tl.store(out + 10, tl.sum(tl.where(keep, huy, 0.0), 0))
    tl.store(out + 11, tl.sum(tl.where(keep, huz, 0.0), 0))


def modular_vd_vjp_compact(g2, P, gout, *, dx, dy, dz, du, dv, u0, v0, block=2048, num_warps=4):
    """dL/dP for all views in one launch, skipping voxels with zero upstream gradient."""
    from fm3d.triton_leap_grad import modular_arrays_torch
    d, h, w = gout.shape
    views, nv, nu = g2.shape
    flat = gout.reshape(-1)
    index = torch.nonzero(flat, as_tuple=False).reshape(-1).to(torch.int32)
    active = int(index.numel())
    if active == 0:
        return torch.zeros_like(P)
    upstream = flat[index.long()].contiguous()
    nba = triton.cdiv(active, block)
    with torch.enable_grad():
        p64 = P.detach().double().requires_grad_(True)
        arrays = modular_arrays_torch(p64, u0, v0)
    arrays32 = tuple(a.detach().float().contiguous() for a in arrays)
    partial = torch.empty((views, nba, 12), device=P.device, dtype=torch.float32)
    _modular_vd_vjp_compact[(nba, views)](
        g2, *arrays32, index, upstream, partial, active, nba,
        w, h, d, nu, nv, dx, dy, dz, du, dv, BLOCK=block, num_warps=num_warps)
    grad_arrays = partial.sum(dim=1).double().reshape(views, 4, 3)
    with torch.enable_grad():
        result, = torch.autograd.grad(arrays, p64, tuple(grad_arrays[:, k] for k in range(4)))
    return result.float()


class _FastNativeFDKFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, P):
        ctx.owner = owner
        ctx.save_for_backward(P)
        return owner._forward(P)

    @staticmethod
    def backward(ctx, grad_output):
        (P,) = ctx.saved_tensors
        return None, ctx.owner._backward(P, grad_output)


class FastNativeFDK:
    """`operators.NativeFDK` with grouped LEAP calls and a compacted geometry VJP."""

    @torch.no_grad()
    def __init__(self, op, y, *, view_group=100, block=2048, num_warps=4):
        if op.backend != "leap" or op.fdk_mode != "source_native":
            raise ValueError("FastNativeFDK requires the source-native clinical LEAP operator")
        if y.requires_grad:
            raise ValueError("FastNativeFDK treats measured projections as constant")
        self.device = op.device
        self.shape = tuple(op.volume_shape_zyx)
        self.spacing = tuple(op.spacing_xyz_mm)
        r = op.native_fdk_rectification
        self.pitch, self.offset = tuple(r.pitch_uv_mm), tuple(r.offset_uv_mm)
        self.n_views = op.n_views
        self.view_group, self.block, self.num_warps = int(view_group), int(block), int(num_warps)
        self._nominal_sdd = op.P_nom[:, 0, :3].double().norm(dim=-1)
        self._check_rigid_intrinsics(op.P_nom)
        du, dv = self.pitch
        u0, v0 = self.offset
        nv, nu = r.shape_vu
        u = (torch.arange(nu, device=self.device) - (nu - 1) * .5) * du + u0
        v = (torch.arange(nv, device=self.device) - (nv - 1) * .5) * dv + v0
        # Only the weight-folded filtered views are kept (one tensor, ~1.4 GB for 800 views).
        self.g2 = torch.empty((self.n_views, nv, nu), device=self.device, dtype=torch.float32)
        for start, stop, filtered in op._native_filter.iter_chunks(y):
            grid, _ = op._grid(start, stop, to_native=False, rectification=r)
            rectified = F.grid_sample(filtered[:, None], grid, mode="bilinear",
                                       padding_mode="zeros", align_corners=False)[:, 0]
            g = rectified * op._native_bp_weight[start:stop, None, None]
            sdd = float(self._nominal_sdd[start:stop].mean())
            fold = sdd * torch.sqrt(sdd * sdd + u[None].square() + v[:, None].square())
            self.g2[start:stop] = g / fold
        self.closed = False

    @torch.no_grad()
    def _check_rigid_intrinsics(self, P):
        if P.shape != (self.n_views, 3, 4) or P.device != self.device or P.dtype != torch.float32:
            raise ValueError("Expected float32 calibrated (views,3,4) matrices on the operator device")
        sdd = P[:, 0, :3].double().norm(dim=-1)
        axes = P[:, :, :3].double() / torch.stack((sdd, sdd, torch.ones_like(sdd)), -1)[:, :, None]
        gram = axes @ axes.transpose(-1, -2)
        handedness = torch.linalg.det(axes)
        error = (gram - torch.eye(3, device=P.device, dtype=torch.float64)).abs().amax()
        if (not torch.isfinite(P).all() or float(error) > 1e-4 or
                not torch.allclose(handedness, -torch.ones_like(handedness), atol=1e-4, rtol=0) or
                not torch.allclose(sdd, self._nominal_sdd, atol=1e-3, rtol=1e-6)):
            raise ValueError("FastNativeFDK VJP only supports rigid updates preserving calibrated intrinsics")

    def __call__(self, P):
        if self.closed:
            raise RuntimeError("FastNativeFDK has been closed")
        self._check_rigid_intrinsics(P)
        return _FastNativeFDKFunction.apply(self, P)

    @torch.no_grad()
    def _forward(self, P):
        from fm3d.leap_projector import leap_backproject
        d, h, w = self.shape
        dx, dy, dz = self.spacing
        du, dv = self.pitch
        u0, v0 = self.offset
        result = torch.zeros(self.shape, device=self.device, dtype=torch.float32)
        for start in range(0, self.n_views, self.view_group):
            stop = min(start + self.view_group, self.n_views)
            result.add_(leap_backproject(self.g2[None, start:stop], P[None, start:stop],
                                         D=d, H=h, W=w, dx=dx, dy=dy, dz=dz, du=du, dv=dv,
                                         u0=u0, v_off=v0, mode="VD")[0])
        return result.mul_(du * dv / (dx * dy * dz))

    @torch.no_grad()
    def _backward(self, P, gradient):
        if self.closed:
            raise RuntimeError("FastNativeFDK closed before its geometry backward")
        dx, dy, dz = self.spacing
        du, dv = self.pitch
        u0, v0 = self.offset
        return modular_vd_vjp_compact(self.g2, P, gradient, dx=dx, dy=dy, dz=dz, du=du, dv=dv,
                                      u0=u0, v0=v0, block=self.block, num_warps=self.num_warps)

    def close(self):
        self.g2 = None
        self.closed = True
