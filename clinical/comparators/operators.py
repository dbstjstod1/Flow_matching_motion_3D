"""Source-native measured FDK with a geometry VJP for rigid motion estimation.

Forward values are the existing clinical source-native filter/rectification and
LEAP VD backprojection. The backward differentiates that VD kernel's continuous
bilinear model, including its detector-distance weight. LEAP's texture hardware
quantizes interpolation fractions; the continuous derivative follows the same
convention as the repository's independently implemented VD tangent.

The modular coordinate decomposition and its arithmetic match the existing
tangent. A mathematically equivalent direct-camera expression is insufficient
at clinical panel offsets: fp32 rounding can switch bilinear cells. The VJP is
valid along rigid SE(3) camera updates, which preserve calibrated
intrinsics. Raw unrestricted projection-matrix calibration is not supported.
Measured projections are constant and their gradient is deliberately unavailable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _modular_vd_vjp(g2, src, mod, row, col, gout, partial,
                    N: tl.constexpr, W: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                    NU: tl.constexpr, NV: tl.constexpr, NB: tl.constexpr,
                    DX: tl.constexpr, DY: tl.constexpr, DZ: tl.constexpr,
                    DU: tl.constexpr, DV: tl.constexpr, BLOCK: tl.constexpr):
    """Reverse of the existing modular VD tangent's exact coordinate arithmetic."""
    b, v = tl.program_id(0), tl.program_id(1)
    i = b * BLOCK + tl.arange(0, BLOCK)
    keep = i < N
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
    upstream = tl.load(gout + i, mask=keep, other=0.0)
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
    out = partial + (v.to(tl.int64) * NB + b) * 12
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


def modular_vd_vjp(g2, P, gout, *, dx, dy, dz, du, dv, u0, v0, block=1024):
    """VJP matching modular_arrays_jvp + the deployed VD tangent kernel."""
    from fm3d.triton_leap_grad import modular_arrays_torch
    d, h, w = gout.shape
    views, nv, nu = g2.shape
    nb = triton.cdiv(d * h * w, block)
    with torch.enable_grad():
        p64 = P.detach().double().requires_grad_(True)
        arrays = modular_arrays_torch(p64, u0, v0)
    arrays32 = tuple(a.detach().float().contiguous() for a in arrays)
    partial = torch.empty((views, nb, 12), device=P.device, dtype=torch.float32)
    _modular_vd_vjp[(nb, views)](
        g2.contiguous(), *arrays32, gout.contiguous(), partial,
        d * h * w, w, h, d, nu, nv, nb, dx, dy, dz, du, dv,
        BLOCK=block, num_warps=8,
    )
    grad_arrays = partial.sum(dim=1).double().reshape(views, 4, 3)
    with torch.enable_grad():
        result, = torch.autograd.grad(arrays, p64, tuple(grad_arrays[:, k] for k in range(4)))
    return result.float()


def rigid_vd_reference(g2, P, *, shape, spacing, pitch, offset):
    """Small-grid torch diagnostic of the same camera model, including borders.

    This is used only for independent CPU derivative checks, not reconstruction.
    """
    d, h, w = shape
    dx, dy, dz = spacing
    du, dv = pitch
    u0, v0 = offset
    z, y, x = torch.meshgrid(
        (torch.arange(d, device=P.device, dtype=P.dtype) - (d - 1) / 2) * dz,
        (torch.arange(h, device=P.device, dtype=P.dtype) - (h - 1) / 2) * dy,
        (torch.arange(w, device=P.device, dtype=P.dtype) - (w - 1) / 2) * dx,
        indexing="ij")
    xyz = torch.stack((x, y, z, torch.ones_like(x)), -1).reshape(-1, 4)
    q = torch.einsum("vrc,nc->vnr", P, xyz)
    depth = q[..., 2]
    u, v = q[..., 0] / depth, q[..., 1] / depth
    nv, nu = g2.shape[-2:]
    ju, jv = (u - u0) / du + (nu - 1) / 2, (v - v0) / dv + (nv - 1) / 2
    grid = torch.stack((2 * (ju + .5) / nu - 1, 2 * (jv + .5) / nv - 1), -1)[:, None]
    sample = F.grid_sample(g2[:, None], grid, align_corners=False, padding_mode="zeros")[:, 0, 0]
    sdd = P[:, 0, :3].detach().norm(dim=-1)[:, None]
    weight = sdd * torch.sqrt(sdd.square() + u.square() + v.square()) / depth.square()
    return (sample * weight).sum(0).reshape(shape)


class _NativeFDKFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, P):
        ctx.owner = owner
        ctx.save_for_backward(P)
        return owner._forward(P)

    @staticmethod
    def backward(ctx, grad_output):
        (P,) = ctx.saved_tensors
        return None, ctx.owner._backward(P, grad_output)


class NativeFDK:
    """Cache the fixed measured-data filter once, then reconstruct at rigid P.

    Optional grid arguments are exclusively for a small-grid numerical gate.
    Production callers use the operator's full calibrated physical grid.
    """
    @torch.no_grad()
    def __init__(self, op, y, *, grid_shape_zyx=None, spacing_xyz_mm=None):
        if op.backend != "leap" or op.fdk_mode != "source_native":
            raise ValueError("NativeFDK requires the source-native clinical LEAP operator")
        if y.requires_grad:
            raise ValueError("NativeFDK treats measured projections as constant")
        self.device = op.device
        self.shape = tuple(grid_shape_zyx or op.volume_shape_zyx)
        self.spacing = tuple(spacing_xyz_mm or op.spacing_xyz_mm)
        r = op.native_fdk_rectification
        self.pitch, self.offset = tuple(r.pitch_uv_mm), tuple(r.offset_uv_mm)
        self.n_views = op.n_views
        self._nominal_sdd = op.P_nom[:, 0, :3].double().norm(dim=-1)
        self._check_rigid_intrinsics(op.P_nom)
        self.chunks = []
        du, dv = self.pitch
        u0, v0 = self.offset
        nv, nu = r.shape_vu
        u = (torch.arange(nu, device=self.device) - (nu - 1) * .5) * du + u0
        v = (torch.arange(nv, device=self.device) - (nv - 1) * .5) * dv + v0
        for start, stop, filtered in op._native_filter.iter_chunks(y):
            grid, _ = op._grid(start, stop, to_native=False, rectification=r)
            rectified = F.grid_sample(filtered[:, None], grid, mode="bilinear",
                                       padding_mode="zeros", align_corners=False)[:, 0]
            g = (rectified * op._native_bp_weight[start:stop, None, None]).contiguous()
            sdd = float(self._nominal_sdd[start:stop].mean())
            fold = sdd * torch.sqrt(sdd * sdd + u[None].square() + v[:, None].square())
            g2 = (g / fold).contiguous()
            self.chunks.append((start, stop, g, g2))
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
            raise ValueError("NativeFDK VJP only supports rigid updates preserving calibrated intrinsics")

    def __call__(self, P):
        if self.closed:
            raise RuntimeError("NativeFDK has been closed")
        self._check_rigid_intrinsics(P)
        return _NativeFDKFunction.apply(self, P)

    def metadata(self):
        d, h, w = self.shape
        dx, dy, dz = self.spacing
        du, dv = self.pitch
        u0, v0 = self.offset
        return dict(D=d, H=h, W=w, dx=dx, dy=dy, dz=dz, du=du, dv=dv, u0=u0, v_off=v0)

    @torch.no_grad()
    def _forward(self, P):
        from fm3d.leap_projector import leap_fdk_backproject
        result = torch.zeros(self.shape, device=self.device, dtype=torch.float32)
        for start, stop, g, _ in self.chunks:
            result.add_(leap_fdk_backproject(g[None], P[None, start:stop], **self.metadata())[0])
        return result

    @torch.no_grad()
    def _backward(self, P, gradient):
        if self.closed:
            raise RuntimeError("NativeFDK closed before its geometry backward")
        result = torch.zeros_like(P)
        dx, dy, dz = self.spacing
        du, dv = self.pitch
        u0, v0 = self.offset
        for start, stop, _, g2 in self.chunks:
            result[start:stop] = modular_vd_vjp(g2, P[start:stop], gradient,
                                              dx=dx, dy=dy, dz=dz, du=du, dv=dv,
                                              u0=u0, v0=v0)
        return result

    @torch.no_grad()
    def tangent(self, P, Pdot):
        """Existing independent modular-geometry JVP, used by the numerical gate."""
        from fm3d.leap_projector import leap_fdk_backproject_tangent
        result = torch.zeros(self.shape, device=self.device, dtype=torch.float32)
        for start, stop, g, _ in self.chunks:
            ones = torch.ones((1, stop - start), device=self.device)
            _, derivative = leap_fdk_backproject_tangent(
                g[None], P[None, start:stop], Pdot[None, start:stop],
                ones, torch.zeros_like(ones), **self.metadata())
            result.add_(derivative[0])
        return result

    def close(self):
        self.chunks.clear()
        self.closed = True


def numerical_gate(args):
    """Native forward parity and VJP/JVP agreement on a real measured normal scan."""
    from clinical.comparators.autofocus import check_device, load_manifest, write_json
    from clinical.comparators.common import load_case_context
    from fm3d.rigid_motion import params_to_Pmot
    manifest = load_manifest(args.manifest)
    if args.case_id not in manifest["normal_ids"]:
        raise ValueError("Numerical operator gate must use a normal training case")
    device = check_device(args.device)
    ctx = load_case_context(args.case_id, manifest, str(device))
    fdk = NativeFDK(ctx.op, ctx.y)
    try:
        torch.manual_seed(19031)
        with torch.no_grad():
            value = fdk(ctx.P_nom)
            relative = float((value - ctx.initial_mu).norm() / ctx.initial_mu.norm())
        if relative > 1e-6:
            raise RuntimeError(f"Cached native FDK forward parity failed: {relative}")
        # Only the diagnostic volume grid shrinks; all measured views/pixels remain.
        fdk.shape = (17, 24, 24)
        theta = torch.randn((ctx.op.n_views, 6), device=device) * .02
        theta[:, 3:] *= .1
        P = params_to_Pmot(theta, ctx.P_nom).detach().requires_grad_(True)
        upstream = torch.randn(fdk.shape, device=device)
        (fdk(P) * upstream).sum().backward()
        rows = []
        for index in range(3):
            direction = torch.randn_like(theta)
            direction[:, 3:] *= .01
            _, Pdot = torch.autograd.functional.jvp(
                lambda th: params_to_Pmot(th, ctx.P_nom), theta, direction)
            analytic = float((P.grad * Pdot).sum())
            independent = float((fdk.tangent(P.detach(), Pdot) * upstream).sum())
            error = abs(analytic - independent) / max(abs(independent), abs(analytic), 1e-8)
            rows.append({"direction": index, "vjp": analytic, "jvp": independent, "relative_error": error})
            if error > .005:
                raise RuntimeError(f"Native geometry VJP/JVP failed: {rows[-1]}")
        write_json(Path(args.output), {"status": "passed", "case_id": args.case_id,
                                       "forward_relative_l2": relative, "directional_checks": rows,
                                       "gradient_model": "continuous bilinear native VD along rigid cameras",
                                       "physical_gpu": 1})
        print(json.dumps({"status": "passed", "forward_relative_l2": relative, "checks": rows}), flush=True)
    finally:
        fdk.close()
        ctx.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    numerical_gate(parser.parse_args())
