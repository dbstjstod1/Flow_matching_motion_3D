"""Isolated calibration bridge to the existing FM3D Joseph/VD operators.

The input matrix maps *centred saved-volume xyz millimetres* to zero-based
detector pixel centres. Obtaining that matrix from the scanner export is the
geometry adapter's responsibility. This module does not infer scanner conventions.

An arbitrary full-rank camera is rectified to an orthogonal virtual detector.
The homography preserves rays exactly, including after a right-multiplied rigid
motion. Bilinear detector interpolation is an approximation and is NOT invertible.
The native scanner's filter/redundancy weights are not reproduced by this bridge.
Clinical acceptance therefore requires an independent measured reconstruction gate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Rectification:
    """CPU float64 camera geometry; matrices act on homogeneous column vectors."""

    canonical_pmat: np.ndarray
    native_from_canonical: np.ndarray
    canonical_from_native: np.ndarray
    source_xyz_mm: np.ndarray
    native_shape_vu: tuple[int, int]
    shape_vu: tuple[int, int]
    pitch_uv_mm: tuple[float, float]
    offset_uv_mm: tuple[float, float]
    native_corner_bounds_uv_mm: np.ndarray
    camera_factorization_relative_error: float


def rectify_camera(pixel_pmat, native_shape_vu, *, sdd_mm, pitch_uv_mm):
    """Factor P_native = H @ P_orthogonal without discarding skew/principal point.

    The source-to-virtual-plane distance is a selectable physical length: changing
    it changes sampling pitch/magnification but leaves the underlying rays intact.
    Canonical row 3 has unit norm and points toward the saved-volume origin.
    """
    p = np.asarray(pixel_pmat, dtype=np.float64).copy()
    if p.ndim != 3 or p.shape[1:] != (3, 4) or len(p) == 0:
        raise ValueError("pixel_pmat must have shape [views,3,4]")
    if not np.isfinite(p).all():
        raise ValueError("nonfinite projection matrix")
    nv, nu = map(int, native_shape_vu)
    du, dv = map(float, pitch_uv_mm)
    sdd = float(sdd_mm)
    if min(nv, nu) < 2 or min(du, dv, sdd) <= 0:
        raise ValueError("detector dimensions >=2 and positive pitch/SDD required")
    if not np.isfinite([du, dv, sdd]).all():
        raise ValueError("pitch and SDD must be finite")
    if np.any(np.abs(p[:, 2, 3]) < 1e-12):
        raise ValueError("saved-volume origin lies on a camera plane; explicit recentering required")
    # Homogeneous camera sign has no physical meaning. Fix it using a visible
    # reference point, rather than letting a negative P reverse all rays.
    p *= np.sign(p[:, 2, 3])[:, None, None]
    m = p[:, :, :3]
    if np.any(np.linalg.matrix_rank(m) < 3):
        raise ValueError("camera left 3x3 block is singular")
    inv_m = np.linalg.inv(m)
    source = -np.linalg.solve(m, p[:, :, 3:4])[..., 0]
    eu = inv_m[:, :, 0]
    eu = eu / np.linalg.norm(eu, axis=-1, keepdims=True)
    ev = inv_m[:, :, 1] - np.sum(inv_m[:, :, 1] * eu, axis=-1, keepdims=True) * eu
    ev = ev / np.linalg.norm(ev, axis=-1, keepdims=True)
    en = np.cross(eu, ev)
    en *= np.where(np.sum(en * -source, axis=-1) < 0, -1.0, 1.0)[:, None]
    cm = np.stack([sdd * eu, sdd * ev, en], axis=1)
    cp = np.concatenate([cm, (-cm @ source[..., None])], axis=-1)
    hom = m @ np.linalg.inv(cm)
    inv_hom = np.linalg.inv(hom)
    factor_error = float(np.linalg.norm(hom @ cp - p) / np.linalg.norm(p))
    corners = np.array([[-0.5, -0.5, 1], [nu - 0.5, -0.5, 1],
                        [-0.5, nv - 0.5, 1], [nu - 0.5, nv - 0.5, 1]])
    q = np.einsum("vij,kj->vki", inv_hom, corners)
    if np.any(q[..., 2] <= 0):
        raise ValueError("detector crosses or lies behind the virtual camera horizon")
    q = q[..., :2] / q[..., 2:3]
    bounds = np.stack([q.min(axis=1), q.max(axis=1)], axis=1)
    lo, hi = q.min(axis=(0, 1)), q.max(axis=(0, 1))
    pitch = np.array([du, dv])
    # FM3D's half-fan extension inserts whole zero columns into a symmetric
    # detector. Its index j0 must be integral: detector cell BOUNDARIES therefore
    # share the integer-pitch lattice, including when the array width is odd.
    # Merely centering a ceil-sized box at (lo+hi)/2 would leave a fractional
    # offset that legacy padding silently rounds, shifting FDK by up to .5 pixel.
    lower_cell = np.floor(lo / pitch + 1e-8)
    upper_cell = np.ceil(hi / pitch - 1e-8)
    size_uv = np.maximum(2, upper_cell - lower_cell).astype(int)
    upper_cell = lower_cell + size_uv
    offset = (lower_cell + upper_cell) * pitch / 2
    # Avoid numerical noise switching a truly centred full-fan camera to Wang.
    offset[np.abs(offset) < 1e-7 * pitch] = 0
    return Rectification(cp, hom, inv_hom, source, (nv, nu),
                         (int(size_uv[1]), int(size_uv[0])), (du, dv),
                         (float(offset[0]), float(offset[1])), bounds, factor_error)


@dataclass(frozen=True)
class _FDKConfig:
    SOD: float
    SDD: float
    nu: int
    nv: int
    du: float
    dv: float
    det_offset_u_mm: float
    det_offset_v_mm: float
    angular_range_deg: float

    @property
    def angle_span(self):
        return math.radians(self.angular_range_deg)

    @property
    def is_half_fan(self):
        return abs(self.det_offset_u_mm) > 1e-9

    def overlap_half_width_mm(self):
        return 0.5 * self.nu * self.du - abs(self.det_offset_u_mm)


class ClinicalOperator:
    """Clinical native-grid adapter, reusing FM3D kernels without modifying them.

    ``backend='leap'`` is the production operator and requires working CUDA plus
    the patched Joseph LEAP. ``torch_reference`` is explicitly diagnostic: its
    forward is the existing ray-march oracle and its FDK is the existing torch
    reference. It cannot establish production operator readiness.

    P arguments always use the orthogonal canonical representation, available as
    ``P_nom``. Native and canonical cameras share the SAME right-multiplied motion.
    Forward and adjoint resampling use a fixed nominal map; geometry derivatives
    therefore remain those of the existing LEAP Joseph kernel.
    """

    def __init__(self, pixel_pmat, projection_shape_vu, volume_shape_zyx,
                 spacing_xyz_mm, sod_mm, sdd_mm, angular_range_deg=360.0,
                 device="cuda", detector_pitch_uv_mm=(1.0, 1.0), backend="leap",
                 view_chunk=4, vox_chunk=262144, window="shepphann", cutoff=1.0,
                 trunc_pad=0, reference_samples=128, fdk_mode="legacy",
                 native_fdk_metadata=None, native_geometry_w=None,
                 native_geometry_adapter=None):
        if backend not in {"leap", "torch_reference"}:
            raise ValueError("backend must be leap or torch_reference")
        if abs(float(angular_range_deg) - 360.0) > 1e-4:
            raise NotImplementedError("clinical FDK currently requires a full 360 degree scan; Parker short-scan weighting is not implemented")
        self.backend = backend
        self.device = torch.device(device)
        if backend == "leap" and (self.device.type != "cuda" or not torch.cuda.is_available()):
            raise RuntimeError("clinical LEAP Joseph/VD requires a working CUDA device; torch_reference is diagnostic only")
        self.volume_shape_zyx = tuple(map(int, volume_shape_zyx))
        self.spacing_xyz_mm = tuple(map(float, spacing_xyz_mm))
        if len(self.volume_shape_zyx) != 3 or min(self.volume_shape_zyx) <= 0:
            raise ValueError("volume_shape_zyx must contain three positive dimensions")
        if len(self.spacing_xyz_mm) != 3 or not np.isfinite(self.spacing_xyz_mm).all() or min(self.spacing_xyz_mm) <= 0:
            raise ValueError("spacing_xyz_mm must contain three positive finite spacings")
        if abs(self.spacing_xyz_mm[0] - self.spacing_xyz_mm[1]) > 1e-8:
            raise ValueError("existing LEAP operator requires square in-plane voxels")
        if backend == "leap" and max(self.spacing_xyz_mm) - min(self.spacing_xyz_mm) > 1e-8:
            raise ValueError("LEAP Joseph/VD with calibrated tilted cameras requires isotropic voxels; "
                             "use the clinical isotropic grid to preserve physical support")
        if not np.isfinite(sod_mm) or float(sod_mm) <= 0:
            raise ValueError("sod_mm must be positive and finite")
        self.rectification = rectify_camera(pixel_pmat, projection_shape_vu,
                                           sdd_mm=sdd_mm, pitch_uv_mm=detector_pitch_uv_mm)
        r = self.rectification
        self.P_nom = torch.tensor(r.canonical_pmat, device=self.device, dtype=torch.float32)
        self.n_views = len(self.P_nom)
        self.projection_shape_vu = r.native_shape_vu
        self.projection_shape = (self.n_views, *r.native_shape_vu)
        self.view_chunk = max(1, int(view_chunk))
        self.vox_chunk = max(1, int(vox_chunk))
        self.reference_samples = int(reference_samples)
        if self.reference_samples < 2:
            raise ValueError("reference_samples must be >=2")
        self.window, self.cutoff, self.trunc_pad = window, float(cutoff), int(trunc_pad)
        if not 0 < self.cutoff <= 1 or self.trunc_pad < 0:
            raise ValueError("cutoff must lie in (0,1] and trunc_pad must be nonnegative")
        nv, nu = r.shape_vu
        du, dv = r.pitch_uv_mm
        u0, v0 = r.offset_uv_mm
        self.cfg = _FDKConfig(float(sod_mm), float(sdd_mm), nu, nv, du, dv, u0, v0,
                              float(angular_range_deg))
        if self.cfg.is_half_fan and self.cfg.overlap_half_width_mm() <= 0:
            raise ValueError("virtual detector does not cross the central ray; existing Wang FDK is inapplicable")
        self.u_coords = (torch.arange(nu, device=self.device) - (nu - 1) / 2) * du + u0
        self.v_coords = (torch.arange(nv, device=self.device) - (nv - 1) / 2) * dv + v0
        self.supports_geometry_grad = backend == "leap"
        self.production_backend = backend == "leap"
        if fdk_mode not in {"legacy", "source_native"}:
            raise ValueError("fdk_mode must be legacy or source_native")
        self.fdk_mode = fdk_mode
        if fdk_mode == "source_native":
            from .native_reference import native_filter_config
            from .native_filter import NativeFilterEngine
            if native_geometry_adapter is None or native_geometry_adapter.verified is not True:
                raise ValueError("source-native FDK requires the verified source geometry adapter")
            if native_fdk_metadata is None or native_geometry_w is None:
                raise ValueError("source-native FDK requires metadata and native per-view W references")
            original_p = np.asarray(native_geometry_adapter.pixel_pmat)
            if original_p.shape != np.asarray(pixel_pmat).shape or not np.allclose(original_p, pixel_pmat, rtol=1e-12, atol=1e-12):
                raise ValueError("source-native FDK requires the full source-verified projection matrices without detector/view resampling")
            native_cfg = native_filter_config(native_fdk_metadata)
            if (native_cfg.views, native_cfg.nv, native_cfg.nu) != self.projection_shape:
                raise ValueError("source-native FDK requires every acquired view and original detector sample")
            self.native_fdk_config = native_cfg
            self._native_filter = NativeFilterEngine(native_cfg, self.device, self.view_chunk)
            self.native_fdk_rectification = rectify_camera(pixel_pmat, (native_cfg.nv, native_cfg.nu_ext),
                                                          sdd_mm=sdd_mm, pitch_uv_mm=detector_pitch_uv_mm)
            nr = self.native_fdk_rectification
            if not np.allclose(nr.canonical_pmat, r.canonical_pmat, rtol=1e-12, atol=1e-10):
                raise ValueError("native extended panel changed the canonical camera")
            h3 = nr.native_from_canonical[:, 2]
            if np.max(np.abs(h3[:, :2])) > 1e-9 or np.any(h3[:, 2] <= 0):
                raise ValueError("source-native projective denominator is not a positive per-view multiple of canonical depth")
            wref = np.asarray(native_geometry_w, dtype=np.float64)
            if wref.shape != (self.n_views,) or not np.isfinite(wref).all() or np.any(wref == 0):
                raise ValueError("native W references must be finite nonzero values, one per acquired view")
            self._native_bp_weight = torch.tensor((wref / h3[:, 2])**2 * math.pi / self.n_views,
                                                  dtype=torch.float32, device=self.device)

    def describe(self):
        r = self.rectification
        result = {"backend": self.backend, "production_backend": self.production_backend,
                "volume_shape_zyx": list(self.volume_shape_zyx),
                "spacing_xyz_mm": list(self.spacing_xyz_mm),
                "forward": "LEAP pinned Joseph" if self.production_backend else "FM3D torch ray-march reference",
                "backprojection": "LEAP VD (approximate adjoint)" if self.production_backend else "FM3D torch FDK reference",
                "native_shape_vu": list(r.native_shape_vu), "virtual_shape_vu": list(r.shape_vu),
                "virtual_pitch_uv_mm": list(r.pitch_uv_mm), "virtual_offset_uv_mm": list(r.offset_uv_mm),
                "camera_factorization_relative_error": r.camera_factorization_relative_error,
                "detector_interpolation": "bilinear; ray correspondence exact; samples approximate",
                "fdk_mode": self.fdk_mode,
                "native_fdk_weights_reproduced": self.fdk_mode == "source_native",
                "clinical_integrity_requires_independent_gate": True}
        if self.fdk_mode == "source_native":
            from dataclasses import asdict
            result["native_filter"] = asdict(self.native_fdk_config)
            result["native_extended_virtual_shape_vu"] = list(self.native_fdk_rectification.shape_vu)
            result["native_filter_and_backprojection_streamed_by_view"] = True
            result["native_filter_view_chunk"] = self.view_chunk
            result["native_reference_equivalence"] = "same source filter/weights; detector interpolation and LEAP sampling still require numerical validation"
        return result

    def _P(self, p):
        p = self.P_nom if p is None else p.to(device=self.device, dtype=torch.float32)
        if tuple(p.shape) != (self.n_views, 3, 4):
            raise ValueError("P must have canonical shape [views,3,4]")
        return p

    def _tensor(self, x, shape):
        if isinstance(x, torch.Tensor):
            t = x.to(device=self.device, dtype=torch.float32)
        else:
            t = torch.tensor(np.asarray(x), device=self.device, dtype=torch.float32)
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"expected shape {tuple(shape)}, got {tuple(t.shape)}")
        if not torch.isfinite(t).all():
            raise ValueError("nonfinite operator input")
        return t

    def _grid(self, start, stop, *, to_native, rectification=None):
        r = self.rectification if rectification is None else rectification
        nv, nu = r.native_shape_vu
        cv, cu = r.shape_vu
        du, dv = r.pitch_uv_mm
        u0, v0 = r.offset_uv_mm
        if to_native:
            yy, xx = torch.meshgrid(torch.arange(nv, device=self.device, dtype=torch.float64),
                                    torch.arange(nu, device=self.device, dtype=torch.float64), indexing="ij")
            h = r.canonical_from_native[start:stop]
        else:
            uu = (torch.arange(cu, device=self.device, dtype=torch.float64) - (cu-1)/2)*du + u0
            vv = (torch.arange(cv, device=self.device, dtype=torch.float64) - (cv-1)/2)*dv + v0
            yy, xx = torch.meshgrid(vv, uu, indexing="ij")
            h = r.native_from_canonical[start:stop]
        points = torch.stack([xx, yy, torch.ones_like(xx)], dim=0).reshape(3, -1)
        q = torch.tensor(h, device=self.device, dtype=torch.float64) @ points
        depth = q[:, 2]
        good_depth = torch.isfinite(depth) & (depth.abs() > 1e-12)
        den = torch.where(good_depth, depth, torch.ones_like(depth))
        u, v = q[:, 0] / den, q[:, 1] / den
        if to_native:
            u, v = (u - u0) / du + (cu - 1) / 2, (v - v0) / dv + (cv - 1) / 2
            height, width = cv, cu
        else:
            height, width = nv, nu
        valid = good_depth & (u >= -1e-6) & (u <= width - 1 + 1e-6) & (v >= -1e-6) & (v <= height - 1 + 1e-6)
        grid = torch.stack([(2 * u + 1) / width - 1, (2 * v + 1) / height - 1], dim=-1)
        grid = torch.where(good_depth[..., None], grid, torch.full_like(grid, 2))
        target_shape = (nv, nu) if to_native else (cv, cu)
        return grid.reshape(stop - start, *target_shape, 2).float(), valid.reshape(stop - start, *target_shape)

    def _resample(self, y, *, to_native, rectification=None):
        outputs = []
        for start in range(0, self.n_views, self.view_chunk):
            stop = min(start + self.view_chunk, self.n_views)
            grid, _ = self._grid(start, stop, to_native=to_native, rectification=rectification)
            outputs.append(F.grid_sample(y[start:stop, None], grid, mode="bilinear",
                                         padding_mode="zeros", align_corners=False)[:, 0])
        return torch.cat(outputs)

    def to_native(self, canonical_projection):
        y = self._tensor(canonical_projection, (self.n_views, *self.rectification.shape_vu))
        return self._resample(y, to_native=True)

    def to_canonical(self, native_projection):
        y = self._tensor(native_projection, self.projection_shape)
        return self._resample(y, to_native=False)

    def transpose_to_native(self, native_projection):
        """Exact discrete transpose of ``to_native``; NOT inverse rectification."""
        y = self._tensor(native_projection, self.projection_shape)
        outputs = []
        for start in range(0, self.n_views, self.view_chunk):
            stop = min(start + self.view_chunk, self.n_views)
            grid, _ = self._grid(start, stop, to_native=True)
            with torch.enable_grad():
                probe = torch.zeros((stop - start, 1, *self.rectification.shape_vu),
                                    device=self.device, dtype=torch.float32, requires_grad=True)
                projected = F.grid_sample(probe, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                outputs.append(torch.autograd.grad(projected, probe, y[start:stop, None])[0][:, 0])
        return torch.cat(outputs)

    @property
    def valid_projection_mask(self):
        """Native pixels with complete support on the virtual detector (computed lazily)."""
        return torch.cat([self._grid(s, min(s + self.view_chunk, self.n_views), to_native=True)[1]
                          for s in range(0, self.n_views, self.view_chunk)])

    @property
    def rectification_valid_mask(self):
        """Virtual pixels with complete native bilinear support; padding is not measured."""
        return torch.cat([self._grid(s, min(s + self.view_chunk, self.n_views), to_native=False)[1]
                          for s in range(0, self.n_views, self.view_chunk)])

    def project(self, volume, P=None):
        volume = self._tensor(volume, self.volume_shape_zyx)
        p = self._P(P)
        dx, dy, dz = self.spacing_xyz_mm
        if self.backend == "leap":
            from fm3d.leap_projector import leap_project_3d_batched
            y = leap_project_3d_batched(volume[None, None], p[None], self.u_coords,
                                        self.v_coords, dx=dx, dy=dy, dz=dz)[0]
        else:
            from fm3d.projector_3d import reference_project_3d_batched
            y = reference_project_3d_batched(volume[None, None], p[None], self.u_coords,
                                             self.v_coords, dx=dx, dy=dy, dz=dz,
                                             n_samples=self.reference_samples,
                                             view_chunk=self.view_chunk, row_chunk=8)[0]
        return self.to_native(y)

    def project_tangent(self, volume, P, Pdot):
        """Analytic Joseph directional derivative followed by fixed linear resampling."""
        if self.backend != "leap":
            raise RuntimeError("analytic Joseph tangent requires the production LEAP/CUDA backend")
        from fm3d.leap_projector import leap_project_3d_tangent
        volume = self._tensor(volume, self.volume_shape_zyx)
        dx, dy, dz = self.spacing_xyz_mm
        value, tangent = leap_project_3d_tangent(volume[None, None], self._P(P)[None],
                                                self._P(Pdot)[None], self.u_coords,
                                                self.v_coords, dx=dx, dy=dy, dz=dz)
        return self.to_native(value[0]), self.to_native(tangent[0])

    def adjoint(self, native_projection, P=None):
        """R^T then legacy LEAP VD. VD is an approximate, not exact, adjoint."""
        if self.backend != "leap":
            raise RuntimeError("clinical adjoint requires LEAP VD; no silent reference substitution")
        from fm3d.leap_projector import leap_backproject_3d_batched
        g = self.transpose_to_native(native_projection)
        d, h, w = self.volume_shape_zyx
        dx, dy, dz = self.spacing_xyz_mm
        return leap_backproject_3d_batched(g[None], self._P(P)[None], self.u_coords,
                                           self.v_coords, D=d, H=h, W=w, dx=dx, dy=dy, dz=dz)[0, 0]

    def fdk(self, native_projection, P=None):
        """Existing FM3D cosine/Wang/ramp/FDK applied to rectified observations.

        No fitted intensity scale is applied. Uniform angular quadrature is used;
        calibrated nonuniform trajectories need a separately validated weighting.
        """
        if self.fdk_mode == "source_native":
            return self._source_native_fdk(native_projection, P)
        from fm3d.projector_3d import fdk_conebeam_3d_batched
        g = self.to_canonical(native_projection)
        d, h, w = self.volume_shape_zyx
        dx, dy, dz = self.spacing_xyz_mm
        return fdk_conebeam_3d_batched(g[None], self._P(P)[None], self.u_coords,
                                      self.v_coords, self.cfg, D=d, H=h, W=w,
                                      dx=dx, dy=dy, dz=dz, window=self.window,
                                      cutoff=self.cutoff, trunc_pad=self.trunc_pad,
                                      view_chunk=self.view_chunk, vox_chunk=self.vox_chunk,
                                      _torch_ref=self.backend == "torch_reference")[0]

    def _source_native_fdk(self, native_projection, P=None):
        """Native source filter and weights, then the unchanged LEAP VD FDK sum.

        Native W = H[2,2]*canonical_depth for this orthogonal rectification.
        The scanner weight is (geoW/nativeW)^2*d_beta/2; fold its numerator
        into g and let the existing BP supply 1/canonical_depth^2. No additional
        physical normalization or fitted gain is applied.
        """
        y = self._tensor(native_projection, self.projection_shape)
        r = self.native_fdk_rectification
        p = self._P(P)[None]
        d, h, w = self.volume_shape_zyx
        dx, dy, dz = self.spacing_xyz_mm
        nv, nu = r.shape_vu
        du, dv = r.pitch_uv_mm
        u0, v0 = r.offset_uv_mm
        if self.backend == "leap" and torch.is_grad_enabled() and (y.requires_grad or p.requires_grad):
            raise RuntimeError("source-native LEAP FDK is a no_grad operator; use explicit tangent/data bridge construction")
        reconstruction = torch.zeros((d, h, w), dtype=torch.float32, device=self.device)
        for start, stop, filtered in self._native_filter.iter_chunks(y):
            grid, _ = self._grid(start, stop, to_native=False, rectification=r)
            rectified = F.grid_sample(filtered[:, None], grid, mode="bilinear",
                                       padding_mode="zeros", align_corners=False)[:, 0]
            g = (rectified * self._native_bp_weight[start:stop, None, None])[None]
            if self.backend == "leap":
                from fm3d.leap_projector import leap_fdk_backproject
                contribution = leap_fdk_backproject(g, p[:, start:stop], D=d, H=h, W=w,
                                                     dx=dx, dy=dy, dz=dz, du=du, dv=dv,
                                                     u0=u0, v_off=v0)[0]
            else:
                from fm3d.projector_3d import _backproject_static_torch
                contribution = _backproject_static_torch(g, p[:, start:stop], D=d, H=h, W=w,
                                                         dx=dx, dy=dy, dz=dz, du=du, dv=dv,
                                                         u0=u0, v_off=v0, half_u=nu*du/2,
                                                         half_v=nv*dv/2, eps=1e-8,
                                                         view_chunk=self.view_chunk,
                                                         vox_chunk=self.vox_chunk).reshape(d, h, w)
            reconstruction = reconstruction + contribution
        return reconstruction
