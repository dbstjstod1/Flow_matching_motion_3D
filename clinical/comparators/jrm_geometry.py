"""Expanded physical support for the clinical JRM image/motion objective.

The scanner cameras, measured detector and native filter stay unchanged. The
image grid expands symmetrically so unmeasured/cropped anatomy is not silently
declared air. The image optimizer can update an exterior nuisance image while
the learned JRM prior remains on the original, matched 256³ network ROI.

This is an explicit clinical acquisition adapter, not a change to the denoiser,
DDIM transition, motion representation or prior output definition.
"""
from __future__ import annotations

from collections import OrderedDict
import copy

import numpy as np
import torch
import torch.nn.functional as F


def contiguous_view_range(indices, views):
    if isinstance(indices, slice):
        start, stop, step = indices.indices(views)
        ix = np.arange(start, stop, step)
    elif isinstance(indices, torch.Tensor):
        ix = indices.detach().cpu().numpy()
    else:
        ix = np.asarray(indices)
    if ix.ndim != 1 or len(ix) < 1 or not np.issubdtype(ix.dtype, np.integer):
        raise ValueError("View indices must be a nonempty integer vector")
    start, stop = int(ix[0]), int(ix[-1])+1
    if start < 0 or stop > views or not np.array_equal(ix, np.arange(start,stop)):
        raise ValueError("A contiguous ascending view chunk is required")
    return start, stop


class ExtendedJRMContext:
    """Own an existing CaseContext and extend only its physical image support.

    ``exterior_mu`` is an optional differentiable full-grid image in native mu
    units. Only its values outside ``full_roi_mask`` enter the forward model.
    The caller owns its parameterization/optimizer. With no supplied exterior,
    its initial extended FDK values are used. No proposed-model reconstruction
    or estimated motion is imported.
    """
    @torch.no_grad()
    def __init__(self, base_ctx, *, ext_z=92, ext_xy=32, view_batch=64,
                 grid_cache_bytes=6*1024**3, pose_path_fraction=.5,
                 pose_row_fraction=.5):
        if any(type(v) is not int or v < 0 for v in (ext_z,ext_xy)):
            raise ValueError("Physical support padding must be nonnegative integer voxels")
        if view_batch < 1 or grid_cache_bytes < 0:
            raise ValueError("Invalid view chunk/cache budget")
        if not 0 < pose_path_fraction <= 1 or not 0 < pose_row_fraction <= 1:
            raise ValueError("Pose row thresholds must lie in (0,1]")
        self.base = base_ctx
        self.case_id, self.device = base_ctx.case_id, base_ctx.device
        self.manifest, self.gate = base_ctx.manifest, base_ctx.gate
        self.native_op = base_ctx.op
        self.op = copy.copy(base_ctx.op)
        self.roi = base_ctx.roi
        self.P_nom, self.y = base_ctx.P_nom, base_ctx.y
        self.projection_mask = base_ctx.projection_mask
        self.network_mask = base_ctx.network_mask
        self.initial_net_mu = base_ctx.initial_net_mu
        self.native_shape = tuple(self.native_op.volume_shape_zyx)
        d,h,w = self.native_shape
        self.ext_z, self.ext_xy = ext_z, ext_xy
        self.padding = (ext_xy,ext_xy,ext_xy,ext_xy,ext_z,ext_z)
        self.native_slices = (slice(ext_z,ext_z+d),slice(ext_xy,ext_xy+h),slice(ext_xy,ext_xy+w))
        self.op.volume_shape_zyx = (d+2*ext_z,h+2*ext_xy,w+2*ext_xy)
        self.grid_cache_bytes = int(grid_cache_bytes)
        self._grid_cache = OrderedDict()
        self._cached_grid_bytes = 0
        self._closed = False
        full = self.op.fdk(self.y).detach()
        self.initial_center_relative_error = float(
            (full[self.native_slices]-base_ctx.initial_mu).norm()/base_ctx.initial_mu.norm().clamp_min(1e-12))
        if not torch.isfinite(full).all() or self.initial_center_relative_error > .01:
            raise RuntimeError("Extended source-native FDK did not preserve the centered native field")
        # Bit-identical initial native content; only newly added exterior is new.
        full[self.native_slices] = base_ctx.initial_mu
        self.initial_full_mu = full
        self.initial_mu = full
        self.full_roi_mask = self.from_network(self.network_mask.float()) > .5
        self.exterior_mask = ~self.full_roi_mask
        self.initial_background_mu = self.initial_full_mu
        self.pose_mask, self.pose_row_fraction = self._make_pose_mask(
            view_batch,pose_path_fraction,pose_row_fraction)
        self.pose_projection_mask = self.pose_mask
        self.geometry_report = dict(
            native_shape=list(self.native_shape),extended_shape=list(self.op.volume_shape_zyx),
            padding_zyx=[ext_z,ext_xy,ext_xy],spacing_xyz_mm=list(self.op.spacing_xyz_mm),
            native_center_replaced_exactly=True,
            source_native_center_relative_error_before_replacement=self.initial_center_relative_error,
            measured_detector_shape=list(self.y.shape),synthetic_detector_rows=False,
            calibrated_cameras_unchanged=True,pose_rows=list(self.pose_rows),
            pose_path_fraction=pose_path_fraction,pose_row_fraction=pose_row_fraction,
            pose_mask_definition="Contiguous nominal-geometry row band; all acquired views and detector columns retained",
            image_mask_definition="All measured valid detector rays; image and exterior can be jointly optimized",
            prior_region="Original common network ROI only",grid_cache_bytes=self.grid_cache_bytes)

    def from_network(self, delta):
        return F.pad(self.roi.lift_delta(delta),self.padding)

    def to_network(self, full_mu):
        if tuple(full_mu.shape) != tuple(self.op.volume_shape_zyx):
            raise ValueError("Expected the extended full physical grid")
        return self.roi.extract(full_mu[self.native_slices])

    def compose_image(self, net_mu, exterior_mu=None):
        if tuple(net_mu.shape) != tuple(self.initial_net_mu.shape):
            raise ValueError("Network image must retain the original ROI shape")
        exterior_mu = self.initial_full_mu if exterior_mu is None else exterior_mu
        if tuple(exterior_mu.shape) != tuple(self.op.volume_shape_zyx):
            raise ValueError("Exterior image must use the extended physical grid")
        return exterior_mu*self.exterior_mask + self.from_network(net_mu)

    def lift_network(self, net_mu, exterior_mu=None):
        return self.compose_image(net_mu,exterior_mu)

    def _grid(self,start,stop):
        key = (start,stop)
        if key in self._grid_cache:
            value = self._grid_cache.pop(key)
            self._grid_cache[key] = value
            return value
        grid = self.op._grid(start,stop,to_native=True)[0].detach()
        size = grid.numel()*grid.element_size()
        if size <= self.grid_cache_bytes:
            while self._grid_cache and self._cached_grid_bytes+size > self.grid_cache_bytes:
                _,old = self._grid_cache.popitem(last=False)
                self._cached_grid_bytes -= old.numel()*old.element_size()
            self._grid_cache[key] = grid
            self._cached_grid_bytes += size
        return grid

    def project_full_views(self,full_mu,P_full,indices):
        from fm3d.leap_projector import leap_project_3d_batched
        if tuple(full_mu.shape) != tuple(self.op.volume_shape_zyx):
            raise ValueError("Full image must match the extended support")
        start,stop = contiguous_view_range(indices,self.op.n_views)
        P = self.P_nom if P_full is None else P_full
        dx,dy,dz = self.op.spacing_xyz_mm
        y = leap_project_3d_batched(full_mu[None,None],P[None,start:stop],
            self.op.u_coords,self.op.v_coords,dx=dx,dy=dy,dz=dz)[0]
        return F.grid_sample(y[:,None],self._grid(start,stop),mode="bilinear",
                             padding_mode="zeros",align_corners=False)[:,0]

    def project_views(self,net_mu,P_full,indices,exterior_mu=None):
        return self.project_full_views(self.compose_image(net_mu,exterior_mu),P_full,indices)

    def project(self,net_mu,P=None,exterior_mu=None):
        return self.op.project(self.compose_image(net_mu,exterior_mu),P)

    def adjoint(self,sino,P=None):
        return self.to_network(self.op.adjoint(sino,P))

    def fdk(self,P=None):
        return self.to_network(self.op.fdk(self.y,P))

    @torch.no_grad()
    def _make_pose_mask(self,view_batch,path_fraction,row_fraction):
        counts = torch.zeros(self.y.shape[1],device=self.device,dtype=torch.float64)
        inside_counts = torch.zeros_like(counts)
        native_box = torch.zeros_like(self.initial_full_mu)
        native_box[self.native_slices] = 1
        viewed = self.full_roi_mask.float()
        for start in range(0,self.op.n_views,view_batch):
            stop = min(start+view_batch,self.op.n_views)
            indices = slice(start,stop)
            in_box = self.project_full_views(native_box,self.P_nom,indices)
            in_roi = self.project_full_views(viewed,self.P_nom,indices)
            valid = self.projection_mask[start:stop]
            inside = (in_roi/in_box.clamp_min(1e-6) >= path_fraction) & (
                in_box > .5*self.op.spacing_xyz_mm[0]) & valid
            counts += valid.sum((0,2))
            inside_counts += inside.sum((0,2))
        fraction = inside_counts/counts.clamp_min(1)
        rows = torch.nonzero(fraction >= row_fraction).flatten()
        if not len(rows):
            raise RuntimeError("No nominal ROI-supported detector rows")
        lo,hi = int(rows.min()),int(rows.max())+1
        pose_mask = torch.zeros_like(self.projection_mask)
        pose_mask[:,lo:hi] = self.projection_mask[:,lo:hi]
        self.pose_rows = (lo,hi)
        return pose_mask,fraction

    def close(self):
        if self._closed:
            return
        self._grid_cache.clear()
        self._cached_grid_bytes = 0
        base = self.base
        for name in ("base","native_op","op","roi","P_nom","y","projection_mask",
                     "network_mask","initial_net_mu","initial_full_mu","initial_mu",
                     "full_roi_mask","exterior_mask","initial_background_mu","pose_mask",
                     "pose_projection_mask","pose_row_fraction"):
            setattr(self,name,None)
        self._closed = True
        base.close()
