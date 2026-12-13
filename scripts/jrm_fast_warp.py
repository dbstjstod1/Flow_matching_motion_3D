"""Native affine-grid forward with separable reductions in its backward.

The released JRM warper uses ``affine_grid`` followed by ``grid_sample``.
Its native affine-grid backward constructs a homogeneous coordinate volume
and multiplies matrices with a very long reduction dimension.  For a regular
3D output grid, the same twelve derivatives can instead be obtained from
three coordinate marginals.  This avoids the homogeneous volume allocation.

This module preserves the native FP32/FP64 forward and grid-sample backward.
Only the order of floating-point additions in the affine gradient changes.
No third-party CUDA extension or compilation is required.
"""

import torch
import torch.nn.functional as F


def _coordinates(length, reference, align_corners):
    if length == 1:
        return reference.new_zeros(1)
    coordinates = torch.linspace(
        -1, 1, length, dtype=reference.dtype, device=reference.device
    )
    if not align_corners:
        # Keep ATen's two operations, including their FP32 rounding.
        coordinates = coordinates * (length - 1) / length
    return coordinates


class _AffineGrid3D(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, size, align_corners):
        if len(size) != 5:
            raise ValueError("Separable affine-grid backward requires a 5D size")
        ctx.spatial_size = tuple(size[2:])
        ctx.align_corners = align_corners
        return F.affine_grid(theta, size, align_corners=align_corners)

    @staticmethod
    def backward(ctx, grad_grid):
        depth, height, width = ctx.spatial_size
        # grad_grid is [N, D, H, W, xyz].  Reduce spatial dimensions
        # before multiplying by coordinates, keeping intermediates small.
        along_x = grad_grid.sum(dim=(1, 2))
        along_y = grad_grid.sum(dim=(1, 3))
        along_z = grad_grid.sum(dim=(2, 3))
        x = _coordinates(width, grad_grid, ctx.align_corners)
        y = _coordinates(height, grad_grid, ctx.align_corners)
        z = _coordinates(depth, grad_grid, ctx.align_corners)
        grad_x = (along_x * x[None, :, None]).sum(dim=1)
        grad_y = (along_y * y[None, :, None]).sum(dim=1)
        grad_z = (along_z * z[None, :, None]).sum(dim=1)
        grad_translation = along_x.sum(dim=1)
        return torch.stack(
            (grad_x, grad_y, grad_z, grad_translation), dim=-1
        ), None, None


def affine_grid_3d(theta, size, align_corners=False):
    """Build the native grid while using a memory-efficient affine gradient."""
    return _AffineGrid3D.apply(theta, tuple(size), align_corners)


class FastRigidWarper:
    """Drop-in ``RigidWarper`` adapter preserving released translation units."""

    def transform(self, x, theta):
        depth, height, width = x.shape[2:]
        scale = theta.new_tensor([width - 1, height - 1, depth - 1])
        normalized_theta = theta.clone()
        normalized_theta[:, :, 3] = 2 * normalized_theta[:, :, 3] / scale
        grid = affine_grid_3d(normalized_theta, x.size(), align_corners=False)
        return F.grid_sample(
            x, grid, align_corners=False, mode="bilinear", padding_mode="zeros"
        )
