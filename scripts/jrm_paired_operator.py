"""Paired native JRM projection without the discarded cross-view projections.

The released composition warps B volumes, projects each at all B angles, and
extracts the diagonal. This composition projects each warped volume at its own
angle. The projector, interpolation, logical batch, and loss are unchanged.

This is a first-order FP32 operator for the upstream single-channel Extractor.
Microbatching limits warp working buffers; autograd still retains warp grids
for the entire logical batch until its loss is backpropagated.
"""
from __future__ import annotations

import torch

from src.physics.composed_physics import (
    ExtractorRadonRigidWarper,
    convert_m1_p1_to_attenuation,
)
from src.physics.physics import Extractor


class _SharedAttenuation(torch.autograd.Function):
    """Normalize shared storage once, preserving every input element's VJP.

    Simply normalizing x[:1] before expanding would give an incorrect gradient
    with respect to x itself, although the shared source's summed gradient would
    agree. The explicit elementwise backward also supports a zero-stride leaf.
    """

    @staticmethod
    def forward(ctx, x):
        return convert_m1_p1_to_attenuation()(x[:1]).expand_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Match the reverse order of upstream's multiply, divide, and add.
        return grad_output / 2 * (0.0193 * (2000 / 1000 + 1))


class PairedExtractorRadonRigidWarper(ExtractorRadonRigidWarper):
    """Drop-in composition for one motion and one projection angle per image.

    Args:
        extractor: The upstream diagonal ``Extractor``.
        radon: The upstream ``ConeBeam`` wrapper with differentiable transform.
        warper: The upstream ``RigidWarper`` (or a compatible implementation).
        microbatch: Maximum number of volumes passed to one warp call. It does
            not change the data-fidelity batch or any loss normalization.
    """

    def __init__(self, extractor, radon, warper, microbatch: int = 36):
        super().__init__(extractor=extractor, radon=radon, warper=warper)
        if not isinstance(microbatch, int) or isinstance(microbatch, bool) or microbatch < 1:
            raise ValueError("microbatch must be a positive integer")
        if type(extractor) is not Extractor:
            raise TypeError("The paired operator requires the upstream diagonal Extractor")
        self.microbatch = microbatch

    def transform(self, x, theta, angles=None, unnormalize=False):
        if x.ndim != 5 or x.shape[1] != 1 or x.shape[0] < 1:
            raise ValueError("Expected a nonempty x with shape (B, 1, D, H, W)")
        if x.dtype != torch.float32:
            raise TypeError("Paired single-angle native projection requires FP32 inputs")
        if theta.shape != (x.shape[0], 3, 4):
            raise ValueError("Expected theta with shape (B, 3, 4)")
        if angles is None:
            angles = self.radon.cone_beam.angles.to(x.device)
        if angles.ndim != 1 or angles.shape[0] != x.shape[0]:
            raise ValueError("Each input volume must have exactly one corresponding angle")

        if unnormalize:
            x = _SharedAttenuation.apply(x) if x.stride(0) == 0 else self.unnormalizer(x)

        projections = []
        # split/unbind each tensor once so backward concatenates gradients once
        # instead of scattering a dense B-volume gradient for every slice.
        for volumes, transforms, view_angles in zip(
            x.split(self.microbatch, dim=0),
            theta.split(self.microbatch, dim=0),
            angles.split(self.microbatch, dim=0),
        ):
            warped = self.warper.transform(volumes, transforms)
            for volume, angle in zip(warped.unbind(0), view_angles.unbind(0)):
                projections.append(self.radon.transform(volume.unsqueeze(0), angle.reshape(1)))

        # Native single-angle output is (1, 1, 1, detector_v, detector_u).
        return torch.cat(projections, dim=2)
