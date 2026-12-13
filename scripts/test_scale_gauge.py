"""CPU checks for the cone-beam scale gauge: the trajectory slice and the similarity alignment."""

import math
import unittest

import torch

from fm3d.reg_metric import aligned_metrics, rigid_align
from fm3d.rigid_motion import so3_exp, zero_radial_gauge


def orbit(n=36, radius=785.):
    angle = torch.arange(n, dtype=torch.float64) * (2 * math.pi / n)
    return torch.stack([radius * angle.cos(), radius * angle.sin(), torch.zeros_like(angle)], dim=-1)


class ZeroRadialGaugeTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.centres = orbit()
        self.theta = torch.randn(36, 6, generator=generator, dtype=torch.float64)
        self.theta[:, :3] *= 3.
        self.theta[:, 3:] *= .03
        # A gantry-synchronous translation: the footprint of a wrong object size.
        self.theta[:, :3] += 4. * self.centres / self.centres.norm(dim=-1, keepdim=True)

    def radial(self, theta):
        return ((self.centres * theta[:, :3]).sum(-1) / self.centres.norm(dim=-1)).mean()

    def test_slice_is_reached_and_idempotent(self):
        fixed = zero_radial_gauge(self.theta, self.centres)
        self.assertGreater(abs(self.radial(self.theta)), 3.)
        self.assertLess(abs(self.radial(fixed)), 1e-9)
        torch.testing.assert_close(fixed[:, 3:], self.theta[:, 3:])
        torch.testing.assert_close(zero_radial_gauge(fixed, self.centres), fixed)

    def test_every_ray_meets_the_rescaled_object_point(self):
        # Object point q under (R, t) and q/s under (R, t') lie on one ray from the source,
        # the second at 1/s of the distance.
        fixed = zero_radial_gauge(self.theta, self.centres)
        radii = self.centres.norm(dim=-1)
        s = 1 - self.radial(self.theta) / radii.mean()
        q = torch.tensor([30., -45., 20.], dtype=torch.float64)
        rotation = so3_exp(self.theta[:, 3:])
        before = rotation @ q + self.theta[:, :3] - self.centres
        after = rotation @ (q / s) + fixed[:, :3] - self.centres
        torch.testing.assert_close(after, before / s)

    def test_is_differentiable(self):
        theta = self.theta.clone().requires_grad_(True)
        zero_radial_gauge(theta, self.centres).square().sum().backward()
        self.assertTrue(torch.isfinite(theta.grad).all())


class SimilarityAlignmentTest(unittest.TestCase):
    def test_recovers_an_isotropic_scale(self):
        axis = torch.linspace(-1, 1, 40)
        z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
        def blobs(scale):
            # Analytic soft-edged balls: the scaled copy carries no resampling blur of its own,
            # and size is set by edge POSITION (a Gaussian's width would confound scale with the
            # alignment's own interpolation blur).
            a, b, c = x * scale, y * scale, z * scale
            big = ((a - .1) ** 2 + b ** 2 + (c + .1) ** 2).sqrt()
            small = ((a + .25) ** 2 + (b - .2) ** 2 + c ** 2).sqrt()
            return torch.sigmoid((.6 - big) / .04) + .6 * torch.sigmoid((.2 - small) / .04)

        reference = blobs(1.)
        # The source is the reference shrunk by 3 %: sampling it at 0.97 x restores it.
        source = blobs(1 / .97)
        _, theta = rigid_align(source, reference, (1., 1., 1.), iters=300, scale=True)
        self.assertEqual(theta.numel(), 7)
        self.assertAlmostEqual(float(theta[6]), -3., delta=.3)
        scores = aligned_metrics(source, reference, (1., 1., 1.), iters=300, similarity=True)
        self.assertGreater(scores["psnr_similarity"], scores["psnr_aligned"] + 3.)
        self.assertAlmostEqual(scores["scale_percent"], -3., delta=.3)


if __name__ == "__main__":
    unittest.main()
