"""CPU source-oracle, gradient and compatibility checks for clinical Wang WLS."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from clinical.comparators import jrm
from clinical.comparators.jrm_weighting import make_data_weights, native_wang_columns, weighted_ray_sum
from clinical.native_filter import NativeFilterEngine
from clinical.native_reference import NativeFilterConfig


def native_config():
    # Delivered bright CT BIN2 geometry; includes native/extended detector
    # centers separately so accidentally choosing the latter cannot pass.
    return NativeFilterConfig(800, 632, 388, 776, 232, 116, 504, 378, 98, 2048,
                              63., 121., 42.5, 131., .456, .456, 443., 650., .45, .5)


class LinearContext:
    def __init__(self):
        generator = torch.Generator().manual_seed(5123)
        self.A = torch.randn(5, 3, 8, 4, generator=generator, dtype=torch.float64)
        self.B = torch.randn(5, 3, 8, 2, generator=generator, dtype=torch.float64)
        self.y = torch.randn(5, 3, 8, generator=generator, dtype=torch.float64)
        self.P_nom = torch.randn(5, 2, generator=generator, dtype=torch.float64)
        self.pose_basis = torch.randn(5, 2, 3, generator=generator, dtype=torch.float64)
        self.projection_mask = torch.ones_like(self.y, dtype=torch.bool)
        self.projection_mask[::2, 0, :3] = False
        self.projection_mask[1, 2, 5:] = False

    def project_views(self, mu, P, indices):
        return (torch.einsum("vrcd,d->vrc", self.A[indices], mu)
                + torch.einsum("vrcd,vd->vrc", self.B[indices], P[indices]))

    project_full_views = project_views


class JRMWeightingTests(unittest.TestCase):
    def setUp(self):
        self.ctx = LinearContext()
        self.mask = jrm._mask(self.ctx)
        self.config = replace(native_config(), views=5, nv=3, nu=8, center_u=2.)
        self.columns, self.details = make_data_weights(self.mask, "wang", self.config)
        self.mu = torch.tensor([.1, -.2, .3, .4], dtype=torch.float64)

    def explicit(self, mu, P, mask, columns):
        prediction = self.ctx.project_views(mu, P, torch.arange(5))
        weights = mask * columns
        return ((prediction-self.ctx.y).square()*weights).sum()/weights.sum()

    def test_native_source_filter_oracle_and_half_pixel_pair_identity(self):
        cfg = native_config()
        source = NativeFilterEngine(cfg, "cpu")
        actual = native_wang_columns(cfg, (cfg.views, cfg.nv, cfg.nu))
        self.assertTrue(torch.equal(actual, source.redundancy[:cfg.nu]))
        self.assertEqual(len(actual), cfg.nu)
        self.assertTrue(torch.all(actual[126:] == 2))
        torch.testing.assert_close(actual[:126]+actual[:126].flip(0), torch.full((126,), 2.))
        self.assertGreater(float(actual[0]), 0)
        self.assertLess(float(actual[0]), 1e-3)

    def test_valid_ray_normalization_and_pose_denominator(self):
        torch.testing.assert_close(weighted_ray_sum(self.mask, self.columns), self.mask.sum())
        pose = self.mask.clone(); pose[:, (0, 2)] = 0
        torch.testing.assert_close(weighted_ray_sum(pose, self.columns), (pose*self.columns).sum())
        self.assertAlmostEqual(self.details["normalized_mean_valid"], 1., places=12)
        raw = native_wang_columns(self.config, self.mask.shape, dtype=self.mask.dtype)
        torch.testing.assert_close(self.explicit(self.mu, self.ctx.P_nom, pose, raw),
                                   self.explicit(self.mu, self.ctx.P_nom, pose, self.columns))

    def test_streamed_image_gradient_matches_explicit_wls_for_every_chunking(self):
        reference = self.mu.clone().requires_grad_(True)
        expected = self.explicit(reference, self.ctx.P_nom, self.mask, self.columns)
        expected.backward()
        for chunk in (1, 2, 5):
            with self.subTest(chunk=chunk):
                actual = self.mu.clone().requires_grad_(True)
                loss = jrm._data_backward(self.ctx, actual, lambda: self.ctx.P_nom,
                    self.mask, weighted_ray_sum(self.mask, self.columns), chunk,
                    full_image=True, column_weights=self.columns)
                self.assertAlmostEqual(loss, float(expected.detach()), places=12)
                torch.testing.assert_close(actual.grad, reference.grad, rtol=1e-12, atol=1e-12)
        wrong = self.mu.clone().requires_grad_(True)
        self.explicit(wrong, self.ctx.P_nom, self.mask, self.columns.square()).backward()
        self.assertGreater(float((wrong.grad-reference.grad).abs().max()), .01)

    def test_motion_gradient_uses_same_columns_inside_fixed_pose_band(self):
        pose_mask = self.mask.clone(); pose_mask[:, (0, 2)] = 0
        theta = torch.tensor([.1, -.2, .3], dtype=torch.float64, requires_grad=True)
        def cameras(t):
            return self.ctx.P_nom + torch.einsum("vdp,p->vd", self.ctx.pose_basis, t)
        expected = self.explicit(self.mu, cameras(theta), pose_mask, self.columns)
        expected.backward(); reference = theta.grad.clone(); theta.grad = None
        value = jrm._data_backward(self.ctx, self.mu, lambda: cameras(theta), pose_mask,
            weighted_ray_sum(pose_mask, self.columns), 2, column_weights=self.columns)
        self.assertAlmostEqual(value, float(expected.detach()), places=12)
        torch.testing.assert_close(theta.grad, reference, rtol=1e-12, atol=1e-12)

    def test_uniform_default_preserves_original_objective_and_gradients(self):
        columns, _ = make_data_weights(self.mask)
        self.assertIsNone(columns)
        actual = self.mu.clone().requires_grad_(True)
        reference = self.mu.clone().requires_grad_(True)
        prediction = self.ctx.project_views(reference, self.ctx.P_nom, torch.arange(5))
        expected = ((prediction-self.ctx.y).square()*self.mask).sum()/self.mask.sum()
        expected.backward()
        loss = jrm._data_backward(self.ctx, actual, lambda: self.ctx.P_nom,
                                 self.mask, weighted_ray_sum(self.mask), 2)
        self.assertAlmostEqual(loss, float(expected.detach()), places=12)
        torch.testing.assert_close(actual.grad, reference.grad, rtol=1e-12, atol=1e-12)
        args = jrm.parser().parse_args(["infer", "--manifest", "m", "--output", "o",
                                       "--case-id", "c", "--checkpoint", "p"])
        self.assertEqual(args.data_weighting, "uniform")

    def test_uniform_report_metric_remains_distinct_from_weighted_objective(self):
        uniform = jrm.data_mse(self.ctx, self.mu, self.ctx.P_nom, 2)
        weighted = jrm.data_mse(self.ctx, self.mu, self.ctx.P_nom, 2, column_weights=self.columns)
        self.assertAlmostEqual(uniform, float(self.explicit(self.mu, self.ctx.P_nom, self.mask,
                                                          torch.ones_like(self.columns))), places=6)
        self.assertAlmostEqual(weighted, float(self.explicit(self.mu, self.ctx.P_nom, self.mask,
                                                           self.columns)), places=6)
        self.assertGreater(abs(uniform-weighted), .01)

    def test_invalid_dimensions_and_geometry_are_rejected(self):
        for shape in ((5, 8), (4, 3, 8), (5, 4, 8), (5, 3, 9)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                native_wang_columns(self.config, shape)
        for center in (-1., 0., 4., float("nan")):
            with self.subTest(center=center), self.assertRaises(ValueError):
                native_wang_columns(replace(self.config, center_u=center), (5, 3, 8))
        for weights in (torch.ones(7), torch.ones(1, 8), -torch.ones(8),
                        torch.full((8,), float("nan")), torch.ones(8, requires_grad=True)):
            with self.subTest(shape=tuple(weights.shape)), self.assertRaises(ValueError):
                weighted_ray_sum(self.mask, weights)
        with self.assertRaises(ValueError):
            weighted_ray_sum(torch.ones(3, 8), self.columns)
        with self.assertRaises(ValueError):
            weighted_ray_sum(torch.zeros_like(self.mask), self.columns)
        with self.assertRaises(ValueError):
            make_data_weights(self.mask, "wang")


if __name__ == "__main__":
    unittest.main()
