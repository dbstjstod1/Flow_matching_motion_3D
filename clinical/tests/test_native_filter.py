"""Independent torch/native-numpy filter parity and tangent differentiability.

The numpy oracle is the separate source-transcribed implementation validated
against the provided scanner reconstruction. These tests check the torch port,
not production LEAP reconstruction accuracy or CUDA numerical equivalence.
"""

from dataclasses import replace
import unittest

import numpy as np
import torch

from clinical.native_filter import NativeFilterEngine
from clinical.native_reference import native_filtered_view
from clinical.tests import test_native_reference


class NativeFilterTests(unittest.TestCase):
    def setUp(self):
        self.cfg = test_native_reference.NativeReferenceTest().fixture()
        self.rng = np.random.default_rng(731)

    def oracle(self, values, cfg=None):
        cfg = self.cfg if cfg is None else cfg
        return np.stack([native_filtered_view(values, view, cfg) for view in range(cfg.views)])

    def assert_oracle(self, values, cfg=None):
        cfg = self.cfg if cfg is None else cfg
        tensor = torch.tensor(values, dtype=torch.float32)
        result = NativeFilterEngine(cfg, device="cpu").filter(tensor)
        self.assertEqual(tuple(result.shape), (cfg.views, cfg.nv, cfg.nu_ext))
        self.assertEqual(result.dtype, torch.float32)
        np.testing.assert_allclose(result.detach().numpy(), self.oracle(values, cfg),
                                   rtol=2e-5, atol=2e-6)
        return result

    def test_every_view_matches_independent_numpy_oracle(self):
        cfg = self.cfg
        values = self.rng.normal(size=(cfg.views, cfg.nv, cfg.nu)).astype(np.float32)
        self.assert_oracle(values)

    def test_opposite_view_impulse_and_row_coordinates_match(self):
        cfg = self.cfg
        values = np.zeros((cfg.views, cfg.nv, cfg.nu), dtype=np.float32)
        values[cfg.views // 2, 1, 4] = 1.25
        values[cfg.views // 2 + 1, 3, 6] = -.7
        actual = self.assert_oracle(values)
        self.assertGreater(float(actual[0].abs().max()), 0)
        self.assertEqual(float(actual[:, 0].abs().max()), 0)

    def test_even_detector_and_no_extrapolation_cases_match(self):
        # Exercise the source's old-pixel taper boundaries with both parities,
        # and the zero-extension path without an invented tail interpolation.
        cases = [replace(self.cfg, old_nu=16),
                 replace(self.cfg, old_nu=16, old_ext=0, ext=0, nu_ext=8,
                         opposite_length=3, seam_length=0, fft_length=32,
                         center_u_ext=self.cfg.center_u)]
        for cfg in cases:
            with self.subTest(old_nu=cfg.old_nu, extension=cfg.old_ext):
                values = self.rng.normal(size=(cfg.views, cfg.nv, cfg.nu)).astype(np.float32)
                self.assert_oracle(values, cfg)

    def test_zero_and_negative_data_preserve_filter_linearity(self):
        cfg = self.cfg
        engine = NativeFilterEngine(cfg, device="cpu")
        a = torch.tensor(self.rng.normal(size=(cfg.views, cfg.nv, cfg.nu)), dtype=torch.float32)
        b = torch.tensor(self.rng.normal(size=a.shape), dtype=torch.float32)
        self.assertEqual(float(engine.filter(torch.zeros_like(a)).abs().max()), 0)
        torch.testing.assert_close(engine.filter(.7 * a - .2 * b),
                                   .7 * engine.filter(a) - .2 * engine.filter(b),
                                   rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(engine.filter(-a), -engine.filter(a), rtol=0, atol=0)

    def test_autograd_matches_linear_adjoint_identity_and_difference(self):
        cfg = self.cfg
        engine = NativeFilterEngine(cfg, device="cpu")
        values = torch.tensor(self.rng.normal(size=(cfg.views, cfg.nv, cfg.nu)),
                              dtype=torch.float32, requires_grad=True)
        output = engine.filter(values)
        weights = torch.tensor(self.rng.normal(size=output.shape), dtype=torch.float32)
        gradient, = torch.autograd.grad((output * weights).sum(), values)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().max()), 0)
        torch.testing.assert_close((gradient * values).sum(), (output * weights).sum(),
                                   rtol=2e-5, atol=1e-5)
        direction = torch.tensor(self.rng.normal(size=values.shape), dtype=torch.float32)
        epsilon = .01
        with torch.no_grad():
            finite_difference = (((engine.filter(values + epsilon * direction) -
                                  engine.filter(values - epsilon * direction)) * weights).sum() / (2 * epsilon))
        torch.testing.assert_close(finite_difference, (gradient * direction).sum(),
                                   rtol=2e-4, atol=2e-4)

    def test_filter_does_not_modify_measured_values(self):
        cfg = self.cfg
        values = torch.tensor(self.rng.normal(size=(cfg.views, cfg.nv, cfg.nu)), dtype=torch.float32)
        original = values.clone()
        NativeFilterEngine(cfg, device="cpu").filter(values)
        torch.testing.assert_close(values, original, rtol=0, atol=0)

    def test_chunk_boundaries_keep_global_opposite_view_indices(self):
        cfg = self.cfg
        values = torch.tensor(self.rng.normal(size=(cfg.views, cfg.nv, cfg.nu)), dtype=torch.float32)
        # Five views leaves a final partial chunk and crosses the opposite-view
        # wrap; all source views must remain available to every output chunk.
        actual = NativeFilterEngine(cfg, device="cpu", view_chunk=5).filter(values)
        expected = NativeFilterEngine(cfg, device="cpu", view_chunk=1).filter(values)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
