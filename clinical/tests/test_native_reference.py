import unittest
from dataclasses import replace
import numpy as np
from scipy.fft import irfft

from clinical.native_reference import NativeFilterConfig, _sample_columns, native_filtered_view, source_ramp_spectrum


class NativeReferenceTest(unittest.TestCase):
    def fixture(self):
        return NativeFilterConfig(12, 5, 8, 17, 8, 4, 12, 8, 1, 64,
                                  2.25, 4.25, 2.5, 2.5, .3, .3, 40, 65, .45, .5)

    def test_nyquist_ramp_matches_known_spatial_ram_lak(self):
        n, delta = 64, .4
        impulse = irfft(source_ramp_spectrum(n, delta, .5, 1), n=n)
        self.assertAlmostEqual(float(impulse[0]), 1 / (4 * delta), places=6)
        for distance in (1, 3, 5):
            self.assertAlmostEqual(float(impulse[distance]), -1 / (np.pi**2 * distance**2 * delta), places=6)
        self.assertLess(float(np.abs(impulse[2:10:2]).max()), 1e-7)

    def test_source_bin2_mirror_interpolation_and_original_taper(self):
        cfg = self.fixture()
        frame = np.tile(np.arange(cfg.nu, dtype=np.float32), (cfg.nv, 1))
        coords = np.array([1.25, 6.5, 8.5, 12.])
        actual = _sample_columns(frame, coords, cfg)[0]
        expected = [1.25, 6.5, 7 * np.cos(np.pi / 16), 0]
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_zero_data_and_linearity_of_entire_native_filter(self):
        cfg = self.fixture()
        rng = np.random.default_rng(4)
        a = rng.normal(size=(cfg.views, cfg.nv, cfg.nu)).astype(np.float32)
        b = rng.normal(size=a.shape).astype(np.float32)
        self.assertEqual(float(np.abs(native_filtered_view(np.zeros_like(a), 2, cfg)).max()), 0)
        left = native_filtered_view(.7*a - .2*b, 3, cfg)
        right = .7*native_filtered_view(a, 3, cfg) - .2*native_filtered_view(b, 3, cfg)
        np.testing.assert_allclose(left, right, atol=1e-6, rtol=1e-5)

    def test_opposite_views_affect_current_filtered_view(self):
        cfg = self.fixture()
        a = np.zeros((cfg.views, cfg.nv, cfg.nu), dtype=np.float32)
        a[cfg.views//2:] = 1
        self.assertGreater(float(np.abs(native_filtered_view(a, 0, cfg)).max()), 0)


if __name__ == "__main__":
    unittest.main()
