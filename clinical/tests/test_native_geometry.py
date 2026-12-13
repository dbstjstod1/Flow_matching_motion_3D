"""Independent geometric identities for source filtering with canonical BP."""
import unittest

import numpy as np

from clinical.operator import rectify_camera


def cameras():
    # Unequal homogeneous scales make an omitted W_native/W_canonical correction
    # visible, independently of detector rectification/interpolation accuracy.
    canonical = np.array([[[500, 0, 0, 0], [0, 500, 0, 0], [0, 0, 1, 300]],
                          [[500, 0, 0, -5000], [0, 500, 0, 1000], [0, 0, 1, 320]]], dtype=float)
    h = np.array([[[2.5, .05, 20], [0, 2.4, 15], [.0001, -.0002, 1.3]],
                  [[2.6, -.03, 21], [0, 2.5, 16], [-.0002, .0001, .8]]])
    return h @ canonical


class NativeCanonicalWeightTests(unittest.TestCase):
    def test_native_projective_scale_and_same_right_motion_preserve_weighted_value(self):
        native = cameras()
        rectification = rectify_camera(native, (31, 41), sdd_mm=500, pitch_uv_mm=(.4, .4))
        canonical = rectification.canonical_pmat
        homography = rectification.native_from_canonical
        points = np.array([[1, 2, 3, 1], [-2, 1, 35, 1], [.5, -.7, -10, 1]])
        a = .09
        motion = np.array([[np.cos(a), -np.sin(a), 0, 2],
                           [np.sin(a), np.cos(a), 0, -3],
                           [0, 0, 1, 4], [0, 0, 0, 1]])
        reference_scale = np.array([310, 330])
        angular_weights = np.array([.011, .013]) / 2
        for transform in (np.eye(4), motion):
            with self.subTest(moved=not np.array_equal(transform, np.eye(4))):
                native_h = np.einsum("vij,pj->vpi", native @ transform, points)
                canonical_h = np.einsum("vij,pj->vpi", canonical @ transform, points)
                canonical_uv1 = canonical_h / canonical_h[..., 2:]
                warped_h = np.einsum("vij,vpj->vpi", homography, canonical_uv1)
                native_uv = native_h[..., :2] / native_h[..., 2:]
                warped_uv = warped_h[..., :2] / warped_h[..., 2:]
                # Affine analytic sinogram avoids a shared implementation of
                # interpolation hiding coordinate or homogeneous-scale errors.
                native_value = 3 + .2 * native_uv[..., 0] - .1 * native_uv[..., 1]
                rectified_value = 3 + .2 * warped_uv[..., 0] - .1 * warped_uv[..., 1]
                native_bp = native_value * (reference_scale[:, None] / native_h[..., 2])**2 * angular_weights[:, None]
                canonical_bp = (rectified_value * reference_scale[:, None]**2 * angular_weights[:, None]
                                / warped_h[..., 2]**2 / canonical_h[..., 2]**2)
                np.testing.assert_allclose(canonical_bp, native_bp, rtol=1e-12, atol=1e-12)
                uncorrected = rectified_value * (reference_scale[:, None] / canonical_h[..., 2])**2 * angular_weights[:, None]
                self.assertGreater(np.linalg.norm(uncorrected - native_bp) / np.linalg.norm(native_bp), .2)

    def test_chosen_canonical_plane_makes_scale_constant_per_view(self):
        native = cameras()
        r = rectify_camera(native, (31, 41), sdd_mm=500, pitch_uv_mm=(.4, .4))
        np.testing.assert_allclose(r.native_from_canonical[:, 2, :2], 0, atol=1e-14)
        np.testing.assert_allclose(r.native_from_canonical[:, 2, 2],
                                   np.linalg.norm(native[:, 2, :3], axis=1), rtol=1e-12)

    def test_right_extended_native_panel_keeps_same_camera_and_covers_extension(self):
        native = cameras()
        original = rectify_camera(native, (31, 41), sdd_mm=500, pitch_uv_mm=(.4, .4))
        extended = rectify_camera(native, (31, 61), sdd_mm=500, pitch_uv_mm=(.4, .4))
        np.testing.assert_allclose(original.canonical_pmat, extended.canonical_pmat, atol=1e-12)
        np.testing.assert_allclose(original.native_from_canonical, extended.native_from_canonical, atol=1e-12)
        # The original pixel coordinates remain unchanged; extension adds only
        # columns at its right. Every extended native center must fit the grid.
        boundary_centers = np.array([[0, 0, 1], [60, 0, 1], [0, 30, 1], [60, 30, 1]])
        hom = np.einsum("vij,pj->vpi", extended.canonical_from_native, boundary_centers)
        uv = hom[..., :2] / hom[..., 2:]
        shape_uv = np.array(extended.shape_vu)[::-1]
        pixels = ((uv - extended.offset_uv_mm) / extended.pitch_uv_mm + (shape_uv - 1) / 2)
        self.assertTrue(np.all(pixels >= -.5 - 1e-10))
        self.assertTrue(np.all(pixels <= shape_uv - .5 + 1e-10))


if __name__ == "__main__":
    unittest.main()
