"""Physical-grid checks independent of projector interpolation and CUDA availability."""

import copy
import unittest

import numpy as np

from clinical.runtime import (computational_grid, geometry_inputs, physical_support_report,
                              reference_overlap)


def sample_grid(shape=(10, 6, 10), spacing=(1., 1., .9), crop=(2, 8)):
    z, y, x = np.meshgrid(np.arange(*crop), np.arange(shape[1]),
                         np.arange(shape[2]), indexing="ij")
    return {"metadata": {"crop": {"source_shape_zyx": list(shape),
                                   "source_saved_z_start": crop[0],
                                   "source_saved_z_stop_exclusive": crop[1]}},
            "spacing_xyz_mm": list(spacing),
            "volume": (100 * z + 10 * y + x).astype(np.float32),
            "fov_mask": np.ones(z.shape, dtype=np.uint8)}


class ComputationalGridTests(unittest.TestCase):
    def test_primary_full_support_uses_odd_isotropic_slice_count(self):
        sample = sample_grid((512, 6, 10), (.39111328125, .39111328125, .38330078125))
        grid = computational_grid(sample, {"volume_bin": 2, "grid_policy": "isotropic"})
        self.assertEqual(grid["volume_shape_zyx"], (251, 3, 5))
        self.assertEqual(grid["spacing_xyz_mm"], (.7822265625,) * 3)
        support = physical_support_report(sample, grid["volume_shape_zyx"],
                                          grid["spacing_xyz_mm"])
        self.assertTrue(support["full_support_preserved"])
        self.assertAlmostEqual(support["native_extent_zyx_mm"][0], 196.25)
        self.assertAlmostEqual(support["padding_zyx_mm"][0], .0888671875)
        self.assertEqual(support["center_xyz_mm"], [0., 0., 0.])

    def test_missing_policy_keeps_native_cpu_diagnostic_grid(self):
        sample = sample_grid()
        grid = computational_grid(sample, {"settings": {"volume_bin": 2}})
        self.assertEqual(grid["grid_policy"], "native")
        self.assertEqual(grid["volume_shape_zyx"], (5, 3, 5))
        self.assertEqual(grid["spacing_xyz_mm"], (2., 2., 1.8))
        self.assertTrue(physical_support_report(sample, grid["volume_shape_zyx"],
                                                grid["spacing_xyz_mm"])["full_support_preserved"])

    def test_isotropic_policy_does_not_require_native_z_divisible_by_bin(self):
        sample = sample_grid(shape=(11, 6, 10), spacing=(1., 1., .9))
        self.assertEqual(computational_grid(sample, {"volume_bin": 2,
                                                    "grid_policy": "isotropic"})[
            "volume_shape_zyx"], (5, 3, 5))
        with self.assertRaisesRegex(ValueError, "divide"):
            computational_grid(sample, {"volume_bin": 2, "grid_policy": "native"})

    def test_undercoverage_and_unbounded_padding_are_not_full_support(self):
        sample = sample_grid()
        short = physical_support_report(sample, (4, 3, 5), (2., 2., 2.))
        self.assertFalse(short["full_support_preserved"])
        self.assertFalse(short["native_support_covered"])
        oversized = physical_support_report(sample, (7, 3, 5), (2., 2., 2.))
        self.assertTrue(oversized["native_support_covered"])
        self.assertFalse(oversized["full_support_preserved"])

    def test_bad_grid_requests_fail_before_operator_construction(self):
        for settings in ({"grid_policy": "silent-leap-resize"},
                         {"grid_policy": "isotropic", "volume_bin": 3}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                computational_grid(sample_grid(), settings)
        with self.assertRaisesRegex(ValueError, "equal native x/y"):
            computational_grid(sample_grid(spacing=(1., 1.1, .9)), {"grid_policy": "isotropic"})

    def test_integer_extent_roundoff_does_not_add_an_unneeded_slice(self):
        sample = sample_grid(shape=(10, 6, 10), spacing=(.3, .3, .3))
        self.assertEqual(computational_grid(sample, {"volume_bin": 2,
                                                    "grid_policy": "isotropic"})[
            "volume_shape_zyx"], (5, 3, 5))

    def test_native_camera_transform_stays_at_original_full_volume_center(self):
        # Use camera and saved-orientation fixture, without changing its crop origin.
        from clinical.tests.test_geometry import metadata, native_cameras

        meta = metadata()
        meta["crop"]["source_shape_zyx"] = [10, 6, 4]
        meta["geometry_reference_volume_shape_zyx"] = [10, 6, 4]
        meta["spacing_xyz_mm"] = [2., 2., 1.8]
        meta["projection_geometry"]["voxel_spacing_xyz_mm_preorientation"] = [2., 2., 1.8]
        pmat, geometry = native_cameras(meta)
        sample = {"metadata": meta, "projection_matrices": pmat, "geometry": geometry,
                  "projections": np.empty((4, 30, 40), dtype=np.float32),
                  "spacing_xyz_mm": meta["spacing_xyz_mm"]}
        before = copy.deepcopy(meta)
        native = geometry_inputs(sample, {"volume_bin": 2})
        isotropic = geometry_inputs(sample, {"volume_bin": 2, "grid_policy": "isotropic"})
        self.assertEqual(isotropic["volume_shape_zyx"], (5, 3, 2))
        self.assertEqual(isotropic["spacing_xyz_mm"], (4., 4., 4.))
        np.testing.assert_array_equal(native["pixel_pmat"], isotropic["pixel_pmat"])
        np.testing.assert_array_equal(native["adapter"].saved_mm_xyz_to_native,
                                      isotropic["adapter"].saved_mm_xyz_to_native)
        self.assertEqual(sample["metadata"], before)


class PhysicalReferenceSamplingTests(unittest.TestCase):
    def test_anisotropic_reference_matches_world_coordinates_on_odd_isotropic_grid(self):
        sample = sample_grid()
        # Five slices span 10mm about the original 9mm support's center.  The
        # corresponding native z indices are 4.5 + [-4,-2,0,2,4]/.9, independent
        # of the slice bin factor, which is insufficient for z resampling here.
        z = 4.5 + np.arange(-4., 5., 2.) / .9
        zz, yy, xx = np.meshgrid(z, [.5, 2.5, 4.5], [.5, 2.5, 4.5, 6.5, 8.5], indexing="ij")
        reconstructed = (100 * zz + 10 * yy + xx).astype(np.float32)
        result, reference, mask = reference_overlap(
            sample, reconstructed, {"volume_bin": 2, "grid_policy": "isotropic"})
        self.assertEqual(result.shape, (3, 3, 5))
        self.assertTrue(mask.all())
        np.testing.assert_allclose(result, reference, atol=1e-4, rtol=0)
        self.assertAlmostEqual(float(reference[1, 0, 0]), 455.5)

    def test_mismatched_grid_report_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "computational grid"):
            reference_overlap(sample_grid(), np.zeros((4, 3, 5)),
                              {"volume_bin": 2, "grid_policy": "isotropic"})


if __name__ == "__main__":
    unittest.main()
