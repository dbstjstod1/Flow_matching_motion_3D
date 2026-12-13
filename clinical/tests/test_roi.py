"""Physical ROI coordinates, bridge linearity, and inference support contract."""

import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from clinical.infer import prior_step_full_volume
from clinical.roi import ClinicalROI, mask_payload_sha256, validate_prior_domain


def small_roi(*, same_grid=False):
    mask = np.ones((5, 8, 8), dtype=np.uint8)
    mask[:, 0] = 0
    mask[2, 3, 4] = 0
    return ClinicalROI((8, 8, 8), (1, 1, 1), (0, 5), mask,
                       (8 if same_grid else 9, 8, 8), (1, 1, 1))


class ClinicalROITests(unittest.TestCase):
    def test_physical_center_sampling_not_shape_resize(self):
        roi = small_roi()
        z, y, x = torch.meshgrid(torch.arange(9, dtype=torch.float64) - 4,
                                 torch.arange(8, dtype=torch.float64) - 3.5,
                                 torch.arange(8, dtype=torch.float64) - 3.5, indexing="ij")
        full = z + 2 * y + 3 * x
        nz = torch.arange(5, dtype=torch.float64)[:, None, None] - 3.5
        expected = (nz + 2 * y[:5] + 3 * x[:5]) * roi.mask
        torch.testing.assert_close(roi.extract(full), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(roi._extract_coordinates[0], np.arange(5) + .5)

    def test_fixed_transform_commutes_with_bridge_derivative(self):
        roi = small_roi()
        rng = torch.Generator().manual_seed(4)
        x = torch.randn(9, 8, 8, generator=rng, dtype=torch.float64)
        v = torch.randn(9, 8, 8, generator=rng, dtype=torch.float64)
        epsilon = 1e-4
        finite_difference = (roi.extract(x + epsilon * v) - roi.extract(x - epsilon * v)) / (2 * epsilon)
        torch.testing.assert_close(finite_difference, roi.extract(v), rtol=1e-9, atol=5e-12)

    def test_anisotropic_native_centers_and_offset_crop_match_independent_scipy(self):
        from scipy.ndimage import map_coordinates
        native_shape, native_pitch = (8, 7, 6), (.98, 1.1, .8)  # zyx
        operator_shape, pitch = (8, 8, 5), .99
        mask = np.ones((5, 7, 6), dtype=np.uint8)
        mask[1, 2:4, 3] = 0
        roi = ClinicalROI(native_shape, native_pitch[::-1], (2, 7), mask,
                          operator_shape, (pitch,) * 3)
        rng = np.random.default_rng(22)
        source = rng.normal(size=operator_shape)
        coords = [((np.arange(mask.shape[a]) + (2 if a == 0 else 0)
                    - (native_shape[a] - 1) / 2) * native_pitch[a] / pitch
                   + (operator_shape[a] - 1) / 2) for a in range(3)]
        grid = np.asarray(np.meshgrid(*coords, indexing="ij"))
        reference = map_coordinates(source, grid, order=1, mode="grid-constant", cval=0, prefilter=False) * mask
        np.testing.assert_allclose(roi.extract(torch.from_numpy(source)).numpy(), reference, rtol=0, atol=1e-14)
        delta = rng.normal(size=mask.shape) * mask
        reverse = [((np.arange(operator_shape[a]) - (operator_shape[a] - 1) / 2) * pitch
                    / native_pitch[a] + (native_shape[a] - 1) / 2 - (2 if a == 0 else 0))
                   for a in range(3)]
        reverse_grid = np.asarray(np.meshgrid(*reverse, indexing="ij"))
        support = map_coordinates(mask, reverse_grid, order=0, mode="grid-constant", cval=0, prefilter=False)
        reverse_reference = map_coordinates(delta, reverse_grid, order=1, mode="grid-constant", cval=0,
                                            prefilter=False) * support
        np.testing.assert_allclose(roi.lift_delta(torch.from_numpy(delta)).numpy(), reverse_reference,
                                   rtol=0, atol=1e-14)

    def test_same_grid_extract_and_lift_do_not_shift_crop(self):
        roi = small_roi(same_grid=True)
        full = torch.arange(8 * 8 * 8, dtype=torch.float32).reshape(8, 8, 8)
        cropped = roi.extract(full)
        torch.testing.assert_close(cropped, full[:5] * roi.mask, rtol=0, atol=0)
        lifted = roi.lift_delta(cropped)
        torch.testing.assert_close(lifted[:5], cropped, rtol=0, atol=0)
        self.assertEqual(float(lifted[5:].abs().sum()), 0)

    def test_reverse_interpolation_hard_fov_and_cell_edge_support(self):
        roi = small_roi()
        full = roi.lift_delta(torch.ones(5, 8, 8))
        support = roi.full_support_mask()
        self.assertEqual(float(full[~support].abs().sum()), 0)
        self.assertFalse(support[5:].any())  # physical z=+1 has native ROI index4.5, excluded edge
        self.assertFalse(support[:, 0].any())
        self.assertFalse(support[2, 3, 4])  # nearest native cell2 is the FOV hole
        self.assertAlmostEqual(float(full[0, 1, 1]), .5)  # native index-.5 is left cell edge
        self.assertEqual(float(full[1:5, 1, 1].min()), 1)

    def test_inference_changes_only_supported_delta_not_full_anatomy(self):
        roi = small_roi()
        full = torch.randn(9, 8, 8)
        original = full.clone()
        with patch("clinical.infer.prior_step", side_effect=lambda model, cfg, x, t, dt, **kwargs: x + 2):
            updated = prior_step_full_volume(None, None, full, .2, .1, roi=roi)
        torch.testing.assert_close(full, original, rtol=0, atol=0)
        support = roi.full_support_mask()
        torch.testing.assert_close(updated[~support], original[~support], rtol=0, atol=0)
        torch.testing.assert_close(updated, original + roi.lift_delta(torch.full((5, 8, 8), 2.)), rtol=1e-6, atol=1e-6)

    def test_prior_contract_rejects_mask_changes_and_wrong_crop(self):
        roi = small_roi()
        validate_prior_domain(roi.prior_domain, roi.mask)
        self.assertEqual(mask_payload_sha256(roi.mask), mask_payload_sha256(roi.mask.numpy().astype(np.uint8)))
        altered = roi.mask.clone()
        altered[1, 2, 3] = False
        with self.assertRaisesRegex(ValueError, "mask shape/hash"):
            validate_prior_domain(roi.prior_domain, altered)
        domain = copy.deepcopy(roi.prior_domain)
        domain["saved_z_half_open"] = [1, 6]
        with self.assertRaisesRegex(ValueError, "differs"):
            roi.require_prior_domains([domain])
        domain["saved_z_half_open"] = [0, 9]
        with self.assertRaisesRegex(ValueError, "shape/crop"):
            validate_prior_domain(domain, roi.mask)

    def test_full_support_required_and_input_shapes_checked(self):
        with self.assertRaisesRegex(ValueError, "does not cover"):
            ClinicalROI((8, 8, 8), (1, 1, 1), (0, 5), np.ones((5, 8, 8)), (7, 8, 8), (1, 1, 1))
        roi = small_roi()
        with self.assertRaises(ValueError):
            roi.extract(torch.ones(5, 8, 8))
        with self.assertRaises(ValueError):
            roi.lift_delta(torch.ones(9, 8, 8))

    def test_native_top320_does_not_silently_upsample_a_reduced_operator(self):
        sample = {"metadata": {"crop": {"source_shape_zyx": [512, 512, 512],
                                        "source_saved_z_start": 0,
                                        "source_saved_z_stop_exclusive": 320},
                               "spacing_xyz_mm": [.39111328125, .39111328125, .38330078125]}}
        op = SimpleNamespace(volume_shape_zyx=(251, 256, 256),
                             spacing_xyz_mm=(.7822265625,) * 3)
        with self.assertRaisesRegex(ValueError, "full-resolution isotropic"):
            ClinicalROI.from_sample(sample, op)


def lowpass_roi(sigma=0.7, *, same_grid=False):
    mask = np.ones((5, 8, 8), dtype=np.uint8)
    mask[:, 0] = 0
    mask[2, 3, 4] = 0
    return ClinicalROI((8, 8, 8), (1, 1, 1), (0, 5), mask,
                       (8 if same_grid else 9, 8, 8), (1, 1, 1), lowpass_sigma_mm=sigma)


class ClinicalROILowpassTests(unittest.TestCase):
    def test_sigma_zero_is_the_unchanged_contract(self):
        self.assertEqual(lowpass_roi(0.).prior_domain, small_roi().prior_domain)
        self.assertNotIn("lowpass_sigma_mm", small_roi().prior_domain)

    def test_lowpass_matches_scipy_gaussian_after_mask_and_is_remasked(self):
        from scipy.ndimage import gaussian_filter
        roi = lowpass_roi(0.7, same_grid=True)
        rng = torch.Generator().manual_seed(9)
        full = torch.randn(8, 8, 8, generator=rng, dtype=torch.float64)
        masked = (full[:5] * roi.mask).numpy()
        reference = gaussian_filter(masked, sigma=0.7, mode="constant", cval=0., truncate=4.0) * roi.mask.numpy()
        np.testing.assert_allclose(roi.extract(full).numpy(), reference, rtol=0, atol=1e-12)
        self.assertEqual(float(roi.extract(full)[~roi.mask].abs().sum()), 0.)

    def test_lowpass_is_linear_so_value_and_tangent_transform_identically(self):
        roi = lowpass_roi(0.9)
        rng = torch.Generator().manual_seed(5)
        x = torch.randn(9, 8, 8, generator=rng, dtype=torch.float64)
        v = torch.randn(9, 8, 8, generator=rng, dtype=torch.float64)
        epsilon = 1e-4
        finite_difference = (roi.extract(x + epsilon * v) - roi.extract(x - epsilon * v)) / (2 * epsilon)
        torch.testing.assert_close(finite_difference, roi.extract(v), rtol=1e-9, atol=5e-12)

    def test_lowpass_contract_fields_and_validation(self):
        roi = lowpass_roi(0.6)
        domain = roi.prior_domain
        self.assertEqual(domain["policy"], "native_fov_saved_z_crop_lowpass")
        self.assertEqual(domain["lowpass_sigma_mm"], 0.6)
        validate_prior_domain(domain, roi.mask)
        with self.assertRaisesRegex(ValueError, "differs"):
            small_roi().require_prior_domains([domain])
        with self.assertRaisesRegex(ValueError, "differs"):
            roi.require_prior_domains([lowpass_roi(0.8).prior_domain])
        bad = copy.deepcopy(domain)
        bad["lowpass_sigma_mm"] = 0.
        with self.assertRaisesRegex(ValueError, "positive finite"):
            validate_prior_domain(bad, roi.mask)
        legacy = copy.deepcopy(small_roi().prior_domain)
        legacy["lowpass_sigma_mm"] = 0.6
        with self.assertRaisesRegex(ValueError, "only defined"):
            validate_prior_domain(legacy, roi.mask)
        with self.assertRaises(ValueError):
            lowpass_roi(-0.1)

    def test_from_sample_for_domain_rebuilds_policy_and_sigma(self):
        sample = {"metadata": {"crop": {"source_shape_zyx": [512, 512, 512],
                                        "source_saved_z_start": 0,
                                        "source_saved_z_stop_exclusive": 320},
                               "spacing_xyz_mm": [.39111328125, .39111328125, .38330078125]},
                  "fov_mask": np.ones((320, 512, 512), dtype=np.uint8)}
        op = SimpleNamespace(volume_shape_zyx=(502, 512, 512), spacing_xyz_mm=(.39111328125,) * 3)
        plain = ClinicalROI.from_sample(sample, op)
        rebuilt = ClinicalROI.from_sample_for_domain(sample, op, plain.prior_domain)
        self.assertEqual(rebuilt.prior_domain, plain.prior_domain)
        low = ClinicalROI.from_sample(sample, op, lowpass_sigma_mm=0.6)
        rebuilt = ClinicalROI.from_sample_for_domain(sample, op, low.prior_domain)
        self.assertEqual(rebuilt.prior_domain, low.prior_domain)
        self.assertEqual(rebuilt.lowpass_sigma_mm, 0.6)
        np.testing.assert_allclose(rebuilt._lowpass_sigma_voxels, [0.6 / .38330078125, 0.6 / .39111328125, 0.6 / .39111328125])
        with self.assertRaisesRegex(ValueError, "no supported"):
            ClinicalROI.from_sample_for_domain(sample, op, {"policy": "other"})

    def test_network_state_applies_lowpass_once_per_prior_delta(self):
        from clinical.infer import NetworkDomainState
        roi = lowpass_roi(0.8, same_grid=True)
        rng = torch.Generator().manual_seed(11)
        full = torch.randn(8, 8, 8, generator=rng, dtype=torch.float64)
        delta = torch.randn(5, 8, 8, generator=rng, dtype=torch.float64) * roi.mask
        state = NetworkDomainState(roi, full)
        torch.testing.assert_close(state.network, roi.extract(full), rtol=0, atol=0)
        with patch("clinical.infer.prior_step", side_effect=lambda model, cfg, x, t, dt, **kwargs: x + delta):
            lifted = state.prior(None, None, full, .2, .1)
        # The network-domain state advanced by the network delta itself, not by a re-filtered lift.
        torch.testing.assert_close(state.network, roi.extract(full) + delta, rtol=0, atol=0)
        torch.testing.assert_close(lifted, full + roi.lift_delta(delta), rtol=1e-12, atol=1e-12)
        self.assertFalse(torch.allclose(roi.extract(lifted), state.network))
        correction = torch.randn(8, 8, 8, generator=rng, dtype=torch.float64)
        state.external_update(lifted, lifted + correction)
        torch.testing.assert_close(state.network, roi.extract(full) + delta + roi.extract(correction),
                                   rtol=1e-12, atol=1e-12)
        with patch("clinical.infer.prior_step", side_effect=lambda model, cfg, x, t, dt, **kwargs: x + 2):
            one_shot = prior_step_full_volume(None, None, full, .2, .1, roi=roi)
        torch.testing.assert_close(one_shot, full + roi.lift_delta(torch.full((5, 8, 8), 2.) * 1.), rtol=1e-6, atol=1e-6)


class ClinicalROIOperatorGridTests(unittest.TestCase):
    def sample(self):
        mask = np.zeros((320, 512, 512), dtype=bool)
        mask[:, 100:400, 120:390] = True          # a box FOV inside the saved slab
        return {"metadata": {"crop": {"source_shape_zyx": [512, 512, 512],
                                      "source_saved_z_start": 0, "source_saved_z_stop_exclusive": 320},
                             "spacing_xyz_mm": [.39111328125, .39111328125, .38330078125]},
                "fov_mask": mask}

    def test_operator_grid_roi_matches_binned_gate_grid_and_saved_slab(self):
        op = SimpleNamespace(volume_shape_zyx=(251, 256, 256), spacing_xyz_mm=(.7822265625,) * 3)
        roi = ClinicalROI.from_sample_operator_grid(self.sample(), op)
        self.assertEqual(roi.prior_domain["policy"], "operator_grid_fov_saved_z_crop")
        depth = roi.mask.shape[0]
        self.assertEqual(roi.prior_domain["native_volume_shape_zyx"], [depth, 256, 256])
        self.assertEqual(roi.prior_domain["spacing_xyz_mm"], [.7822265625] * 3)
        self.assertEqual(roi.crop, (0, depth))
        z0 = roi.operator_z_origin
        z1 = z0 + depth
        # Physical centre of the saved slab in the native grid vs the operator slices kept.
        native_dz, op_dz = .38330078125, .7822265625
        slab_lo = (0 - 255.5) * native_dz
        slab_hi = (319 - 255.5) * native_dz
        kept = [(j - 125.) * op_dz for j in range(z0, z1)]
        self.assertTrue(all(slab_lo - native_dz / 2 <= z <= slab_hi + native_dz / 2 for z in kept))
        self.assertFalse(slab_lo - native_dz / 2 <= (z1 - 125.) * op_dz <= slab_hi + native_dz / 2)
        self.assertEqual(tuple(roi.mask.shape), (z1 - z0, 256, 256))
        # The box FOV maps to the same physical box on the binned grid (nearest centre).
        self.assertTrue(roi.mask[:, 55:195, 65:190].all())
        self.assertFalse(roi.mask[:, :45].any())
        self.assertFalse(roi.mask[:, :, 200:].any())
        validate_prior_domain(roi.prior_domain, roi.mask, {"volume_shape_zyx": [251, 256, 256],
                                                            "spacing_xyz_mm": [.7822265625] * 3})
        full = torch.randn(251, 256, 256, dtype=torch.float64)
        extracted = roi.extract(full)
        torch.testing.assert_close(extracted, full[z0:z1] * roi.mask, rtol=0, atol=0)
        rebuilt = ClinicalROI.from_sample_for_domain(self.sample(), op, roi.prior_domain)
        self.assertEqual(rebuilt.prior_domain, roi.prior_domain)
        with self.assertRaisesRegex(ValueError, "without a low-pass"):
            ClinicalROI((z1 - z0, 256, 256), (.7822265625,) * 3, (0, z1 - z0), roi.mask.numpy(),
                        (251, 256, 256), (.7822265625,) * 3, lowpass_sigma_mm=.6, grid_domain=True, operator_z_origin=z0)

    def test_operator_grid_zero_padding_below_slab_to_256(self):
        op = SimpleNamespace(volume_shape_zyx=(251, 256, 256), spacing_xyz_mm=(.7822265625,) * 3)
        slab = ClinicalROI.from_sample_operator_grid(self.sample(), op)
        roi = ClinicalROI.from_sample_operator_grid(self.sample(), op, pad_z_to=256)
        depth = slab.mask.shape[0]
        self.assertEqual(tuple(roi.mask.shape), (256, 256, 256))
        self.assertEqual(roi.prior_domain["volume_shape_zyx"], [256, 256, 256])
        self.assertTrue(roi.prior_domain["zero_padded_beyond_operator"])
        self.assertEqual(roi.prior_domain["operator_z_origin"], slab.prior_domain["operator_z_origin"])
        torch.testing.assert_close(roi.mask[:depth], slab.mask, rtol=0, atol=0)
        self.assertFalse(roi.mask[depth:].any())
        full = torch.randn(251, 256, 256, dtype=torch.float64)
        extracted = roi.extract(full)
        torch.testing.assert_close(extracted[:depth], slab.extract(full), rtol=0, atol=0)
        self.assertEqual(float(extracted[depth:].abs().sum()), 0.)   # superior crop kept, inferior zero-padded
        delta = torch.randn(256, 256, 256, dtype=torch.float64)
        lifted = roi.lift_delta(delta)
        self.assertEqual(tuple(lifted.shape), (251, 256, 256))
        z0 = roi.operator_z_origin
        torch.testing.assert_close(lifted[z0:z0 + depth], (delta * roi.mask)[:depth], rtol=0, atol=0)
        self.assertEqual(float(lifted[z0 + depth:].abs().sum()), 0.)
        validate_prior_domain(roi.prior_domain, roi.mask, {"volume_shape_zyx": [251, 256, 256],
                                                            "spacing_xyz_mm": [.7822265625] * 3})
        rebuilt = ClinicalROI.from_sample_for_domain(self.sample(), op, roi.prior_domain)
        self.assertEqual(rebuilt.prior_domain, roi.prior_domain)
        with self.assertRaisesRegex(ValueError, "pad_z_to"):
            ClinicalROI.from_sample_operator_grid(self.sample(), op, pad_z_to=depth - 1)

    def test_operator_grid_extended_slab_centred(self):
        op = SimpleNamespace(volume_shape_zyx=(251, 256, 256), spacing_xyz_mm=(.7822265625,) * 3)
        slab = ClinicalROI.from_sample_operator_grid(self.sample(), op)
        depth0 = slab.mask.shape[0]; z0 = slab.operator_z_origin
        roi = ClinicalROI.from_sample_operator_grid(self.sample(), op, pad_z_to=256, extra_slices=32, center_z=True)
        self.assertEqual(roi.prior_domain["policy"], "operator_grid_fov_slab_ext_zcentred")
        extra = roi.prior_domain["grid_extra_slices"]; zoff = roi.prior_domain["network_z_offset"]
        self.assertEqual(extra, min(32, 251 - (z0 + depth0)))
        self.assertEqual(zoff, (256 - depth0 - extra) // 2)
        self.assertEqual(tuple(roi.mask.shape), (256, 256, 256))
        self.assertFalse(roi.mask[:zoff].any()); self.assertFalse(roi.mask[zoff + depth0 + extra:].any())
        torch.testing.assert_close(roi.mask[zoff:zoff + depth0], slab.mask, rtol=0, atol=0)
        cyl = roi.mask[zoff + depth0]
        self.assertTrue(cyl[128, 128]); self.assertFalse(cyl[0, 0]); self.assertTrue((roi.mask[zoff + depth0:zoff + depth0 + extra] == cyl).all())
        self.assertAlmostEqual(float(cyl.float().mean()), float(slab.mask[-1].float().mean()), delta=0.01)
        full = torch.randn(251, 256, 256, dtype=torch.float64)
        extracted = roi.extract(full)
        torch.testing.assert_close(extracted[zoff:zoff + depth0 + extra], full[z0:z0 + depth0 + extra] * roi.mask[zoff:zoff + depth0 + extra], rtol=0, atol=0)
        self.assertEqual(float(extracted[:zoff].abs().sum()), 0.); self.assertEqual(float(extracted[zoff + depth0 + extra:].abs().sum()), 0.)
        delta = torch.randn(256, 256, 256, dtype=torch.float64)
        lifted = roi.lift_delta(delta)
        torch.testing.assert_close(lifted[z0:z0 + depth0 + extra], (delta * roi.mask)[zoff:zoff + depth0 + extra], rtol=0, atol=0)
        self.assertEqual(float(lifted[z0 + depth0 + extra:].abs().sum()), 0.); self.assertEqual(float(lifted[:z0].abs().sum()), 0.)
        validate_prior_domain(roi.prior_domain, roi.mask, {"volume_shape_zyx": [251, 256, 256], "spacing_xyz_mm": [.7822265625] * 3})
        rebuilt = ClinicalROI.from_sample_for_domain(self.sample(), op, roi.prior_domain)
        self.assertEqual(rebuilt.prior_domain, roi.prior_domain)
        plain = ClinicalROI.from_sample_operator_grid(self.sample(), op, pad_z_to=256)
        self.assertEqual(plain.prior_domain["policy"], "operator_grid_fov_saved_z_crop")   # unchanged default
        with self.assertRaisesRegex(ValueError, "center_z"):
            ClinicalROI.from_sample_operator_grid(self.sample(), op, extra_slices=32, center_z=True)


if __name__ == "__main__":
    unittest.main()
