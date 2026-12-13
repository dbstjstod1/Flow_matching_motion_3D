"""Ray identities, detector sampling, and parity with the existing CPU FDK gate."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from clinical.operator import ClinicalOperator, rectify_camera


def camera_fixture(views=6, nv=12, nu=16, pitch=1.0, skew=False):
    from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
    cfg = ConeBeam3DConfig(SOD=40, SDD=65, det_nu=nu, det_nv=nv,
                           det_pixel_mm=pitch, det_bin=1, n_views=views)
    p = build_conebeam_orbit(cfg, dtype=torch.float64).numpy()
    h = np.array([[1 / pitch, 0, (nu - 1) / 2],
                  [0, 1 / pitch, (nv - 1) / 2], [0, 0, 1.]])
    if skew:
        h = np.array([[1., .07, .2], [.03, 1.02, -.15], [.0004, .0002, 1.]]) @ h
    return h @ p, p, cfg


def make_operator(skew=False, **kwargs):
    native, _, _ = camera_fixture(skew=skew)
    args = dict(pixel_pmat=native, projection_shape_vu=(12, 16),
                volume_shape_zyx=(5, 7, 7), spacing_xyz_mm=(1, 1, 1),
                sod_mm=40, sdd_mm=65, detector_pitch_uv_mm=(1, 1),
                backend="torch_reference", device="cpu", view_chunk=2)
    args.update(kwargs)
    return ClinicalOperator(**args)


class OperatorTest(unittest.TestCase):
    def test_full_camera_factorization_and_motion(self):
        native, _, _ = camera_fixture(skew=True)
        rect = rectify_camera(native, (12, 16), sdd_mm=65, pitch_uv_mm=(1, 1))
        np.testing.assert_allclose(rect.native_from_canonical @ rect.canonical_pmat,
                                   native, rtol=1e-12, atol=1e-11)
        # Independent world landmarks after a known rigid motion.
        theta = .13
        t = np.array([[math.cos(theta), -math.sin(theta), 0, 2.],
                      [math.sin(theta), math.cos(theta), 0, -1.],
                      [0, 0, 1., .5], [0, 0, 0, 1.]])
        xyz = np.random.default_rng(3).uniform(-3, 3, size=(4, 17))
        xyz[3] = 1
        expected = native @ t @ xyz
        actual = rect.native_from_canonical @ rect.canonical_pmat @ t @ xyz
        np.testing.assert_allclose(actual[:, :2] / actual[:, 2:3],
                                   expected[:, :2] / expected[:, 2:3], atol=1e-12)

    def test_orthogonal_camera_and_scale_invariance(self):
        native, _, _ = camera_fixture(skew=True)
        a = rectify_camera(native, (12, 16), sdd_mm=65, pitch_uv_mm=(1, 1))
        b = rectify_camera(-3.7 * native, (12, 16), sdd_mm=65, pitch_uv_mm=(1, 1))
        np.testing.assert_allclose(a.canonical_pmat, b.canonical_pmat, atol=1e-10)
        axes = a.canonical_pmat[:, :, :3] / np.array([65, 65, 1])[None, :, None]
        np.testing.assert_allclose(axes @ axes.transpose(0, 2, 1),
                                   np.broadcast_to(np.eye(3), (len(native), 3, 3)), atol=1e-12)

    def test_identity_sampling_and_coverage(self):
        op = make_operator()
        self.assertEqual(op.rectification.shape_vu, (12, 16))
        y = torch.randn(op.projection_shape, generator=torch.Generator().manual_seed(1))
        torch.testing.assert_close(op.to_native(y), y, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(op.to_canonical(y), y, atol=3e-6, rtol=1e-5)
        self.assertTrue(op.valid_projection_mask.all())
        self.assertTrue(op.rectification_valid_mask.all())

    def test_forward_detector_resampling_transpose_inner_product(self):
        op = make_operator(skew=True)
        gen = torch.Generator().manual_seed(5)
        x = torch.randn((op.n_views, *op.rectification.shape_vu), generator=gen)
        y = torch.randn(op.projection_shape, generator=gen)
        left = (op.to_native(x) * y).sum()
        right = (x * op.transpose_to_native(y)).sum()
        torch.testing.assert_close(left, right, atol=3e-5, rtol=2e-6)
        self.assertFalse(op.rectification_valid_mask.all())

    def test_calibrated_fractional_offset_preserves_half_fan_padding_lattice(self):
        native, _, _ = camera_fixture()
        native[:, 0] -= 2.37 * native[:, 2]
        op = make_operator(pixel_pmat=native)
        u_lo, u_hi = float(op.u_coords[0]), float(op.u_coords[-1])
        width = 2 * math.ceil(max(abs(u_lo), abs(u_hi)) / op.cfg.du)
        symmetric_first = -(width - 1) * op.cfg.du / 2
        insertion = (u_lo - symmetric_first) / op.cfg.du
        self.assertAlmostEqual(insertion, round(insertion), places=7)
        self.assertTrue(op.cfg.is_half_fan)
        # The original calibration remains in H; snapping the computational
        # detector must not round away the 0.37-pixel physical detector offset.
        np.testing.assert_allclose(op.rectification.native_from_canonical @
                                   op.rectification.canonical_pmat, native, atol=1e-10)

    def test_fdk_matches_existing_reference_for_nominal_camera(self):
        from fm3d.projector_3d import fdk_conebeam_3d_batched
        op = make_operator()
        _, canonical, cfg = camera_fixture()
        y = torch.randn(op.projection_shape, generator=torch.Generator().manual_seed(8))
        actual = op.fdk(y)
        expected = fdk_conebeam_3d_batched(y[None], torch.tensor(canonical).float()[None],
                                         op.u_coords, op.v_coords, cfg, D=5, H=7, W=7,
                                         dx=1, dy=1, dz=1, trunc_pad=0, _torch_ref=True)[0]
        torch.testing.assert_close(actual, expected, atol=5e-7, rtol=2e-5)

    def test_reference_roundtrip_is_finite_and_explicitly_diagnostic(self):
        op = make_operator(reference_samples=48)
        z, y, x = torch.meshgrid(torch.arange(5) - 2, torch.arange(7) - 3,
                                 torch.arange(7) - 3, indexing="ij")
        volume = ((x*x + y*y + z*z) <= 5).float() * .02
        projection = op.project(volume)
        reconstructed = op.fdk(projection)
        self.assertGreater(float(projection.max()), 0)
        self.assertTrue(torch.isfinite(reconstructed).all())
        self.assertFalse(op.describe()["production_backend"])
        self.assertFalse(op.supports_geometry_grad)
        with self.assertRaisesRegex(RuntimeError, "LEAP VD"):
            op.adjoint(projection)

    def test_absolute_mu_on_independent_analytic_sphere_projection(self):
        # Analytic line/sphere intersection is independent of both projector
        # implementations. No regression or fitted gain may fix a wrong scale.
        p, _, _ = camera_fixture(views=72, nv=40, nu=40)
        op = make_operator(pixel_pmat=p, projection_shape_vu=(40, 40),
                           volume_shape_zyx=(20, 20, 20), view_chunk=6)
        vv, uu = np.meshgrid(np.arange(40), np.arange(40), indexing="ij")
        q = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
        source = -np.linalg.solve(p[:, :, :3], p[:, :, 3:4])[..., 0]
        ray = np.einsum("vij,hwj->vhwi", np.linalg.inv(p[:, :, :3]), q)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        closest_sq = (source * source).sum(-1)[:, None, None] - (ray * source[:, None, None]).sum(-1) ** 2
        projection = (.04 * np.sqrt(np.maximum(0, 7**2 - closest_sq))).astype(np.float32)
        actual = op.fdk(projection).numpy()
        zz, yy, xx = np.meshgrid(*([np.arange(20) - 9.5] * 3), indexing="ij")
        core = (xx*xx + yy*yy + zz*zz) < 4**2
        rel_rmse = float(np.sqrt(np.mean((actual[core] - .02)**2)) / .02)
        self.assertLess(rel_rmse, .04)

    def test_rejects_unsupported_geometry_and_bad_data(self):
        with self.assertRaisesRegex(NotImplementedError, "Parker"):
            make_operator(angular_range_deg=240)
        with self.assertRaisesRegex(ValueError, "square"):
            make_operator(spacing_xyz_mm=(1, 2, 1))
        op = make_operator()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            op.fdk(torch.full(op.projection_shape, float("nan")))
        native, _, _ = camera_fixture()
        native[:, 0] = native[:, 1]
        with self.assertRaisesRegex(ValueError, "singular"):
            rectify_camera(native, (12, 16), sdd_mm=65, pitch_uv_mm=(1, 1))

    def test_leap_never_silently_falls_back_to_cpu(self):
        with self.assertRaisesRegex(RuntimeError, "working CUDA"):
            make_operator(backend="leap", device="cpu")

    def test_leap_rejects_anisotropic_grid_before_silent_native_coercion(self):
        # LEAP's tilted-camera setup otherwise silently replaces dz by dx.
        # Reject before allocating on the advertised GPU or changing geometry.
        with patch("torch.cuda.is_available", return_value=True):
            with self.assertRaisesRegex(ValueError, "isotropic voxels"):
                make_operator(backend="leap", device="cuda", spacing_xyz_mm=(.4, .4, .38))


if __name__ == "__main__":
    unittest.main()
