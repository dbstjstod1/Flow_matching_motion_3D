"""CPU checks for oracle projection, unaligned metrics, and exact call-boundary resume."""

import io
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from clinical.oracle_motion import (FixedViewProjector, raw_motion_metrics,
                                   restore_estimator, state_from_estimator)
from clinical.tests.test_operator import camera_fixture, make_operator
from fm3d.rigid_motion import params_to_Pmot
from scripts.motion_scheme_estimators import SplineSchemeEstimator


def differentiable_projector(image, P, u, v, *, dx, dy, dz):
    """A deterministic dense differentiable camera response, independent of CUDA."""
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    points = torch.stack([uu, vv, .03 * uu * vv, torch.ones_like(uu)], dim=-1)
    weights = P.new_tensor([.013, -.021, .17])
    camera_rows = torch.einsum("bvij,hwj->bvihw", P, points)
    response = (camera_rows * weights[None, None, :, None, None]).sum(2)
    return response * image.mean() * (dx + 2*dy + 3*dz)


class OracleViewAdapterTests(unittest.TestCase):
    def setUp(self):
        native, _, _ = camera_fixture(skew=True)
        # Different per-view offsets make pairing the wrong view's detector
        # homography visible, including when cameras are selected out of order.
        native[:, 0] += np.linspace(-.43, .51, len(native))[:, None] * native[:, 2]
        native[:, 1] += np.linspace(.38, -.29, len(native))[:, None] * native[:, 2]
        self.op = make_operator(pixel_pmat=native)
        self.adapter = FixedViewProjector(self.op, projector=differentiable_projector)
        self.image = torch.linspace(.01, .03, 5*7*7).reshape(5, 7, 7)
        self.theta = torch.tensor([[.1*i, -.05*i, .03*i, .002*i, -.003*i, .001*i]
                                   for i in range(self.op.n_views)], requires_grad=True)

    def reference_all_views(self, theta):
        P = params_to_Pmot(theta, self.op.P_nom)
        dx, dy, dz = self.op.spacing_xyz_mm
        canonical = differentiable_projector(self.image[None, None], P[None],
                                             self.op.u_coords, self.op.v_coords,
                                             dx=dx, dy=dy, dz=dz)[0]
        return self.op.to_native(canonical)

    def test_full_and_unsorted_subset_equal_original_fixed_detector_pipeline(self):
        expected = self.reference_all_views(self.theta)
        torch.testing.assert_close(self.adapter(self.image, self.theta, mask=False), expected)
        selected = torch.tensor([4, 1, 5, 0])
        actual = self.adapter(self.image, self.theta, views=selected, mask=False)
        torch.testing.assert_close(actual, expected[selected])
        # Detector dimensions remain those of the original acquisition.
        self.assertEqual(tuple(actual.shape), (4, *self.op.projection_shape_vu))
        masked = self.adapter(self.image, self.theta, views=selected, mask=True)
        torch.testing.assert_close(masked, expected[selected] * self.adapter.valid_mask[selected])

    def test_subset_gradient_matches_full_pipeline_and_preserves_unselected_views(self):
        selected = torch.tensor([5, 0, 3])
        probe = torch.sin(torch.arange(3*12*16).reshape(3, 12, 16) / 19)
        full = self.reference_all_views(self.theta)
        expected_grad, = torch.autograd.grad((full[selected] * probe).sum(), self.theta)
        selected_projection = self.adapter(self.image, self.theta, views=selected, mask=False)
        actual_grad, = torch.autograd.grad((selected_projection * probe).sum(), self.theta)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=1e-6)
        self.assertEqual(float(actual_grad[[1, 2, 4]].abs().max()), 0.)
        self.assertGreater(float(actual_grad[selected, :3].abs().sum()), 0.)
        self.assertGreater(float(actual_grad[selected, 3:].abs().sum()), 0.)


class OracleResumeTests(unittest.TestCase):
    def test_serialized_resume_matches_two_uninterrupted_200_iteration_calls(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        views = 64
        cfg = SimpleNamespace(n_views=views, du=1.)

        def make_estimator():
            estimator = SplineSchemeEstimator(
                cfg, torch.zeros(views, 3, 4), torch.zeros(1), torch.zeros(1), "cpu",
                scheme="akima_gd", lr=1000., loss="l2", views_per_iter=24, view_seed=7)
            # Only the expensive projector is replaced. The real Akima spline,
            # random view schedule, SGD, LR decay, and refinement loop all run.
            estimator._project = lambda image, theta, selected=None: (
                (theta if selected is None else theta[selected]) * .01)[:, None, :]
            return estimator

        image = torch.ones(2, 2, 2)
        truth = torch.zeros(views, 6)
        phase = torch.arange(views)[:, None]
        truth[:, :3] = .1 * torch.sin(phase / 13 + torch.arange(3))
        truth[:, 3:] = .003 * torch.cos(phase / 17 + torch.arange(3))
        target = truth[:, None, :] * .01
        uninterrupted = make_estimator()
        self.assertEqual(uninterrupted.n_ctrl, 30)
        self.assertIsInstance(uninterrupted._optim, torch.optim.SGD)
        uninterrupted.refine_global(image, target, iters=200)

        # Serialize before advancing: a state dictionary alone can still refer
        # to mutable tensor storage and would not test an actual checkpoint.
        stream = io.BytesIO()
        torch.save(state_from_estimator(uninterrupted), stream)
        uninterrupted.refine_global(image, target, iters=200)

        stream.seek(0)
        resumed = make_estimator()
        restore_estimator(resumed, torch.load(stream, map_location="cpu", weights_only=True))
        self.assertEqual(resumed.calls, 1)
        self.assertEqual(resumed._it, 200)
        self.assertIs(resumed.coefficients, resumed._optim.param_groups[0]["params"][0])
        resumed.refine_global(image, target, iters=200)

        torch.testing.assert_close(resumed.current_params(), uninterrupted.current_params(),
                                   rtol=0, atol=0)
        self.assertTrue(torch.equal(resumed._vgen.get_state(), uninterrupted._vgen.get_state()))
        self.assertGreater(float(resumed.current_params().abs().max()), 0.)
        for estimator in (uninterrupted, resumed):
            self.assertEqual(estimator.calls, 2)
            # A call resets the schedule; this must be 200, not a global 400.
            self.assertEqual(estimator._it, 200)
            self.assertAlmostEqual(estimator._optim.param_groups[0]["lr"],
                                   1000. * .97 ** 199, places=12)
            self.assertIs(estimator.coefficients, estimator._optim.param_groups[0]["params"][0])


class RawMotionMetricTests(unittest.TestCase):
    def test_identical_motion_has_zero_raw_errors(self):
        theta = np.array([[1., -2., 3., .1, -.07, .03],
                          [-1., 0., 2., -.04, .08, -.1]], dtype=np.float64)
        score = raw_motion_metrics(theta, theta.copy())
        np.testing.assert_allclose(score["per_component_rmse_mm_deg"], 0., atol=1e-12)
        self.assertAlmostEqual(score["translation_vector_rmse_mm"], 0.)
        self.assertLess(score["rotation_geodesic_rmse_deg"], 1e-5)

    def test_constant_global_translation_is_not_gauge_removed(self):
        truth = torch.zeros(5, 6, dtype=torch.float64)
        estimate = truth.clone()
        estimate[:, :3] = torch.tensor([1., -2., 2.], dtype=torch.float64)
        score = raw_motion_metrics(estimate, truth)
        np.testing.assert_allclose(score["per_component_rmse_mm_deg"], [1., 2., 2., 0., 0., 0.])
        self.assertAlmostEqual(score["translation_vector_rmse_mm"], 3., places=12)

    def test_known_rotation_is_reported_in_degrees_not_radians(self):
        truth = np.zeros((4, 6))
        estimate = truth.copy()
        estimate[:, 5] = math.pi / 2
        score = raw_motion_metrics(estimate, truth)
        np.testing.assert_allclose(score["per_component_rmse_mm_deg"], [0., 0., 0., 0., 0., 90.])
        self.assertAlmostEqual(score["rotation_axis_angle_vector_rmse_deg"], 90., places=9)
        self.assertAlmostEqual(score["rotation_geodesic_rmse_deg"], 90., places=9)

    def test_noncommuting_rotations_use_actual_so3_distance(self):
        # Rx(90) versus Ry(90) differ by 120deg on SO(3), while the difference
        # between their axis-angle coordinate vectors has norm sqrt(2)*90deg.
        truth, estimate = np.zeros((3, 6)), np.zeros((3, 6))
        truth[:, 4] = math.pi / 2
        estimate[:, 3] = math.pi / 2
        score = raw_motion_metrics(estimate, truth)
        self.assertAlmostEqual(score["rotation_geodesic_rmse_deg"], 120., places=9)
        self.assertAlmostEqual(score["rotation_axis_angle_vector_rmse_deg"], math.sqrt(2)*90, places=9)


if __name__ == "__main__":
    unittest.main()
