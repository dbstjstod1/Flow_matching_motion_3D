"""CPU checks for five-step rigid endpoint guidance."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fm3d.endpoint_guidance import reconstruct_rigid_endpoints, run_endpoint_guidance
from fm3d.geometry_3d import ConeBeam3DConfig, detector_coords_3d
from fm3d.motion_estimation import NetMotionEstimator, _BaseEstimator
from scripts.motion_scheme_estimators import SplineSchemeEstimator


def synthetic_scan():
    cfg = ConeBeam3DConfig(det_nu=8, det_nv=8, n_views=32)
    u, v = detector_coords_3d(cfg, device="cpu")
    volume = torch.zeros(4, 4, 4)
    y = torch.arange(cfg.n_views * cfg.nv * cfg.nu).float().reshape(-1, cfg.nv, cfg.nu)
    gen = SimpleNamespace(cfg=cfg, shape=volume.shape, dx=1., dy=1., dz=1., u_coords=u,
                          v_coords=v, P_nom=torch.eye(3, 4).repeat(cfg.n_views, 1, 1),
                          fdk=lambda *_: volume[None], to_net=torch.clone, from_net=torch.clone)
    checkpoint = {"args": dict(dataset="cq500", bridge="linear", views=cfg.n_views,
                               shape=gen.shape, base=8, patch=4),
                  "ema": {"in_conv.weight": torch.zeros(8, 1, 3, 3, 3)}}
    return gen, y, checkpoint


class EndpointGuidanceTests(TestCase):
    def test_tail_learning_rate_and_observer_follow_completed_rounds(self):
        gen, y, checkpoint = synthetic_scan()
        rates, snapshots = [], []
        optimizer = SimpleNamespace(param_groups=[{"lr": .003}])
        def fit(*args, **kwargs):
            rates.append(optimizer.param_groups[0]["lr"])
            return 0.
        estimator = SimpleNamespace(refine_global=fit, current_params=lambda: torch.zeros(32, 6),
                                    _opt=lambda: optimizer)
        with (
            patch("fm3d.endpoint_guidance.UNet3D"),
            patch("fm3d.endpoint_guidance.make_estimator", return_value=estimator),
            patch("fm3d.endpoint_guidance.predict_x1_patched", side_effect=lambda model, x, t, **kw: x),
            patch("fm3d.endpoint_guidance.RigidEndpointADMM", return_value=lambda x, theta: x + 1),
        ):
            reconstruct_rigid_endpoints(gen, y, checkpoint, refinement_rounds=7, refinement_lr_halflife=1.,
                                        on_refinement=lambda n,x,p,h: snapshots.append((n,len(p),len(h))))
        self.assertEqual(rates, [.003] * 10 + [.0015, .00075])
        self.assertEqual(snapshots, [(n, 5, n) for n in range(8)])

    def test_estimator_configuration_and_state_across_the_grid_switch(self):
        gen, y, checkpoint = synthetic_scan()
        coarse_y = torch.nn.functional.avg_pool2d(y[None], 2)[0]
        cases = [({}, NetMotionEstimator), ({"estimator": "akima"}, SplineSchemeEstimator)]
        for options, expected_class in cases:
            fits = []

            def refine(est, image, observations, iters):
                scale = 2 if len(fits) < 3 else 1
                self.assertIsInstance(est, expected_class)
                self.assertEqual((est.cfg.det_bin, est.dx, est.dy, est.dz), (scale,) * 4)
                self.assertEqual((len(est.v), len(est.u)), tuple(observations.shape[-2:]))
                self.assertEqual(image.shape, (4 // scale,) * 3)
                torch.testing.assert_close(observations, coarse_y if scale == 2 else y)
                self.assertEqual((est.loss_kind, est.views_per_iter, iters), ("l2", 24, 200))
                fits.append((est, est._opt()))
                return 0.

            with (
                self.subTest(options=options),
                patch("fm3d.motion_net.HAVE_TCNN", False),
                patch("fm3d.endpoint_guidance.UNet3D"),
                patch("fm3d.endpoint_guidance.predict_x1_patched", side_effect=lambda model, x, t, **kw: x),
                patch("fm3d.endpoint_guidance.RigidEndpointADMM", return_value=lambda x, pose: x),
                patch.object(_BaseEstimator, "refine_global", refine),
            ):
                reconstruct_rigid_endpoints(gen, y, checkpoint, **options)
                self.assertEqual(len(fits), 5)
                self.assertTrue(all(est is fits[0][0] and opt is fits[0][1] for est, opt in fits))
                est, optimizer = fits[0]
                if expected_class is NetMotionEstimator:
                    self.assertIsInstance(optimizer, torch.optim.Adam)
                    self.assertEqual(optimizer.param_groups[0]["lr"], .003)
                    encoding = est.net.enc
                    self.assertEqual((encoding.n_levels, encoding.base_res, encoding.scale), (16, 16, 1.5))
                else:
                    self.assertIsInstance(optimizer, torch.optim.SGD)
                    self.assertEqual((est.scheme, est.n_ctrl, est.lr0), ("akima_gd", 30, 1000.))

    def test_post_fm_rounds_reuse_the_corrected_image_and_latest_pose(self):
        gen, y, checkpoint = synthetic_scan()
        for rounds, extra_iters in ((0, 200), (2, 300), (2, 0)):
            fits, corrections = [], []

            def fit(reference, observations, iters):
                self.assertTrue(torch.is_grad_enabled())
                fits.append((reference.clone(), observations, iters))
                return float(len(fits))

            def correct(image, theta):
                self.assertFalse(torch.is_grad_enabled())
                output = image + theta[0, 0] + len(corrections) + 1
                corrections.append((image, theta, output))
                return output

            def pose():
                return torch.full((gen.cfg.n_views, 6), float(len(fits)))

            with (
                self.subTest(rounds=rounds, extra_iters=extra_iters),
                patch("fm3d.endpoint_guidance.UNet3D"),
                patch("fm3d.endpoint_guidance.predict_x1_patched",
                      side_effect=lambda model, x, t, **kw: x + 2.) as predictor,
                patch("fm3d.endpoint_guidance.make_estimator",
                      return_value=SimpleNamespace(refine_global=fit, current_params=pose)) as estimator,
                patch("fm3d.endpoint_guidance.RigidEndpointADMM", return_value=correct) as solver,
            ):
                result = reconstruct_rigid_endpoints(gen, y, checkpoint, motion_iters=400,
                                                     refinement_rounds=rounds, refinement_iters=extra_iters)
                estimator.assert_called_once()
                solver.assert_called_once()
                self.assertEqual([call.args[2] for call in predictor.call_args_list], [0., .2, .4, .6, .8])
                expected_iters = [400] * 5
                if extra_iters:
                    expected_iters.extend([extra_iters] * rounds)
                self.assertEqual([iters for _, _, iters in fits], expected_iters)
                self.assertEqual(result["fit_losses"], [1., 2., 3., 4., 5.])
                self.assertEqual(result["refinement_fit_losses"], [6., 7.] if rounds and extra_iters else [])
                self.assertEqual(len(corrections), 5 + rounds)
                torch.testing.assert_close(result["before_refinement"], corrections[4][2])
                torch.testing.assert_close(result["theta_hist"], torch.stack([c[1] for c in corrections[:5]]))
                self.assertEqual(result["refinement_theta_hist"].shape, (rounds, gen.cfg.n_views, 6))
                for j in range(rounds):
                    previous_image = corrections[4 + j][2]
                    image, theta, _ = corrections[5 + j]
                    torch.testing.assert_close(image, previous_image)
                    if extra_iters:
                        fitted_image, observations, _ = fits[5 + j]
                        torch.testing.assert_close(fitted_image, previous_image)
                        self.assertIs(observations, y)
                    expected_pose = torch.full_like(theta, 6 + j if extra_iters else 5)
                    torch.testing.assert_close(theta, expected_pose)
                    torch.testing.assert_close(result["refinement_theta_hist"][j], expected_pose)
                torch.testing.assert_close(result["theta"], corrections[-1][1])
                torch.testing.assert_close(result["x_t"], corrections[-1][2])

    def test_interleaved_full_grid_refinement_before_transport(self):
        gen, y, ck = synthetic_scan()
        coarse_y = torch.nn.functional.avg_pool2d(y[None], 2)[0]
        for extra_iters in (70, 0):
            fits, solves, states = [], [], []

            def fit(reference, observations, iters):
                fits.append((reference.clone(), observations, iters))
                return float(len(fits))

            def correct(image, pose):
                output = image + pose[0, 0]
                solves.append((image, pose, output))
                return output

            def predict(model, image, t, **kwargs):
                states.append(image[0, 0].clone())
                return image + 1

            def pose():
                return torch.full((gen.cfg.n_views, 6), float(len(fits)))

            with (
                self.subTest(extra_iters=extra_iters),
                patch("fm3d.endpoint_guidance.UNet3D"),
                patch("fm3d.endpoint_guidance.measured_region_mask",
                      return_value=torch.ones(gen.shape, dtype=torch.bool)),
                patch("fm3d.endpoint_guidance.predict_x1_patched", side_effect=predict),
                patch("fm3d.endpoint_guidance.make_estimator",
                      return_value=SimpleNamespace(refine_global=fit, current_params=pose)) as estimator,
                patch("fm3d.endpoint_guidance.RigidEndpointADMM", return_value=correct) as solver,
            ):
                r = reconstruct_rigid_endpoints(gen, y, ck, endpoint_refinement_rounds=(1, 0, 2, 0),
                                                refinement_rounds=1, refinement_iters=extra_iters)
            estimator.assert_called_once()
            solver.assert_called_once()
            self.assertEqual(len(states), 5)
            self.assertEqual(len(solves), 9)
            # First four final endpoint corrections are transported with weights 1/5 .. 1/2.
            for k, last in enumerate([1, 2, 5, 6]):
                torch.testing.assert_close(states[k + 1], torch.lerp(states[k], solves[last][2], 1 / (5-k)))
            base = [0, 2, 3, 6, 7]
            inner = [1, 4, 5]
            for i in [*inner, 8]:
                torch.testing.assert_close(solves[i][0], solves[i - 1][2])
            torch.testing.assert_close(r["theta_hist"], torch.stack([solves[i][1] for i in [1, 2, 5, 6, 7]]))
            torch.testing.assert_close(r["endpoint_refinement_theta_hist"], torch.stack([solves[i][1] for i in inner]))
            torch.testing.assert_close(r["before_refinement"], solves[7][2])
            torch.testing.assert_close(r["theta"], solves[8][1])
            self.assertEqual(r["fit_losses"], [float(i + 1) for i in base] if extra_iters else [1., 2., 3., 4., 5.])
            self.assertEqual(r["endpoint_refinement_fit_losses"], [2., 5., 6.] if extra_iters else [])
            self.assertEqual(r["refinement_fit_losses"], [9.] if extra_iters else [])
            if extra_iters:
                for i, (reference, observations, iters) in enumerate(fits):
                    coarse = i in base[:3]
                    expected = solves[i][0]
                    if coarse:
                        expected = torch.nn.functional.avg_pool3d(expected[None, None], 2)[0, 0]
                    torch.testing.assert_close(reference, expected)
                    torch.testing.assert_close(observations, coarse_y if coarse else y)
                    self.assertEqual(iters, 200 if i in base else extra_iters)
            else:
                for i in [*inner, 8]:
                    torch.testing.assert_close(solves[i][1], solves[i - 1][1])

    def test_geometry_tangent_checkpoint_is_rejected_before_projection(self):
        for bridge in ("geom", "data", None):
            with self.subTest(bridge=bridge), self.assertRaisesRegex(ValueError, "image-linear"):
                reconstruct_rigid_endpoints(None, None, {"args": {"dataset": "cq500", "bridge": bridge}})

    def test_fits_and_corrects_each_predicted_endpoint_before_advancing(self):
        states = []
        endpoints = []
        poses = []
        times = []
        calls = []

        def predict(x, t):
            calls.append("predict")
            states.append(float(x))
            times.append(t)
            endpoint = torch.full_like(x, 13 + 5 * len(endpoints))
            endpoints.append(endpoint)
            return endpoint

        def fit(endpoint, t):
            calls.append("fit")
            torch.testing.assert_close(endpoint, endpoints[-1])
            self.assertEqual(t, times[-1])
            pose = torch.full((2, 6), 2.0 * len(poses))
            poses.append(pose)
            return pose

        def correct(endpoint, pose):
            calls.append("correct")
            torch.testing.assert_close(endpoint, endpoints[-1])
            torch.testing.assert_close(pose, poses[-1])
            return endpoint - pose[0, 0]

        result, history = run_endpoint_guidance(torch.tensor(3.0), predict, fit, correct)

        self.assertEqual(calls, ["predict", "fit", "correct"] * 5)
        torch.testing.assert_close(torch.tensor(times), torch.tensor([0., .2, .4, .6, .8]))
        # Corrected endpoints 13, 16, 19, 22, 25 with weights 1/5, 1/4, 1/3, 1/2, 1.
        torch.testing.assert_close(torch.tensor(states), torch.tensor([3., 5., 7.75, 11.5, 16.75]))
        torch.testing.assert_close(result, torch.tensor(25.))
        self.assertEqual(len(history), 5)
        for observed, expected in zip(history, poses):
            torch.testing.assert_close(observed, expected)

    def test_identity_correction_recovers_linear_bridge(self):
        cold = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
        velocity = cold.flip((0,)) - cold
        target = cold + velocity

        def predict(x, t):
            torch.testing.assert_close(x, cold + t * velocity)
            return x + (1.0 - t) * velocity

        def fit(endpoint, t):
            torch.testing.assert_close(endpoint, target)
            return torch.zeros(2, 6)

        result, _ = run_endpoint_guidance(cold, predict, fit, lambda endpoint, pose: endpoint)
        torch.testing.assert_close(result, target)

    def test_motion_fit_and_correction_use_last_physical_exterior(self):
        cold = torch.tensor([1., 7.])
        mask = torch.tensor([True, False])
        fit_inputs = []
        correction_inputs = []

        def predict(x, t):
            return torch.tensor([12., -1000.])

        def fit(endpoint, t):
            fit_inputs.append(endpoint.tolist())
            return torch.zeros(2, 6)

        def correct(endpoint, pose):
            correction_inputs.append(endpoint.tolist())
            return endpoint + torch.tensor([0., 10.])

        result, _ = run_endpoint_guidance(cold, predict, fit, correct, prior_mask=mask)
        expected = [[12., exterior] for exterior in [7., 17., 27., 37., 47.]]
        self.assertEqual(fit_inputs, expected)
        self.assertEqual(correction_inputs, expected)
        torch.testing.assert_close(result, torch.tensor([12., 57.]))


if __name__ == "__main__":
    main()
