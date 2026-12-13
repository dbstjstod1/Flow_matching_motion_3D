"""CPU checks for the endpoint-chain options: FM-free control, hybrid fit, scale-gauge slice."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fm3d.endpoint_guidance import reconstruct_rigid_endpoints
from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit, detector_coords_3d, source_positions
from fm3d.motion_estimation import make_estimator
from scripts.test_endpoint_guidance import synthetic_scan


class EndpointOptionTests(TestCase):
    def run_chain(self, **options):
        gen, y, checkpoint = synthetic_scan()
        calls = []
        optimizer = SimpleNamespace(param_groups=[{"lr": .003}])

        def stochastic(reference, observations, iters):
            calls.append(("projection", tuple(reference.shape), iters))
            return 0.

        def quadratic(est, reference, observations, iters):
            calls.append(("quadratic", tuple(reference.shape), iters))
            return 0.

        estimator = SimpleNamespace(refine_global=stochastic, current_params=lambda: torch.zeros(32, 6),
                                    _opt=lambda: optimizer)
        corrector = SimpleNamespace(passes=None, history=[])

        def correct(image, theta):
            corrector.history.append(corrector.passes)
            return image + 1

        def build(gen_, y_, passes=None):
            corrector.passes = passes
            callable_corrector = lambda image, theta: correct(image, theta)
            callable_corrector.__dict__ = corrector.__dict__
            return callable_corrector

        with (
            patch("fm3d.endpoint_guidance.UNet3D"),
            patch("fm3d.endpoint_guidance.make_estimator", return_value=estimator) as factory,
            patch("fm3d.endpoint_guidance.predict_x1_patched",
                  side_effect=lambda model, x, t, **kw: x) as prior,
            patch("fm3d.endpoint_guidance.RigidEndpointADMM", side_effect=build),
            patch("fm3d.rigid_pose_quadratic.refine_hash_quadratic", side_effect=quadratic),
        ):
            result = reconstruct_rigid_endpoints(gen, y, checkpoint, **options)
        return result, calls, prior, factory, corrector

    def test_control_without_the_prior_never_evaluates_the_network(self):
        result, calls, prior, _, _ = self.run_chain(prior=False)
        self.assertEqual(prior.call_count, 0)
        self.assertEqual(len(calls), 5)
        _, _, prior, _, _ = self.run_chain()
        self.assertEqual(prior.call_count, 5)

    def test_hybrid_fit_is_stochastic_on_the_coarse_grid_and_quadratic_on_the_full_grid(self):
        _, calls, _, _, _ = self.run_chain(fm_fit="hybrid", fm_fit_rounds=3, fm_fit_iters=40)
        self.assertEqual(calls[:3], [("projection", (2, 2, 2), 200)] * 3)
        self.assertEqual(calls[3:], [("quadratic", (4, 4, 4), 40)] * 6)

    def test_scale_gauge_defaults_to_the_hash_estimator_and_passes_are_switched(self):
        _, _, _, factory, corrector = self.run_chain(refinement_rounds=2, refinement_iters=0,
                                                     image_passes=3, refinement_image_passes=1)
        self.assertTrue(factory.call_args.kwargs["zero_radial"])
        self.assertEqual(corrector.history, [3] * 5 + [1] * 2)
        with self.assertRaises(ValueError):
            self.run_chain(estimator="akima", zero_radial=True)

    def test_estimator_trajectory_stays_on_the_zero_radial_slice(self):
        cfg = ConeBeam3DConfig(det_nu=8, det_nv=8, n_views=32)
        u, v = detector_coords_3d(cfg, device="cpu")
        nominal = build_conebeam_orbit(cfg, device="cpu")
        with patch("fm3d.motion_net.HAVE_TCNN", False):
            est = make_estimator("net", cfg, nominal, u, v, "cpu", lr=3e-3, loss="l2", zero_radial=True)
        with torch.no_grad():
            est.net.mlp[-1].bias.copy_(torch.tensor([.3, -.2, .1, .05, .02, -.03]))
            est.net.mlp[-1].weight.normal_(std=.05)
        centres = source_positions(nominal.double()).float()
        theta = est._theta()
        radial = ((centres * theta[:, :3]).sum(-1) / centres.norm(dim=-1)).mean()
        self.assertLess(abs(float(radial.detach())), 1e-4)
        theta.square().sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in est.net.parameters() if p.grad is not None))


if __name__ == "__main__":
    main()
