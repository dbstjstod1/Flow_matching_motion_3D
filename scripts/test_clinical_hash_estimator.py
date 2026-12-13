"""Focused CPU checks for clinical loss/units and fixed full-grid normalization."""
import math
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch

from scripts.clinical_hash_estimator import (
    ClinicalHashEstimator, clinical_pose_penalty, normalized_clinical_objective,
    scale_invariant_data_term,
)
from scripts.run_cq500_clinical_hash import parse_wrapper_options
from scripts import run_cq500_clinical_hash as wrapper


class ClinicalObjectiveTests(TestCase):
    def test_l2si_removes_gain_and_honors_mask(self):
        pred = torch.tensor([1.0, 2.0, 100.0], dtype=torch.float64)
        target = torch.tensor([3.0, 6.0, -50.0], dtype=torch.float64)
        mask = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
        self.assertAlmostEqual(float(scale_invariant_data_term(pred, target, mask)), 0.0)
        self.assertAlmostEqual(float(scale_invariant_data_term(pred[:2], target[:2])), 0.0)

    def test_rotation_penalty_uses_degrees(self):
        theta = torch.zeros(4, 6, dtype=torch.float64)
        theta[:, 0] = 1.0
        theta[:, 3] = math.pi / 180.0
        self.assertAlmostEqual(float(clinical_pose_penalty(theta)), 2.0 / 6.0)

    def test_smoothness_is_second_difference_without_periodic_wrap(self):
        theta = torch.zeros(5, 6, dtype=torch.float64)
        theta[:, 0] = torch.arange(5, dtype=theta.dtype)
        self.assertAlmostEqual(float(clinical_pose_penalty(theta, l1=0)), 0.0)
        theta[:, 0] **= 2
        self.assertAlmostEqual(float(clinical_pose_penalty(theta, l1=0)), 1e4 * 4.0 / 6.0)

    def test_relative_scale_is_detached_but_penalty_gradient_remains(self):
        data = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        theta = torch.full((4, 6), 0.2, dtype=torch.float64, requires_grad=True)
        loss = normalized_clinical_objective(data, theta, 4.0)
        loss.backward()
        self.assertAlmostEqual(float(data.grad), 1.0 / 4.0)
        self.assertAlmostEqual(float(theta.grad[0, 0]), 0.5 / 24.0)
        self.assertAlmostEqual(float(theta.grad[0, 3]), 0.5 * (180.0 / math.pi) / 24.0)

    def test_default_coefficients_preserve_previous_value_and_gradients(self):
        theta = torch.arange(30, dtype=torch.float64).reshape(5, 6).square().requires_grad_()
        data = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
        actual = normalized_clinical_objective(data, theta, 3.0)
        previous = (data + data.detach() * clinical_pose_penalty(theta)) / 3.0
        self.assertTrue(torch.equal(actual, previous))
        actual_grad = torch.autograd.grad(actual, (data, theta), retain_graph=True)
        previous_grad = torch.autograd.grad(previous, (data, theta))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual_grad, previous_grad)))

    def test_selected_coefficients_have_hand_computed_units_and_derivatives(self):
        theta = torch.zeros(4, 6, dtype=torch.float64)
        theta[:, 0] = torch.tensor([1., 2., 4., 8.])
        theta[:, 3] = theta[:, 0] * math.pi / 180
        theta.requires_grad_()
        data = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        loss = normalized_clinical_objective(
            data, theta, 4.0, relative_l1=0.25, relative_smooth=0.5)
        # abs sum=30 over 24 entries; squared second-difference sum=10 over 12.
        self.assertAlmostEqual(float(loss.detach()), 0.5 * (1 + 0.25 * 30/24 + 0.5 * 10/12))
        loss.backward()
        expected = 0.5 * (0.25/24 + (0.5/6) * torch.tensor([1., 0., -3., 2.], dtype=torch.float64))
        torch.testing.assert_close(theta.grad[:, 0], expected)
        torch.testing.assert_close(theta.grad[:, 3], expected * 180/math.pi)
        self.assertEqual(float(data.grad), 0.25)  # stopgrad(D) stays detached

    def test_zero_coefficients_remove_pose_regularization(self):
        theta = torch.ones(4, 6, requires_grad=True)
        data = torch.tensor(2.0, requires_grad=True)
        loss = normalized_clinical_objective(data, theta, 4.0, relative_l1=0, relative_smooth=0)
        data_grad, theta_grad = torch.autograd.grad(loss, (data, theta), allow_unused=True)
        self.assertEqual(float(loss.detach()), 0.5)
        self.assertEqual(float(data_grad), 0.25)
        self.assertIsNone(theta_grad)

    def test_invalid_coefficients_are_rejected_before_network_creation(self):
        for name in ['relative_l1', 'relative_smooth']:
            for value in [-1.0, float('nan'), float('inf'), -float('inf')]:
                with self.subTest(name=name, value=value):
                    with patch('scripts.clinical_hash_estimator.NetMotionEstimator.__init__', return_value=None) as init:
                        with self.assertRaises(ValueError):
                            ClinicalHashEstimator(None, None, None, None, 'cpu', **{name: value})
                        init.assert_not_called()
                    with self.assertRaises(ValueError):
                        normalized_clinical_objective(torch.tensor(1.), torch.zeros(3, 6), 1., **{name: value})

    def test_constructor_records_coefficients_without_changing_structure(self):
        with patch('scripts.clinical_hash_estimator.NetMotionEstimator.__init__', return_value=None) as init:
            est = ClinicalHashEstimator(None, None, None, None, 'cpu', relative_l1=0.1, relative_smooth=100)
        est.lr0, est.views_per_iter = 1e-3, 24
        details = est.diagnostic_config()
        self.assertEqual((details['relative_l1'], details['relative_l2'], details['relative_smooth']), (0.1, 0., 100.))
        self.assertEqual(init.call_args.kwargs, dict(
            lr=1e-3, loss='l2si', enc='hash', n_levels=8, base_resolution=16,
            per_level_scale=1.5, trans_max_mm=10., rot_max_deg=10.,
            opt='adam', decay=1., smooth_w=0.))

    def test_refinement_routes_selected_coefficients(self):
        est = ClinicalHashEstimator.__new__(ClinicalHashEstimator)
        est.net = torch.nn.Module()
        est.net.register_parameter('pose', torch.nn.Parameter(torch.full((4, 6), 0.2)))
        est._theta = lambda: est.net.pose
        optimizer = torch.optim.Adam(est.net.parameters(), lr=1e-3)
        est._opt = lambda: optimizer
        est._project = lambda image, theta: theta[:, :1, None] + torch.tensor([[[1., 3.]]])
        est.loss_norm_D0, est.V, est.views_per_iter = 2., 4, None
        est.relative_l1, est.relative_smooth = 0.125, 75.
        est.refine_calls = est.optimizer_steps = 0
        with patch('scripts.clinical_hash_estimator.normalized_clinical_objective', wraps=normalized_clinical_objective) as objective:
            est.refine_global(torch.zeros(1, 1, 1), torch.ones(4, 1, 2), iters=2)
        self.assertEqual(objective.call_count, 2)
        for call in objective.call_args_list:
            self.assertEqual(call.kwargs, dict(relative_l1=0.125, relative_smooth=75.))
        self.assertEqual((est.refine_calls, est.optimizer_steps), (1, 2))
        self.assertEqual(float(optimizer.state[est.net.pose]['step']), 2.)

    def test_wrapper_strips_only_coefficients_and_rejects_invalid_values(self):
        posterior = ['--split', 'val', '--run', '2', '--loss', 'l2si', '--out', '/tmp/example']
        options, remaining = parse_wrapper_options(posterior[:4] + ['--relative-l1=0.1', '--relative-smooth', '0'] + posterior[4:])
        self.assertEqual(remaining, posterior)
        self.assertEqual((options.relative_l1, options.relative_smooth), (0.1, 0.))
        defaults, remaining = parse_wrapper_options(posterior)
        self.assertEqual(remaining, posterior)
        self.assertEqual((defaults.relative_l1, defaults.relative_smooth), (1., 1e4))
        for option in ['--relative-l1', '--relative-smooth']:
            for value in ['nan', 'inf', '-0.1']:
                with self.subTest(option=option, value=value), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit):
                        parse_wrapper_options([option, value])

    def test_pose_activity_preserves_parameters_and_random_state(self):
        est = ClinicalHashEstimator.__new__(ClinicalHashEstimator)
        theta = torch.zeros(3, 6, dtype=torch.float64)
        theta[:, 0] = torch.arange(3)
        theta[:, 3] = torch.arange(3) * (math.pi / 180)
        est._theta = lambda: theta
        before_theta, before_rng = theta.clone(), torch.get_rng_state().clone()
        summary = est.pose_activity()
        self.assertEqual(summary['unique_rows'], 3)
        self.assertFalse(summary['all_views_identical'])
        self.assertAlmostEqual(summary['peak_to_peak_mm_deg'][0], 2.)
        self.assertAlmostEqual(summary['peak_to_peak_mm_deg'][3], 2., places=6)
        self.assertTrue(torch.equal(theta, before_theta))
        self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))
        theta.zero_()
        self.assertTrue(est.pose_activity()['all_views_identical'])

    def test_wrapper_forwards_selected_coefficients_and_clean_posterior_argv(self):
        captured = {}
        measured = torch.zeros(1, 1, 1, 1)
        generator = SimpleNamespace(
            P_nom=torch.zeros(1, 3, 4), u_coords=torch.zeros(1), v_coords=torch.zeros(1),
            dx=1., dy=1., dz=1., fdk=lambda y, p: torch.zeros(1, 2, 2, 2))
        posterior = SimpleNamespace(build_world=lambda: dict(gen=generator, y=measured))

        class FakeEstimator:
            def __init__(self, *args, **kwargs):
                captured['coefficients'] = kwargs

            def initialize_baseline(self, *args, **kwargs):
                captured['baseline_calls'] = captured.get('baseline_calls', 0) + 1

            def diagnostic_config(self):
                return dict(captured['coefficients'])

            def pose_activity(self):
                captured['activity_calls'] = captured.get('activity_calls', 0) + 1
                return dict(unique_rows=1, all_views_identical=True)

        def fake_posterior_main():
            captured['posterior_argv'] = sys.argv[1:]
            world = posterior.build_world()
            posterior.make_estimator('net')
            world['gen'].fdk(measured, generator.P_nom[None])

        posterior.main = fake_posterior_main
        with TemporaryDirectory() as temporary:
            arguments = ['--estimator', 'net', '--loss', 'l2si', '--lr', '0.001', '--out', temporary]
            with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '1'}), \
                    patch.dict(sys.modules, {'run_posterior3d': posterior,
                                            'clinical_hash_estimator': SimpleNamespace(ClinicalHashEstimator=FakeEstimator)}), \
                    patch.object(sys, 'argv', ['run_cq500_clinical_hash.py', '--relative-l1', '0.025', *arguments, '--relative-smooth=12']):
                wrapper.main()
            metadata = json.loads((Path(temporary) / 'estimator_config.json').read_text())
        self.assertEqual(captured['posterior_argv'], arguments)
        self.assertEqual(captured['coefficients'], dict(relative_l1=0.025, relative_smooth=12.))
        self.assertEqual(captured['baseline_calls'], 1)
        self.assertEqual(captured['activity_calls'], 1)
        self.assertEqual(metadata['status'], 'complete')
        self.assertEqual((metadata['relative_l1'], metadata['relative_smooth']), (0.025, 12.))
        self.assertEqual(metadata['pose_activity']['unique_rows'], 1)

    def test_full_grid_baseline_chunk_weighting_and_fixed_denominator(self):
        est = ClinicalHashEstimator.__new__(ClinicalHashEstimator)
        est.V = 5
        est.loss_norm_D0 = None
        est.P_nom = torch.zeros(5, 3, 4)
        est.P_nom[:, 0, 0] = torch.arange(5)
        est.u = torch.arange(2)
        est.v = torch.arange(1)
        est.dx = est.dy = est.dz = 2.0
        pred = torch.tensor([[[1.0, 2.0]], [[2.0, 3.0]], [[1.0, 4.0]], [[3.0, 1.0]], [[4.0, 2.0]]])
        target = torch.tensor([[[2.1, 3.9]], [[4.0, 6.2]], [[3.1, 11.8]], [[9.0, 3.2]], [[8.1, 3.8]]])
        calls = []
        def fake_project(image, matrices, u, v, **spacing):
            calls.append(spacing)
            ids = matrices[0, :, 0, 0].long()
            return pred[ids][None]
        expected = sum(float(scale_invariant_data_term(pred[i:i+2], target[i:i+2])) * len(pred[i:i+2]) for i in range(0, 5, 2)) / 5
        with patch('scripts.clinical_hash_estimator.forward_project_3d_batched', fake_project):
            actual = est.initialize_baseline(torch.zeros(2, 2, 2), target, dx=1.0, dy=1.0, dz=1.0, chunk_views=2)
        self.assertAlmostEqual(actual, expected)
        self.assertTrue(all(c == {'dx': 1.0, 'dy': 1.0, 'dz': 1.0} for c in calls))
        self.assertEqual(est.dx, 2.0)  # full-grid initialization must not mutate current coarse geometry
        with self.assertRaises(RuntimeError):
            est.initialize_baseline(torch.zeros(2, 2, 2), target)

    def test_refinement_cannot_silently_normalize_after_first_prior(self):
        est = ClinicalHashEstimator.__new__(ClinicalHashEstimator)
        est.loss_norm_D0 = None
        with self.assertRaises(RuntimeError):
            est.refine_global(torch.zeros(2, 2, 2), torch.zeros(5, 1, 2), iters=1)


if __name__ == '__main__':
    main()
