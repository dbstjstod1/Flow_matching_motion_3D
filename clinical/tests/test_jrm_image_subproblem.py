"""Regression against released JRM image-space RMSprop, not coefficient-space.

The normalized Haar lowpass is divided by three. Treating wavelet coefficients
as the optimization variables changes both the penalty and RMSprop update.
These CPU tests use the actual upstream image solver with a small measured-data
surrogate so the error cannot hide behind a finite-gradient smoke test.
"""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

from clinical.comparators import jrm


def upstream_solver_class():
    path = jrm.UPSTREAM / "src/optim/rmsprop_x_estimation.py"
    spec = importlib.util.spec_from_file_location("released_jrm_image_solver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RMSpropXEstimator


def measured_objective(image, target, prior, gamma):
    # An image-domain linear measurement with spatial coupling. The amplitude
    # and nonidentity mixing exercise preconditioning, not just a pure prior.
    predicted = .7 * image + .2 * torch.roll(image, 1, -1)
    return F.mse_loss(predicted, target) + gamma * F.mse_loss(image, prior)


class TinyDataFidelity:
    def loss(self, image, motion, prior, gamma, measurements):
        objective = measured_objective(image, measurements, prior, gamma)
        objective.backward()
        return float(objective.detach())


class JRMImageSubproblemTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(631)
        self.wt = jrm.wavelet("cpu")
        self.initial = .1 * torch.randn(1, 1, 8, 8, 8)
        self.prior = .3 + .1 * torch.randn_like(self.initial)
        self.measurements = .2 + .03 * torch.randn_like(self.initial)

    def test_corrected_state_and_steps_match_released_image_solver(self):
        initial_wavelet = self.wt.transform(self.initial)
        prior_wavelet = self.wt.transform(self.prior)
        Solver = upstream_solver_class()
        for lr, gamma in ((.5, 0.), (.001, .03)):
            with self.subTest(lr=lr, gamma=gamma):
                initial_image = self.wt.transposed_transform(initial_wavelet)
                prior_image = self.wt.transposed_transform(prior_wavelet)
                with redirect_stdout(io.StringIO()):
                    reference = Solver(TinyDataFidelity(), lr=lr).solve(
                        initial_image, torch.zeros(1), self.measurements,
                        prior_image, gamma, iteration=5)
                image, target = jrm.image_subproblem_state(initial_wavelet, prior_wavelet, self.wt)
                self.assertEqual(image.shape, self.initial.shape)
                self.assertTrue(image.is_leaf and image.requires_grad)
                self.assertFalse(target.requires_grad)
                optimizer = torch.optim.RMSprop([image], lr=lr)
                for _ in range(5):
                    optimizer.zero_grad(set_to_none=True)
                    measured_objective(image, self.measurements, target, gamma).backward()
                    optimizer.step()
                torch.testing.assert_close(image.detach(), reference, rtol=1e-6, atol=1e-7)
                restored = self.wt.transform(image.detach().clamp(-1, 1))
                torch.testing.assert_close(restored, self.wt.transform(reference.clamp(-1, 1)),
                                           rtol=1e-6, atol=1e-7)

    def test_image_penalty_does_not_underweight_constant_errors(self):
        zero = torch.zeros_like(self.initial)
        constant = torch.ones_like(self.initial)
        image, target = jrm.image_subproblem_state(self.wt.transform(zero),
                                                  self.wt.transform(constant), self.wt)
        correct = F.mse_loss(image, target)
        incorrect = F.mse_loss(self.wt.transform(zero), self.wt.transform(constant))
        self.assertAlmostEqual(float(correct.detach()), 1., places=6)
        self.assertAlmostEqual(float(incorrect.detach()), 1 / 9, places=6)
        self.assertAlmostEqual(float((correct / incorrect).detach()), 9., places=5)

    def test_legacy_coefficient_update_is_not_equivalent(self):
        initial_wavelet = self.wt.transform(self.initial)
        prior_wavelet = self.wt.transform(self.prior)
        image, target = jrm.image_subproblem_state(initial_wavelet, prior_wavelet, self.wt)
        correct_opt = torch.optim.RMSprop([image], lr=.01)
        correct_opt.zero_grad(set_to_none=True)
        measured_objective(image, self.measurements, target, .03).backward()
        correct_opt.step()

        coefficients = initial_wavelet.detach().clone().requires_grad_(True)
        wrong_opt = torch.optim.RMSprop([coefficients], lr=.01)
        wrong_opt.zero_grad(set_to_none=True)
        decoded = self.wt.transposed_transform(coefficients)
        wrong_loss = measured_objective(decoded, self.measurements, target, 0.)
        wrong_loss = wrong_loss + .03 * F.mse_loss(coefficients, prior_wavelet)
        wrong_loss.backward()
        wrong_opt.step()
        difference = (image.detach() - self.wt.transposed_transform(coefficients.detach())).square().mean().sqrt()
        self.assertGreater(float(difference), .01)


if __name__ == "__main__":
    unittest.main()
