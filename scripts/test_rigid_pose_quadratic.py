"""CPU checks for the local pose objective, trust region and optimizer rollback."""

import unittest
from unittest.mock import patch

import torch

from fm3d.rigid_motion import params_to_Pmot
from fm3d.rigid_pose_quadratic import _linearize, refine_hash_quadratic


def detector_values(matrix):
    # A differentiable synthetic detector with millimetre-scale rotational leverage.
    return torch.cat([100 * matrix[..., :3], matrix[..., 3:]], dim=-1)


class ToyEstimator:
    def __init__(self, lr=0.005):
        self.P_nom = torch.eye(4)[:3].repeat(4, 1, 1)
        self.net = torch.nn.Embedding(4, 6)
        with torch.no_grad():
            self.net.weight.fill_(0.001)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr)
        self.u, self.v = torch.arange(4), torch.arange(3)
        self.dx = self.dy = self.dz = 1.

    def current_params(self):
        return self.net.weight.detach()

    def _theta(self):
        return self.net.weight

    def _opt(self):
        return self.optimizer

    def _project(self, image, pose, views):
        return detector_values(params_to_Pmot(pose[views], self.P_nom[views]))


class PoseQuadraticTest(unittest.TestCase):
    def setUp(self):
        self.est = ToyEstimator()
        self.image = torch.zeros(3, 3, 3)
        self.truth = torch.tensor([.2, -.12, .1, .004, -.002, .003]).expand(4, -1)
        self.y = self.est._project(self.image, self.truth, torch.arange(4))
        self.scale = torch.tensor([1., 1., 1., .01, .01, .01])

    @staticmethod
    def tangent(image, p, dp, *args, **kwargs):
        return detector_values(p), detector_values(dp)

    @patch("fm3d.rigid_pose_quadratic.forward_project_3d_tangent", new=tangent.__func__)
    def test_gradient_at_anchor_and_chunking(self):
        a = self.est.current_params()
        h, g, value = _linearize(self.est, self.image, self.y, a, self.scale, 1, .02)
        h2, g2, _ = _linearize(self.est, self.image, self.y, a, self.scale, 3, .02)
        torch.testing.assert_close(h, h2)
        torch.testing.assert_close(g, g2)
        d = torch.zeros_like(a, requires_grad=True)
        y = self.est._project(self.image, a + d * self.scale, torch.arange(4))
        mse = (y - self.y).square().mean()
        (gradient,) = torch.autograd.grad(mse, d)
        torch.testing.assert_close(mse.detach(), value.sum() / self.y.numel())
        torch.testing.assert_close(gradient, 2 * g / len(a), atol=2e-6, rtol=1e-4)

    @patch("fm3d.rigid_pose_quadratic.forward_project_3d_tangent", new=tangent.__func__)
    def test_measured_loss_decreases(self):
        old = self.est._project(self.image, self.est.current_params(), torch.arange(4))
        value = refine_hash_quadratic(self.est, self.image, self.y, iters=25, chunk_views=3, check_stride=1)
        self.assertLess(value, (old - self.y).square().mean())
        fitted = self.est._project(self.image, self.est.current_params(), torch.arange(4))
        self.assertAlmostEqual(value, (fitted - self.y).square().mean().item(), places=7)

    @patch("fm3d.rigid_pose_quadratic.forward_project_3d_tangent", new=tangent.__func__)
    def test_rejects_and_restores_existing_adam_moments(self):
        optimizer = self.est._opt()
        self.est._theta().square().sum().backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = 10.
        weights = self.est.current_params().clone()
        state = {k: v.clone() for k, v in optimizer.state[self.est.net.weight].items()}
        refine_hash_quadratic(self.est, self.image, self.y, iters=1, chunk_views=2)
        self.assertTrue(torch.equal(weights, self.est.current_params()))
        for key, expected in state.items():
            self.assertTrue(torch.equal(expected, optimizer.state[self.est.net.weight][key]))


if __name__ == "__main__":
    unittest.main()
