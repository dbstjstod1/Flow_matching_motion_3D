"""CPU regression for rigid, measured-view endpoint correction."""

import math
from pathlib import Path
import sys
from unittest import TestCase, main

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fm3d.rigid_endpoint_admm import RigidEndpointADMM
from fm3d.rigid_motion import params_to_Pmot


class ToyProjection:
    """A linear, geometry-dependent operator with an exact adjoint and recorded views."""

    dx = dy = dz = 1.0
    shape = (1, 2, 3)

    def __init__(self, views):
        self.P_nom = torch.eye(3, 4, dtype=torch.float64).repeat(views, 1, 1)
        self.P_nom[:, 1, 3] = torch.arange(views)
        self.forward_batches = []
        self.backward_batches = []

    def project(self, volumes, matrices):
        self.forward_batches.append(matrices[0].clone())
        weight = 1 + matrices[:, :, 0, 3, None, None]
        return volumes.sum(2) * weight

    def adjoint(self, data, matrices):
        self.backward_batches.append(matrices[0].clone())
        weight = 1 + matrices[:, :, 0, 3, None, None]
        return (weight * data).sum(1)[:, None, None]


class RigidEndpointADMMTests(TestCase):
    def test_each_pass_uses_the_new_rigid_geometry_for_every_view(self):
        gen = ToyProjection(23)
        y = torch.tensor([[0.01, 0.02, 0.01], [0.03, 0.02, 0.01]]).double().expand(23, -1, -1)
        endpoint = torch.zeros(gen.shape, dtype=y.dtype)
        theta = torch.zeros((len(y), 6), dtype=y.dtype)
        solver = RigidEndpointADMM(gen, y)

        for step, passes in enumerate([4, 3]):  # includes the majorizer only on first call
            theta[:, 0] = step * torch.linspace(0.0, 0.2, len(y))
            moved = params_to_Pmot(theta, gen.P_nom)
            corrected = solver(endpoint, theta)
            self.assertEqual(corrected.shape, endpoint.shape)
            self.assertTrue((corrected >= 0).all())
            self.assertLess((corrected - y[0]).norm(), (endpoint - y[0]).norm())
            for batches in (gen.forward_batches, gen.backward_batches):
                self.assertEqual(len(batches), passes * 10)
                for start in range(0, len(batches), 10):
                    group = torch.cat(batches[start:start + 10])
                    # Nominal y translation stores the acquisition view number.
                    indices = group[:, 1, 3].long()
                    torch.testing.assert_close(indices.sort().values, torch.arange(len(y)))
                    torch.testing.assert_close(group, moved[indices])
                batches.clear()
        self.assertTrue((endpoint == 0).all())

    def test_scalar_nesterov_update_with_carried_positivity_split(self):
        gen = ToyProjection(10)
        y = torch.full((10, 2, 3), 0.04, dtype=torch.float64)
        theta = torch.zeros((10, 6), dtype=y.dtype)
        solver = RigidEndpointADMM(gen, y)
        # Spatial constants have zero TV gradient, so the exact vector update
        # reduces to a scalar recurrence including the ADMM positivity dual.
        q, v = 0.0, 0.0
        for start in (-0.035, 0.015):
            x = point = start
            t = 1.0
            for _ in range(30):
                # With unit projection and spacing the majorizer is 1 + 10*(1+12).
                r = 0.04 - point + 10.0 * (q - v - point)
                next_x = point + r / 131.0
                next_t = (1 + math.sqrt(1 + 4 * t * t)) / 2
                point = next_x + ((t - 1) / next_t) * (next_x - x)
                x, t = next_x, next_t
            q = max(0.0, x + v)
            v = v + x - q
            endpoint = torch.full(gen.shape, start, dtype=y.dtype)
            torch.testing.assert_close(solver(endpoint, theta), torch.full_like(endpoint, q))

    def test_negative_constant_data_returns_nonnegative_image(self):
        gen = ToyProjection(3)
        y = torch.full((3, 2, 3), -1.0, dtype=torch.float64)
        theta = torch.zeros((3, 6), dtype=y.dtype)
        endpoint = torch.zeros(gen.shape, dtype=y.dtype)
        torch.testing.assert_close(RigidEndpointADMM(gen, y)(endpoint, theta), endpoint)

    def test_tv_shrinkage_carries_into_next_endpoint(self):
        gen = ToyProjection(10)
        edge = torch.tensor([[[0.01, 0.04, 0.01], [0.01, 0.04, 0.01]]], dtype=torch.float64)
        y = edge.expand(10, -1, -1)
        theta = torch.zeros((10, 6), dtype=y.dtype)
        solver = RigidEndpointADMM(gen, y)
        # Data exactly matches the starting image. On the first sweep x stays
        # fixed and soft-thresholding enters d, u. Only the next sweep sees it.
        torch.testing.assert_close(solver(edge, theta), edge)
        corrected = solver(edge, theta)
        self.assertLess(torch.diff(corrected).abs().sum(), torch.diff(edge).abs().sum())


if __name__ == "__main__":
    main()
