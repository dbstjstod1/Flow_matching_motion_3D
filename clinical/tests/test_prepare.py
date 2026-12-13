"""The synthetic bridge's nominal reconstruction and chain-rule sign."""

import unittest

import torch

from clinical.prepare import analytic_bridge_pair


class LinearTestOperator:
    def __init__(self):
        self.P_nom = torch.eye(3, 4)[None].repeat(4, 1, 1)

    def project(self, volume, P=None):
        return volume + P[:, 0, 3].mean()

    def project_tangent(self, volume, P, Pdot):
        return self.project(volume, P), torch.ones_like(volume) * Pdot[:, 0, 3].mean()

    def fdk(self, projection, P=None):
        if P is not None:
            raise AssertionError("Data bridge reconstruction geometry must remain nominal")
        return projection * 2


class PreparationTests(unittest.TestCase):
    def test_chain_rule_and_endpoints(self):
        op = LinearTestOperator()
        seed = torch.ones(3, 3, 3)
        theta = torch.zeros(4, 6)
        theta[:, 0] = 0.4
        x0, v0 = analytic_bridge_pair(op, seed, theta, 0.0)
        x1, v1 = analytic_bridge_pair(op, seed, theta, 1.0)
        xm, vm = analytic_bridge_pair(op, seed, theta, 0.5)
        torch.testing.assert_close(x1, seed * 2)
        torch.testing.assert_close(x0, seed * 2.8)
        torch.testing.assert_close(vm, torch.full_like(seed, -0.8))
        torch.testing.assert_close(vm, x1 - x0)
        torch.testing.assert_close(xm, (x0 + x1) / 2)
        torch.testing.assert_close(v0, v1)


if __name__ == "__main__":
    unittest.main()
