"""Independent CPU checks of the rigid-camera VD derivative's geometry model."""
import unittest

import torch
import torch.nn.functional as F

from clinical.comparators.operators import rigid_vd_reference
from fm3d.rigid_motion import params_to_Pmot
from fm3d.triton_leap_grad import modular_arrays_torch


def cameras():
    beta = torch.tensor([.21, 1.8], dtype=torch.float64)
    center = torch.stack((75 * beta.cos(), 75 * beta.sin(), torch.zeros_like(beta)), -1)
    n = -center / 75
    u = torch.stack((n[:, 1], -n[:, 0], torch.zeros_like(beta)), -1)
    v = torch.tensor([0., 0., 1.], dtype=torch.float64).expand_as(u)
    matrix = torch.stack((100 * u, 100 * v, n), 1)
    return torch.cat((matrix, -(matrix @ center[..., None])), -1)


def modular_reference(g, P, shape, spacing, pitch, offset):
    """Direct transcription of the independent modular tangent kernel's VALUE."""
    d, h, w = shape
    dx, dy, dz = spacing
    du, dv = pitch
    zz, yy, xx = torch.meshgrid(
        (torch.arange(d, dtype=P.dtype) - (d - 1) / 2) * dz,
        (torch.arange(h, dtype=P.dtype) - (h - 1) / 2) * dy,
        (torch.arange(w, dtype=P.dtype) - (w - 1) / 2) * dx, indexing="ij")
    xyz = torch.stack((xx, yy, zz), -1).reshape(-1, 3)
    src, mod, row, col = modular_arrays_torch(P, *offset)
    n = torch.linalg.cross(col, row)
    pmc = src - mod
    pmcn = (pmc * n).sum(-1)[:, None]
    r = xyz[None] - src[:, None]
    rn = (r * n[:, None]).sum(-1)
    ru, rv = (r * col[:, None]).sum(-1), (r * row[:, None]).sum(-1)
    length = -pmcn / rn
    nu, nv = g.shape[-1], g.shape[-2]
    ju = ((pmc * col).sum(-1)[:, None] + length * ru) / du + (nu - 1) / 2
    jv = ((pmc * row).sum(-1)[:, None] + length * rv) / dv + (nv - 1) / 2
    grid = torch.stack((2 * (ju + .5) / nu - 1, 2 * (jv + .5) / nv - 1), -1)[:, None]
    value = F.grid_sample(g[:, None], grid, align_corners=False, padding_mode="zeros")[:, 0, 0]
    weight = pmcn * torch.sqrt(length.square() * (ru.square() + rv.square()) + pmcn.square()) / rn.square()
    return (value * weight).sum(0).reshape(shape)


class GeometryTests(unittest.TestCase):
    def test_camera_value_and_rigid_gradient_match_modular_geometry(self):
        torch.manual_seed(21)
        nominal = cameras()
        theta = (torch.randn(2, 6, dtype=torch.float64) * .02).requires_grad_()
        projections = params_to_Pmot(theta, nominal)
        g = torch.randn(2, 11, 13, dtype=torch.float64)
        shape, spacing, pitch, offset = (5, 6, 7), (7., 7., 7.), (3., 4.), (4.2, -3.8)
        direct = rigid_vd_reference(g, projections, shape=shape, spacing=spacing, pitch=pitch, offset=offset)
        modular = modular_reference(g, projections, shape, spacing, pitch, offset)
        self.assertTrue(torch.allclose(direct, modular, atol=1e-11, rtol=1e-11))
        upstream = torch.randn(shape, dtype=torch.float64)
        grad1, = torch.autograd.grad((direct * upstream).sum(), theta, retain_graph=True)
        grad2, = torch.autograd.grad((modular * upstream).sum(), theta)
        self.assertTrue(torch.allclose(grad1, grad2, atol=1e-9, rtol=1e-10))


if __name__ == "__main__":
    unittest.main()
