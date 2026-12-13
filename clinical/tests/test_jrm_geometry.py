"""CPU contracts for the expanded JRM support adapter."""
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from clinical.comparators.jrm_geometry import ExtendedJRMContext,contiguous_view_range


class MaskROI:
    def __init__(self,mask):
        self.mask = mask
    def lift_delta(self,delta):
        return delta*self.mask
    def extract(self,image):
        return image*self.mask


def context():
    ctx = ExtendedJRMContext.__new__(ExtendedJRMContext)
    mask = torch.zeros((3,4,5),dtype=torch.bool);mask[1:,1:3,1:4]=True
    ctx.roi = MaskROI(mask)
    ctx.padding=(2,2,2,2,1,1)
    ctx.native_slices=(slice(1,4),slice(2,6),slice(2,7))
    ctx.op=SimpleNamespace(volume_shape_zyx=(5,8,9))
    ctx.initial_net_mu=torch.zeros(mask.shape)
    ctx.full_roi_mask=F.pad(mask,ctx.padding)
    ctx.exterior_mask=~ctx.full_roi_mask
    ctx.initial_full_mu=torch.ones((5,8,9))*.02
    return ctx


class GeometryTests(unittest.TestCase):
    def test_integer_center_and_mask_mapping(self):
        ctx=context();net=torch.arange(60,dtype=torch.float32).reshape(3,4,5)
        image=ctx.from_network(net)
        self.assertTrue(torch.equal(image[ctx.native_slices],net*ctx.roi.mask))
        self.assertTrue(torch.equal(ctx.to_network(image),net*ctx.roi.mask))

    def test_exterior_and_roi_gradients_are_disjoint(self):
        ctx=context();net=torch.full((3,4,5),.03,requires_grad=True)
        exterior=torch.full((5,8,9),.01,requires_grad=True)
        full=ctx.compose_image(net,exterior)
        self.assertTrue(torch.allclose(full[ctx.full_roi_mask],torch.full_like(full[ctx.full_roi_mask],.03)))
        self.assertTrue(torch.allclose(full[ctx.exterior_mask],torch.full_like(full[ctx.exterior_mask],.01)))
        full.sum().backward()
        self.assertTrue(torch.equal(net.grad,ctx.roi.mask.float()))
        self.assertTrue(torch.equal(exterior.grad,ctx.exterior_mask.float()))

    def test_lift_extract_adjoint_identity(self):
        ctx=context();net=torch.randn(3,4,5);full=torch.randn(5,8,9)
        self.assertTrue(torch.allclose((ctx.from_network(net)*full).sum(),
                                      (net*ctx.to_network(full)).sum(),atol=2e-6))

    def test_view_chunk_contract(self):
        self.assertEqual(contiguous_view_range(slice(12,25),30),(12,25))
        self.assertEqual(contiguous_view_range(torch.arange(25,30),30),(25,30))
        for indices in ([0,2],[30],[],[1.0,2.0],[-1,0]):
            with self.assertRaises(ValueError):contiguous_view_range(indices,30)


if __name__ == '__main__':
    unittest.main()
