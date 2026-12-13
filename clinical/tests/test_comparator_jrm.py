"""CPU checks for the clinical adapter's physical and numerical contracts."""
import unittest

import torch

from clinical.comparators import jrm


class JRMClinicalTests(unittest.TestCase):
    def test_physical_intensity_roundtrip_with_orientation(self):
        mu = torch.linspace(0, jrm.MU_MAX, 64).reshape(4, 4, 4)
        for flip in (False, True):
            encoded = jrm.mu_to_prior(mu, flip)
            torch.testing.assert_close(jrm.prior_to_mu(encoded, zflip=flip), mu)
        self.assertEqual(float(jrm.mu_to_prior(torch.zeros(2, 2, 2)).min()), -1)

    def test_motion_inverse_and_identity_gradient(self):
        torch.manual_seed(3)
        pattern = torch.randn(7, 6)
        sampling = jrm.sampling_affine(pattern)
        inverse = jrm.motion_matrix(pattern)
        torch.testing.assert_close(sampling[:, :, :3] @ inverse[:, :3, :3],
                                   torch.eye(3).expand(7, 3, 3), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sampling[:, :, :3] @ inverse[:, :3, 3:] + sampling[:, :, 3:],
                                   torch.zeros(7, 3, 1), atol=1e-6, rtol=1e-6)
        zero = torch.zeros(7, 6, requires_grad=True)
        (jrm.motion_matrix(zero) * torch.randn(7, 4, 4)).sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())
        self.assertGreater(float(zero.grad.abs().sum()), 0)

    def test_wavelet_roundtrip_and_gradient(self):
        wt = jrm.wavelet("cpu")
        x = torch.randn(1, 1, 8, 8, 8, requires_grad=True)
        inverse = wt.transposed_transform(wt.transform(x))
        torch.testing.assert_close(inverse, x, atol=1e-6, rtol=1e-5)
        inverse.square().sum().backward()
        torch.testing.assert_close(x.grad, 2*x, atol=3e-6, rtol=1e-5)

    def test_released_schedule(self):
        ts, previous, _ = jrm.ddim_schedule(100)
        self.assertEqual((int(ts[0]), int(ts[-1])), (1, 991))
        self.assertEqual((int(previous[0]), int(previous[-1])), (0, 981))
        self.assertEqual(jrm.update_schedule(0, .03), (15, 10, 0, .5, .1))
        self.assertEqual(jrm.update_schedule(1, .03), (15, 10, 0, .001, .01))
        self.assertEqual(jrm.update_schedule(10, .03), (10, 5, .03, .001, .01))
        self.assertEqual(jrm.update_schedule(50, .03), (10, 5, .03, .0005, .001))
        with self.assertRaises(ValueError):
            jrm.ddim_schedule(1000)

    def test_ddim_exact_noise_identity(self):
        torch.manual_seed(7)
        x0, noise = torch.randn(2, 3), torch.randn(2, 3)
        a, ap = torch.tensor(.2), torch.tensor(.7)
        xt = a.sqrt()*x0 + (1-a).sqrt()*noise
        result = jrm.ddim_step(xt, x0, x0, a, ap)
        torch.testing.assert_close(result, ap.sqrt()*x0 + (1-ap).sqrt()*noise)

    def test_uneven_view_chunks_match_dense_loss_and_gradient(self):
        class LinearContext:
            def __init__(self):
                self.P_nom = torch.eye(4).expand(5, 4, 4)
                self.y = torch.randn(5, 2, 3)
                self.projection_mask = torch.rand(5, 2, 3) > .2
                self.matrix = torch.randn(5, 2, 3, 4)

            def project_views(self, mu, P, indices):
                return torch.einsum("vhwi,i->vhw", self.matrix[indices], mu)

        torch.manual_seed(17)
        ctx = LinearContext()
        x = torch.randn(4, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        mask = jrm._mask(ctx)
        streamed = jrm._data_backward(ctx, x, lambda: ctx.P_nom, mask, mask.sum(), 2)
        dense = ((ctx.project_views(y, ctx.P_nom, slice(None))-ctx.y).square()*mask).sum()/mask.sum()
        dense.backward()
        self.assertAlmostEqual(streamed, float(dense.detach()), places=5)
        torch.testing.assert_close(x.grad, y.grad)

    def test_disjoint_training_manifest_required(self):
        self.assertEqual(jrm.normal_ids(dict(normal_ids=["a"], motion_ids=["b"])), ["a"])
        with self.assertRaises(ValueError):
            jrm.normal_ids(dict(normal_ids=["a"], motion_ids=["a"]))

    def test_native_superior_first_default(self):
        args = jrm.parser().parse_args(["train", "--manifest", "m", "--output", "o"])
        self.assertFalse(args.prior_zflip)

    def test_actual_thirty_node_spline_identity_gradient(self):
        motion = jrm._motion_model(800, 30, "cpu")
        pattern = motion(None, sub_sample=True)
        self.assertEqual(pattern.shape, (800, 6))
        transformed = jrm.motion_matrix(pattern)
        torch.testing.assert_close(transformed, torch.eye(4).expand(800, 4, 4))
        (transformed * torch.randn_like(transformed)).sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in motion.parameters()))


if __name__ == "__main__":
    unittest.main()
