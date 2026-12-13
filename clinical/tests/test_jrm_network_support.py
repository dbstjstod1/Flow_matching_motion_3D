"""Known clean padding must match training without erasing diffusion noise."""
import unittest

import torch

from clinical.comparators import jrm


class JRMNetworkSupportTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(731)
        self.mask = torch.zeros(8, 8, 8, dtype=torch.bool)
        self.mask[1:6, 2:7, 1:7] = True
        self.wt = jrm.wavelet("cpu")

    def test_clean_support_matches_training_air_and_preserves_interior(self):
        image = torch.randn(1, 1, 8, 8, 8, requires_grad=True)
        constrained = jrm.enforce_network_support(image, self.mask)
        torch.testing.assert_close(constrained[0, 0][self.mask], image[0, 0][self.mask])
        self.assertTrue((constrained[0, 0][~self.mask] == -1).all())
        # The training conversion sends masked physical attenuation zero to -1.
        training = jrm.mu_to_prior(torch.zeros(8, 8, 8), zflip=False)
        torch.testing.assert_close(constrained[0, 0][~self.mask], training[0, 0][~self.mask])
        constrained.sum().backward()
        self.assertTrue((image.grad[0, 0][~self.mask] == 0).all())
        self.assertTrue((image.grad[0, 0][self.mask] == 1).all())

    def test_optional_prior_flip_transforms_support_with_the_image(self):
        image = torch.randn(1, 1, 8, 8, 8)
        normal = jrm.enforce_network_support(image, self.mask, zflip=False)
        flipped = jrm.enforce_network_support(image.flip(-3), self.mask, zflip=True)
        torch.testing.assert_close(flipped, normal.flip(-3))

    def test_ddim_padding_retains_exact_scheduled_noise(self):
        clean = jrm.enforce_network_support(torch.randn(1, 1, 8, 8, 8), self.mask)
        noise = torch.randn_like(clean)
        a = torch.tensor(.1)
        xt = self.wt.transform(a.sqrt() * clean + (1 - a).sqrt() * noise)
        for next_a in (.35, .6, .9, .9999):
            ap = torch.tensor(next_a)
            # Prior and data refinement may disagree inside the learned ROI;
            # their agreed known clean support must still keep the same noise
            # realization outside it through the linear wavelet/DDIM equations.
            prior = jrm.enforce_network_support(torch.randn_like(clean), self.mask)
            refined = jrm.enforce_network_support(torch.randn_like(clean), self.mask)
            xt = jrm.ddim_step(xt, self.wt.transform(refined),
                               self.wt.transform(prior), a, ap)
            decoded = self.wt.transposed_transform(xt)[0, 0]
            expected = -ap.sqrt() + (1 - ap).sqrt() * noise[0, 0]
            torch.testing.assert_close(decoded[~self.mask], expected[~self.mask],
                                       rtol=2e-5, atol=3e-6)
            # At every nonzero-noise step, the padding is not a hard clean -1.
            self.assertGreater(float(decoded[~self.mask].std()), .001)
            a = ap

    def test_known_support_maps_to_zero_physical_attenuation(self):
        image = jrm.enforce_network_support(torch.zeros(1, 1, 8, 8, 8), self.mask)
        mu = jrm.prior_to_mu(image, mask=None, zflip=False)
        self.assertTrue((mu[~self.mask] == 0).all())
        torch.testing.assert_close(mu[self.mask], torch.full_like(mu[self.mask], jrm.MU_MAX / 2))

    def test_full_image_prior_has_no_exterior_gradient_or_intensity_rescaling(self):
        # The expanded physical grid has nuisance anatomy beyond the trained
        # network ROI. Its image-domain prior must preserve normalized values
        # inside the ROI and must not pull the exterior toward padded air.
        support = self.mask

        class CroppedContext:
            def to_network(self, physical_mu):
                return physical_mu[1:9, 2:10, 3:11] * support

        full = torch.randn(1, 1, 10, 12, 14, requires_grad=True)
        network = jrm.network_image_from_full(full, CroppedContext())
        reference = jrm.enforce_network_support(full[:, :, 1:9, 2:10, 3:11], support)
        torch.testing.assert_close(network, reference, rtol=1e-5, atol=3e-7)
        target = jrm.enforce_network_support(torch.randn_like(network), support)
        penalty = (network - target).square().mean()
        penalty.backward()
        expected = torch.zeros_like(full)
        expected[:, :, 1:9, 2:10, 3:11] = 2 * (reference.detach() - target) / target.numel()
        torch.testing.assert_close(full.grad, expected, rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(jrm.network_image_from_full(full.detach(), CroppedContext(), True),
                                   network.detach().flip(-3), rtol=1e-5, atol=3e-7)


if __name__ == "__main__":
    unittest.main()
