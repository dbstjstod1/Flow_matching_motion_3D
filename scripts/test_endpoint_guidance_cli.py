"""CPU integration check for saved CQ500 endpoint volumes and trajectories."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch

from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
from fm3d.rigid_motion import params_to_Pmot, reprojection_error, zero_centre_gauge
from scripts import run_endpoint_guidance as runner


class EndpointGuidanceCliTests(TestCase):
    def test_native_cli_preserves_histories_and_scores_delivered_pair(self):
        cfg = ConeBeam3DConfig.thies(n_views=4)
        nominal = build_conebeam_orbit(cfg)
        vol = torch.arange(125, dtype=torch.float32).reshape(5, 5, 5)
        fdk = vol.flip((0,))
        gen = SimpleNamespace(P_nom=nominal, records=[{"patient": 283}], cfg=cfg, shape=vol.shape,
                              dx=1., dy=1., dz=1., fdk=Mock(return_value=fdk[None]))
        pose = torch.zeros(cfg.n_views, 6)
        pose[:, 2] = torch.arange(cfg.n_views) - 1.5
        history = torch.stack([i * pose for i in range(1, 6)])
        world = dict(gen=gen, ck={"iter": 500000}, gt3=vol, ca={"bridge": "linear"}, meas=vol.bool(),
                     spacing=(1., 1., 1.), theta_true=torch.zeros_like(pose), y=torch.zeros(1, 4, 2, 2))

        def score(image, gt, spacing, **kwargs):
            metrics = {"psnr_aligned": float(image.mean()), "ssim_aligned": .9}
            return (metrics, image) if kwargs.get("return_aligned") else metrics

        for rounds in (0, 2):
            with self.subTest(rounds=rounds), TemporaryDirectory() as tmp:
                out = Path(tmp) / "run"
                tail = torch.stack([4 * pose, 3 * pose])[:rounds]
                final_pose = tail[-1] if rounds else history[-1]
                final_image = vol + rounds
                result = dict(x_t=final_image, x0=torch.zeros_like(vol), before_refinement=vol,
                              theta=final_pose, theta_hist=history, refinement_theta_hist=tail,
                              endpoint_refinement_theta_hist=pose.new_empty(0, 4, 6),
                              fit_losses=[0.] * 5, endpoint_refinement_fit_losses=[],
                              refinement_fit_losses=[0.] * rounds)
                argv = ["runner", "--refinement-rounds", str(rounds), "--out", str(out)]
                with (
                    patch.object(sys, "argv", argv), patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch.cuda, "synchronize"), patch.object(runner, "build_world", return_value=world),
                    patch.object(runner, "reconstruct_rigid_endpoints", return_value=result),
                    patch.object(runner, "aligned_metrics", side_effect=score) as scorer,
                    patch.object(runner, "plot_comparison", side_effect=lambda path, *args: path.touch()),
                ):
                    runner.main()
                data = torch.load(out / "result.pt", weights_only=True)
                metrics = json.loads((out / "metrics.json").read_text())
                rpe = metrics["rpe_zero_centred_mm"]
                self.assertEqual(len(rpe["after_each_step"]), 5)
                self.assertEqual(len(rpe["after_refinement_round"]), rounds)
                self.assertEqual(rpe["final"], (rpe["after_refinement_round"] or rpe["after_each_step"])[-1])
                expected_rpe = reprojection_error(zero_centre_gauge(final_pose.double()),
                                                  world["theta_true"].double(), nominal.double(), gauge_iters=0)
                self.assertAlmostEqual(rpe["final"], expected_rpe["rpe_mm"])
                torch.testing.assert_close(data["theta_hist"], history)
                torch.testing.assert_close(data["refinement_theta_hist"], tail)
                torch.testing.assert_close(data["theta"], final_pose)
                torch.testing.assert_close(data["x_t"], final_image.half())
                torch.testing.assert_close(data["x_final"], fdk.half())
                self.assertIs(scorer.call_args_list[1].args[0], final_image)
                self.assertEqual(metrics["guided"]["psnr_aligned"], float(final_image.mean()))
                torch.testing.assert_close(gen.fdk.call_args.args[1], params_to_Pmot(final_pose, nominal)[None])


if __name__ == "__main__":
    main()
