"""Learning/inference contracts, leakage guards, and differentiable motion fit."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from clinical.infer import fdk_data_step, motion_from_knots, projection_loss, refine_motion
from clinical.model import (ModelConfig, build_model, inference_domain_report,
                            load_checkpoint, require_domain, save_checkpoint)
from clinical.train import validate_split


def split(cases, development_only=False):
    return {"schema": "clinical_fm3d.split.v1", "development_only": development_only, "cases": cases}


def test_patient_group_leakage_rejected():
    plan = split([{"case_id": "a", "split": "train", "patient_group_id": "p1"},
                  {"case_id": "b", "split": "val", "patient_group_id": "p1"}])
    with unittest.TestCase().assertRaisesRegex(ValueError, "crosses splits"):
        validate_split(plan)


def test_unknown_groups_are_explicitly_development_only():
    cases = [{"case_id": "a", "split": "train", "patient_group_id": None},
             {"case_id": "b", "split": "test", "patient_group_id": None}]
    assert len(validate_split(split(cases, development_only=True))) == 2
    with unittest.TestCase().assertRaisesRegex(ValueError, "Patient groups"):
        validate_split(split(cases))
    cases[1]["split"] = "val"
    with unittest.TestCase().assertRaisesRegex(ValueError, "Development-only"):
        validate_split(split(cases, development_only=True))


def test_legacy_and_smoke_weights_rejected(tmp_path):
    legacy = tmp_path / "legacy.pt"
    torch.save({"state_dict": {}}, legacy)
    with unittest.TestCase().assertRaisesRegex(ValueError, "legacy/CQ500"):
        load_checkpoint(legacy)
    config = ModelConfig(mu_scale=0.02, patch=8, base=8, ch_mults=(1, 2), num_res_blocks=1)
    model = build_model(config)
    path = tmp_path / "smoke.pt"
    save_checkpoint(path, model, config, provenance={}, step=1, smoke_only=True)
    with unittest.TestCase().assertRaisesRegex(ValueError, "smoke-only"):
        load_checkpoint(path)
    with unittest.TestCase().assertRaises(FileExistsError):
        save_checkpoint(path, model, config, provenance={}, step=1, smoke_only=True)


def test_motion_bounds_and_fixed_gauge_have_finite_gradients():
    controls = torch.randn(5, 6, requires_grad=True)
    theta = motion_from_knots(controls, 21, trans_mm_p2p=4, rot_deg_p2p=6)
    assert torch.equal(theta[0], torch.zeros(6))
    assert theta[:, :3].abs().max() <= 2
    assert torch.rad2deg(theta[:, 3:]).abs().max() <= 3
    theta.square().mean().backward()
    assert torch.isfinite(controls.grad).all() and controls.grad.abs().sum() > 0


class ToyOperator:
    """Small differentiable stand-in used only to test optimizer control flow."""
    supports_geometry_grad = True

    def __init__(self, views=9):
        self.P_nom = torch.eye(3, 4)[None].repeat(views, 1, 1)

    def project(self, volume, P=None):
        matrix = self.P_nom if P is None else P
        return volume + matrix[:, 0, 3, None, None]

    def fdk(self, projections, P=None):
        return projections


def test_motion_optimizer_and_data_step_reduce_measured_residual():
    op = ToyOperator()
    volume = torch.ones(9, 2, 2)
    measured = volume + torch.linspace(0, 0.6, 9)[:, None, None]
    mask = torch.ones_like(measured)
    controls = torch.zeros(2, 6)
    optimized, trace = refine_motion(op, volume, measured, mask, controls, iters=15,
                                    lr=0.1, trans_mm_p2p=2, rot_deg_p2p=0, smoothness=0)
    assert min(trace) < trace[0] * 0.1
    assert optimized.abs().sum() > 0
    corrected, report = fdk_data_step(op, volume, measured, mask, op.P_nom, step=0.5)
    assert report["mse_after"] < report["mse_before"]
    assert projection_loss(corrected, measured, mask) < projection_loss(volume, measured, mask)


def test_intensity_tangent_map_has_no_offset():
    config = ModelConfig(mu_scale=0.02, mu_offset=0.01)
    x = torch.tensor([0.0, 0.01, 0.04])
    torch.testing.assert_close(config.from_net(config.to_net(x)), x)
    torch.testing.assert_close(config.tangent_to_net(x), x / 0.02)


class LearningTests(unittest.TestCase):
    test_patient_groups = staticmethod(test_patient_group_leakage_rejected)
    test_development_split = staticmethod(test_unknown_groups_are_explicitly_development_only)
    test_motion_bounds = staticmethod(test_motion_bounds_and_fixed_gauge_have_finite_gradients)
    test_motion_and_correction = staticmethod(test_motion_optimizer_and_data_step_reduce_measured_residual)
    test_intensity = staticmethod(test_intensity_tangent_map_has_no_offset)

    def test_checkpoint_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            test_legacy_and_smoke_weights_rejected(Path(directory))

    def test_inference_domain_rejects_unvalidated_spacing_and_sampling(self):
        domain = {"spacing_xyz_mm": [.391113, .391113, .383301],
                  "detector_pitch_uv_mm": [.304, .304], "scan_angle_degrees": 360,
                  "detector_bin": 1}
        rounded = dict(domain, spacing_xyz_mm=[.391406, .391406, .383594])
        require_domain(rounded, [domain])
        with self.assertRaisesRegex(ValueError, "outside"):
            require_domain(dict(domain, spacing_xyz_mm=[.312891, .312891, .273438]), [domain])
        with self.assertRaisesRegex(ValueError, "outside"):
            require_domain(dict(domain, detector_bin=2), [domain])

    def test_explicit_domain_shift_records_all_differences(self):
        trained = {"spacing_xyz_mm": [.39, .39, .38], "view_count": 720, "detector_bin": 1}
        candidate = dict(trained, spacing_xyz_mm=[.31, .31, .27], view_count=576)
        with self.assertRaisesRegex(ValueError, "outside"):
            inference_domain_report(candidate, [trained])
        report = inference_domain_report(candidate, [trained], allow_shift=True)
        self.assertTrue(report["domain_shift"])
        self.assertEqual(set(report["domain_comparisons"][0]["differences"]),
                         {"spacing_xyz_mm", "view_count"})
        self.assertEqual(report["domain_comparisons"][0]["differences"]["view_count"],
                         {"inference": 576, "training": 720})
        self.assertEqual(report["heldout_generalization_claim"], "not established")

    def test_domain_shift_override_cannot_bypass_reconstruction_gate(self):
        from clinical.data import GateError
        from clinical.infer import run_inference

        args = SimpleNamespace(ode_steps=1, motion_iters=1, knots=2, patch_batch=1,
                               trans_mm_p2p=1, rot_deg_p2p=1, motion_lr=.01,
                               motion_smoothness=0, dc_step=.25, prior_only=False,
                               package="unused", case="case-a", gate="unused.json",
                               allow_domain_shift=True)
        with patch("clinical.data.load_case", return_value={}), \
                patch("clinical.data.case_fingerprint", return_value="test"), \
                patch("clinical.data.require_gate", side_effect=GateError("blocked reconstruction")), \
                patch("clinical.data.close_case") as closer, \
                patch("clinical.infer.load_checkpoint") as loader:
            with self.assertRaisesRegex(GateError, "blocked reconstruction"):
                run_inference(args)
            loader.assert_not_called()
            closer.assert_called_once_with({})


if __name__ == "__main__":
    unittest.main()
