"""Native actual-motion monitoring contracts without GPU or clinical payloads."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from clinical.data import file_sha256
from clinical.model import CHECKPOINT_FORMAT, ModelConfig, build_model
from clinical.monitor_eval import (INPUT_FORMAT, PROGRESS_FORMAT, attenuation_change_metrics,
    canonical_sha256, evaluate_snapshot, evaluation_due, evaluation_identity,
    integrate_prior, load_monitor_input, require_checkpoint_domains,
    require_fixed_json, snapshot_checkpoint)
from clinical.roi import ClinicalROI


def fixture():
    mask = np.ones((8, 8, 8), dtype=bool)
    mask[:, :2] = False
    roi = ClinicalROI((8, 8, 8), (1., 1., 1.), (0, 8), mask,
                      (8, 8, 8), (1., 1., 1.))
    acquisition = {"volume_shape_zyx": [8, 8, 8], "spacing_xyz_mm": [1., 1., 1.]}
    payload = {"schema_version": INPUT_FORMAT, "case_id": "actual-motion",
               "case_fingerprint": {"volume": "sha"},
               "initial_roi_mu": roi.mask.float() * .02,
               "fov_mask": roi.mask, "spacing_zyx_mm": [1., 1., 1.],
               "prior_domain": roi.prior_domain, "acquisition_domain": acquisition,
               "source_provenance": {"purpose": "prior_only_qualitative_monitor",
                                     "reconstruction_validated": True,
                                     "gate_report_sha256": "gate-sha",
                                     "operator_source_hashes": {"operator": "source-sha"}}}
    config = ModelConfig(mu_scale=.02, patch=8, base=8, ch_mults=(1,), num_res_blocks=1)
    source = {"cases": ["normal-a"]}
    provenance = {"method": "data_tangent_analytic", "split_sha256": "split-sha",
                  "bridge_source_kind": "online_operator", "online_source_provenance": source,
                  "online_source_sha256": canonical_sha256(source),
                  "training_case_ids": ["normal-a"], "acquisition_domains": [acquisition],
                  "network_domain_kind": "native_roi", "prior_domains": [roi.prior_domain],
                  "roi_implementation_sha256": file_sha256(Path(__file__).parents[1] / "roi.py")}
    checkpoint = {"format": CHECKPOINT_FORMAT, "model_config": config.__dict__,
                  "state_dict": build_model(config).state_dict(), "step": 735,
                  "smoke_only": False, "weights_kind": "ema", "provenance": provenance}
    return payload, config, checkpoint


class MonitorEvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.payload, self.config, self.checkpoint = fixture()

    def test_input_rejects_changed_mask_nonzero_outside_and_missing_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.pt"
            torch.save(self.payload, path)
            loaded = load_monitor_input(path)
            self.assertEqual(loaded["initial_roi_mu"].shape, (8, 8, 8))
            for mutation, message in (("outside", "zero attenuation"), ("mask", "mask shape/hash"),
                                      ("proof", "preparation provenance"), ("spacing", "Display spacing")):
                payload = deepcopy(self.payload)
                if mutation == "outside":
                    payload["initial_roi_mu"][0, 0, 0] = 1.
                elif mutation == "mask":
                    payload["fov_mask"][0, 0, 0] = True
                elif mutation == "proof":
                    payload["source_provenance"]["reconstruction_validated"] = False
                else:
                    payload["spacing_zyx_mm"] = [1., 1., 2.]
                torch.save(payload, path)
                with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, message):
                    load_monitor_input(path)

    def test_checkpoint_domains_ema_and_training_exclusion(self):
        require_checkpoint_domains(self.payload, self.checkpoint, self.config)
        for mutation, message in (("acquisition", "outside"), ("prior", "ROI/FOV"),
                                  ("ema", "EMA"), ("train", "normal training cohort")):
            checkpoint = deepcopy(self.checkpoint)
            if mutation == "acquisition":
                checkpoint["provenance"]["acquisition_domains"][0]["spacing_xyz_mm"] = [2., 2., 2.]
            elif mutation == "prior":
                checkpoint["provenance"]["prior_domains"][0]["saved_z_half_open"] = [1, 8]
            elif mutation == "ema":
                checkpoint["weights_kind"] = "raw"
            else:
                checkpoint["provenance"]["training_case_ids"].append("actual-motion")
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, message):
                require_checkpoint_domains(self.payload, checkpoint, self.config)

    def test_domain_shift_override_is_explicit_and_keeps_network_contract(self):
        shifted = deepcopy(self.payload)
        shifted["acquisition_domain"] = {"volume_shape_zyx": [8, 8, 8], "spacing_xyz_mm": [1.2, 1.2, 1.2]}
        with self.assertRaisesRegex(ValueError, "outside the checkpoint training domain"):
            require_checkpoint_domains(shifted, self.checkpoint, self.config)
        with self.assertRaisesRegex(ValueError, "requires a monitor input prepared"):
            require_checkpoint_domains(shifted, self.checkpoint, self.config, allow_shift=True)
        shifted["domain_shift"] = {"override_requested": True}
        with self.assertRaisesRegex(ValueError, "pass the same flag"):
            require_checkpoint_domains(shifted, self.checkpoint, self.config)
        report = require_checkpoint_domains(shifted, self.checkpoint, self.config, allow_shift=True)
        self.assertTrue(report["domain_shift"])
        self.assertIn("spacing_xyz_mm", report["domain_comparisons"][0]["differences"])
        # A different FOV mask / spacing is tolerated under the override, a different policy is not.
        mask = np.ones((8, 8, 8), dtype=bool)
        mask[:, :3] = False
        other = ClinicalROI((8, 8, 8), (1.2, 1.2, 1.2), (0, 8), mask, (8, 8, 8), (1.2, 1.2, 1.2))
        shifted["prior_domain"] = other.prior_domain
        report = require_checkpoint_domains(shifted, self.checkpoint, self.config, allow_shift=True)
        self.assertEqual(set(report["prior_domain_differences"][0]["differences"]), {"mask_payload_sha256", "spacing_xyz_mm"})
        lowpass = ClinicalROI((8, 8, 8), (1.2, 1.2, 1.2), (0, 8), mask, (8, 8, 8), (1.2, 1.2, 1.2), lowpass_sigma_mm=0.6)
        shifted["prior_domain"] = lowpass.prior_domain
        with self.assertRaisesRegex(ValueError, "still requires the trained ROI policy"):
            require_checkpoint_domains(shifted, self.checkpoint, self.config, allow_shift=True)

    def test_native_euler_steps_fov_zero_and_no_ground_truth_metric(self):
        seen = []
        def velocity(model, config, volume, t, dt, **kwargs):
            self.assertEqual(tuple(volume.shape), (8, 8, 8))
            self.assertEqual(int(torch.count_nonzero(volume[~self.payload["fov_mask"]])), 0)
            seen.append((t, dt, kwargs["batch"]))
            return volume + dt * .004
        with patch("clinical.monitor_eval.prior_step", side_effect=velocity):
            final = integrate_prior(None, self.config, self.payload["initial_roi_mu"],
                                    self.payload["fov_mask"], ode_steps=4, batch=2)
        self.assertEqual(seen, [(0., .25, 2), (.25, .25, 2), (.5, .25, 2), (.75, .25, 2)])
        self.assertEqual(int(torch.count_nonzero(final[~self.payload["fov_mask"]])), 0)
        metrics = attenuation_change_metrics(self.payload["initial_roi_mu"], final, self.payload["fov_mask"])
        self.assertAlmostEqual(metrics["eval/severe_motion/change_rmse_mu"], .004, places=7)
        self.assertFalse(any("psnr" in key or "ssim" in key for key in metrics))

    def test_nonfinite_prior_output_rejected(self):
        with patch("clinical.monitor_eval.prior_step", return_value=torch.full((8, 8, 8), float("nan"))):
            with self.assertRaisesRegex(FloatingPointError, "non-finite"):
                integrate_prior(None, self.config, self.payload["initial_roi_mu"],
                                self.payload["fov_mask"], ode_steps=2, batch=2)

    def test_snapshot_keeps_open_inode_when_training_replaces_path(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "latest.pt"
            source.write_bytes(b"old-checkpoint")
            replacement = Path(directory) / "next.pt"
            replacement.write_bytes(b"new-checkpoint")
            def replace_then_copy(reader, writer, **kwargs):
                os.replace(replacement, source)
                writer.write(reader.read())
            with patch("clinical.monitor_eval.shutil.copyfileobj", side_effect=replace_then_copy):
                snapshot, digest = snapshot_checkpoint(source, Path(directory) / "snapshots")
            self.assertEqual(snapshot.read_bytes(), b"old-checkpoint")
            self.assertEqual(source.read_bytes(), b"new-checkpoint")
            self.assertEqual(digest, file_sha256(snapshot))

    def test_due_handles_first_checkpoint_threshold_resume_and_stale_steps(self):
        self.assertTrue(evaluation_due(735, set(), 10000))
        self.assertFalse(evaluation_due(735, {735}, 10000))
        self.assertFalse(evaluation_due(500, {735}, 10000))
        self.assertFalse(evaluation_due(9999, {735}, 10000))
        self.assertTrue(evaluation_due(10000, {735}, 10000))
        self.assertFalse(evaluation_due(12000, {735, 10000}, 10000))
        self.assertTrue(evaluation_due(20000, {735, 10000}, 10000))

    def test_fixed_identity_blocks_input_or_protocol_changes(self):
        identity = evaluation_identity(self.payload, "input-sha", ode_steps=20, batch=2, slices_zyx=None)
        self.assertEqual(identity["slices_zyx"], [4, 4, 4])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "identity.json"
            require_fixed_json(path, identity, "Input/protocol")
            require_fixed_json(path, identity, "Input/protocol")
            with self.assertRaisesRegex(ValueError, "changed"):
                require_fixed_json(path, dict(identity, ode_steps=10), "Input/protocol")

    def test_complete_evaluation_png_contract_idempotence_and_failure_status(self):
        identity = evaluation_identity(self.payload, "input-sha", ode_steps=2, batch=2, slices_zyx=None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            original = Path(directory) / "latest.pt"
            torch.save(self.checkpoint, original)
            snapshot, digest = snapshot_checkpoint(original, output)
            with patch("clinical.monitor_eval.prior_step", side_effect=lambda m, c, x, t, dt, **kw: x + dt * .002):
                report = evaluate_snapshot(snapshot, digest, self.payload, output, identity, device="cpu")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["step"], 735)
            self.assertFalse(report["ground_truth_available"])
            self.assertFalse(report["motion_parameters_estimated"])
            self.assertEqual(report["images"], {"eval/severe_motion/comparison": "comparison.png"})
            case_dir = output / "step_0000735"
            self.assertTrue((case_dir / "comparison.png").is_file())
            self.assertTrue((case_dir / "progress_ode_01.png").is_file())
            progress = json.loads((case_dir / "progress_ode_01.json").read_text())
            self.assertEqual(progress["format"], PROGRESS_FORMAT)
            self.assertEqual(progress["status"], "partial")
            self.assertEqual(progress["ode_completed"], 1)
            self.assertEqual(progress["total_ode_steps"], 2)
            self.assertEqual(progress["images"],
                             {"eval/severe_motion/progress_ode_01": "progress_ode_01.png"})
            self.assertEqual(json.loads((case_dir / "report.json").read_text())["status"], "completed")
            snapshot, digest = snapshot_checkpoint(original, output)
            with patch("clinical.monitor_eval.prior_step") as updater:
                second = evaluate_snapshot(snapshot, digest, self.payload, output, identity, device="cpu")
            updater.assert_not_called()
            self.assertEqual(second["checkpoint_sha256"], report["checkpoint_sha256"])
            failed_output = Path(directory) / "failed"
            snapshot, digest = snapshot_checkpoint(original, failed_output)
            with patch("clinical.monitor_eval.prior_step", side_effect=RuntimeError("test GPU failure")):
                with self.assertRaisesRegex(RuntimeError, "test GPU failure"):
                    evaluate_snapshot(snapshot, digest, self.payload, failed_output, identity, device="cpu")
            failure = json.loads((failed_output / "step_0000735" / "report.json").read_text())
            self.assertEqual(failure["status"], "failed")
            self.assertEqual(failure["images"], {})

    def test_partial_publication_occurs_only_after_complete_png_and_keeps_main_running(self):
        identity = evaluation_identity(self.payload, "input-sha", ode_steps=2, batch=2, slices_zyx=None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            original = Path(directory) / "latest.pt"
            torch.save(self.checkpoint, original)
            snapshot, digest = snapshot_checkpoint(original, output)
            case_dir = output / "step_0000735"
            seen = []
            def fake_png(path, *args, **kwargs):
                path = Path(path)
                if path.name == "progress_ode_01.png":
                    self.assertFalse(path.with_suffix(".json").exists())
                    self.assertEqual(json.loads((case_dir / "report.json").read_text())["status"], "running")
                    seen.append("png-start")
                path.write_bytes(b"completed-png-fixture")
            import clinical.monitor_eval as monitor_eval
            publish = monitor_eval.atomic_json
            def checked_publish(path, value):
                if Path(path).name == "progress_ode_01.json":
                    self.assertEqual((case_dir / "progress_ode_01.png").read_bytes(), b"completed-png-fixture")
                    self.assertEqual(json.loads((case_dir / "report.json").read_text())["status"], "running")
                    seen.append("partial-published")
                return publish(path, value)
            with patch("clinical.monitor_eval.prior_step", side_effect=lambda m, c, x, t, dt, **kw: x), \
                    patch("clinical.monitor_eval.comparison_png", side_effect=fake_png), \
                    patch("clinical.monitor_eval.atomic_json", side_effect=checked_publish):
                evaluate_snapshot(snapshot, digest, self.payload, output, identity, device="cpu")
            self.assertEqual(seen, ["png-start", "partial-published"])

    def test_retry_preserves_published_partial_png_and_json(self):
        identity = evaluation_identity(self.payload, "input-sha", ode_steps=2, batch=2, slices_zyx=None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            original = Path(directory) / "latest.pt"
            torch.save(self.checkpoint, original)
            snapshot, digest = snapshot_checkpoint(original, output)
            steps = [self.payload["initial_roi_mu"].clone(), RuntimeError("interrupted after partial")]
            with patch("clinical.monitor_eval.prior_step", side_effect=steps):
                with self.assertRaisesRegex(RuntimeError, "interrupted after partial"):
                    evaluate_snapshot(snapshot, digest, self.payload, output, identity, device="cpu")
            case_dir = output / "step_0000735"
            partial_path = case_dir / "progress_ode_01.json"
            png_path = case_dir / "progress_ode_01.png"
            before = (partial_path.read_bytes(), png_path.read_bytes(), png_path.stat().st_mtime_ns)
            snapshot, digest = snapshot_checkpoint(original, output)
            with patch("clinical.monitor_eval.prior_step", side_effect=lambda m, c, x, t, dt, **kw: x):
                report = evaluate_snapshot(snapshot, digest, self.payload, output, identity, device="cpu")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(before, (partial_path.read_bytes(), png_path.read_bytes(), png_path.stat().st_mtime_ns))


if __name__ == "__main__":
    unittest.main()
