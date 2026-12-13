"""Tiny CPU fixtures exercise acceptance, known failures, and JSON on failure."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from clinical.tests import gate_jrm_normal_stability as gate


class JRMNormalStabilityGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.case = "normal_fixture"
        training = self.root / "training"
        self.cache = training / "normal_fdk_cache" / (self.case+".pt")
        self.cache.parent.mkdir(parents=True)
        self.checkpoint = training / "model_state_dict.pth"
        self.checkpoint.write_bytes(b"trusted training checkpoint fixture")
        self.manifest = self.root / "manifest.json"
        manifest = dict(normal_ids=[self.case], motion_ids=[])
        self.manifest.write_text(json.dumps(manifest))
        self.reference = np.full((4, 4, 4), .02, dtype=np.float32)
        torch.save(dict(case_id=self.case, mu=torch.from_numpy(self.reference),
                        mask=torch.ones(4, 4, 4),
                        manifest_sha256=gate.hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()),
                   self.cache)
        self.report_path = self.root / "report.json"
        self.report = dict(status="completed", stage="infer", case_id=self.case, outer_step=100,
                           network_shape=[4, 4, 4], volume_shape=[4, 4, 4],
                           provenance=dict(checkpoint_sha256=gate.sha256(self.checkpoint),
                                           manifest_sha256=gate.sha256(self.manifest),
                                           config=dict(steps=100, case_id=self.case, checkpoint=str(self.checkpoint),
                                                       manifest=str(self.manifest))), outputs={})
        self.write_array("volume_mu", self.reference.copy())
        self.write_array("dc_volume_mu", self.reference.copy())
        self.write_array("theta_hat_mm_rad", np.zeros((3, 6), dtype=np.float32))
        self.write_array("projection_matrices", np.zeros((3, 3, 4), dtype=np.float32))
        self.write_report()

    def tearDown(self):
        self.temp.cleanup()

    def write_array(self, name, array):
        path = self.root / (name+".npy")
        np.save(path, array)
        self.report["outputs"][name] = dict(file=path.name, sha256=gate.sha256(path))

    def write_report(self):
        self.report_path.write_text(json.dumps(self.report))

    def run_gate(self):
        self.write_report()
        return gate.evaluate(self.report_path, self.cache)

    def test_valid_completed_normal_passes(self):
        result = self.run_gate()
        self.assertTrue(result["passed"], result["failed_checks"])

    def test_translation_uses_vector_norm_not_individual_components(self):
        pose = np.zeros((3, 6), dtype=np.float32)
        pose[1, :2] = 4
        self.write_array("theta_hat_mm_rad", pose)
        result = self.run_gate()
        self.assertIn("translation_gross_stability", result["failed_checks"])

    def test_rotation_threshold_and_configurable_override(self):
        pose = np.zeros((3, 6), dtype=np.float32)
        pose[0, 3] = np.deg2rad(6.)
        self.write_array("theta_hat_mm_rad", pose)
        result = self.run_gate()
        self.assertIn("rotation_gross_stability", result["failed_checks"])
        self.assertTrue(gate.evaluate(self.report_path, self.cache, max_rotation_deg=7.)["passed"])

    def test_bright_plateau_and_prior_distortion_fail_independently(self):
        self.write_array("dc_volume_mu", np.full_like(self.reference, .055))
        self.write_array("volume_mu", np.full_like(self.reference, .032))
        result = self.run_gate()
        for name in ("dc_upper_plateau_gross_stability", "prior_gross_rmse", "dc_gross_rmse"):
            self.assertIn(name, result["failed_checks"])

    def test_modified_artifact_and_short_run_fail(self):
        (self.root / "dc_volume_mu.npy").write_bytes(b"tampered")
        self.report["outer_step"] = 10
        self.report["status"] = "diagnostic_completed"
        result = self.run_gate()
        self.assertIn("dc_volume_mu_sha256", result["failed_checks"])
        self.assertIn("completed_100_step_inference", result["failed_checks"])

    def test_checkpoint_mismatch_and_nonfinite_pose_fail(self):
        different = self.root / "different_checkpoint.pth"
        different.write_bytes(b"different checkpoint")
        self.report["provenance"]["config"]["checkpoint"] = str(different)
        self.report["provenance"]["checkpoint_sha256"] = gate.sha256(different)
        pose = np.zeros((3, 6), dtype=np.float32)
        pose[0, 0] = np.nan
        self.write_array("theta_hat_mm_rad", pose)
        result = self.run_gate()
        self.assertIn("checkpoint_matches_report_and_normal_training", result["failed_checks"])
        self.assertIn("theta_hat_mm_rad_finite_float", result["failed_checks"])

    def test_missing_input_still_writes_failed_json_and_returns_nonzero(self):
        output = self.root / "nested" / "gate.json"
        with redirect_stdout(io.StringIO()):
            code = gate.main(["--report", str(self.root / "missing.json"), "--normal-cache", str(self.cache),
                              "--output", str(output)])
        self.assertEqual(code, 1)
        result = json.loads(output.read_text())
        self.assertEqual(result["status"], "failed")
        self.assertIn("input_or_evaluation_error", result["failed_checks"])

    def test_invalid_nonfinite_threshold_still_writes_json(self):
        output = self.root / "invalid_threshold.json"
        with redirect_stdout(io.StringIO()):
            code = gate.main(["--report", str(self.report_path), "--normal-cache", str(self.cache),
                              "--output", str(output), "--max-rmse-mu", "nan"])
        self.assertEqual(code, 1)
        self.assertIn("thresholds_valid", json.loads(output.read_text())["failed_checks"])


if __name__ == "__main__":
    unittest.main()
