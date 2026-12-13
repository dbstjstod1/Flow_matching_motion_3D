"""Public training/inference authorization with a real numerical forward mismatch."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from clinical.data import (GATE_SCHEMA, PURPOSE_GATE_SCHEMA, GATE_THRESHOLDS,
                           LEGACY_GATE_CHECKS, COMMON_GATE_CHECKS, PURPOSE_GATE_CHECKS,
                           GateError, require_gate, set_gate_purposes)
from clinical.gate import projection_comparison, run


class GatePurposeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "gate.json"
        self.sources = {"clinical/operator.py": "unchanged-operator"}
        self.source_patch = patch("clinical.data.operator_source_hashes", return_value=self.sources)
        self.source_patch.start()

    def tearDown(self):
        self.source_patch.stop()
        self.directory.cleanup()

    def report(self, purpose="training", scale=1.3):
        measured = torch.linspace(1., 3., 100, dtype=torch.float64).reshape(1, 10, 10)
        metrics = projection_comparison(scale * measured, measured, torch.ones_like(measured, dtype=torch.bool))
        checks = dict.fromkeys(PURPOSE_GATE_CHECKS["inference"], True)
        checks["projection_consistency"] = metrics["relative_rmse"] <= .25
        report = {"schema": PURPOSE_GATE_SCHEMA, "case_id": "normal-a", "data_fingerprint": "data-a",
                  "checks": checks, "projection_consistency": metrics,
                  "thresholds": dict(GATE_THRESHOLDS), "operator_source_hashes": self.sources}
        return set_gate_purposes(report, purpose)

    def save(self, report):
        self.path.write_text(json.dumps(report, allow_nan=False))

    def require(self, purpose):
        return require_gate(self.path, "normal-a", "data-a", purpose)

    def test_measured_mismatch_does_not_relabel_or_exclude_synthetic_training(self):
        report = self.report()
        self.assertAlmostEqual(report["projection_consistency"]["relative_rmse"], .3)
        self.assertFalse(report["checks"]["projection_consistency"])
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["permitted_purposes"], ["training"])
        self.assertEqual(report["purpose_evaluations"]["inference"]["status"], "blocked")
        self.save(report)
        self.assertEqual(self.require("training")["projection_consistency"], report["projection_consistency"])
        with self.assertRaisesRegex(GateError, "inference.*projection_consistency"):
            self.require("inference")

    def test_cli_status_is_for_requested_purpose_and_not_a_global_override(self):
        report = self.report(purpose="inference")
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["status_scope"], "requested_purpose")
        self.save(report)
        self.require("training")
        with self.assertRaisesRegex(GateError, "has not passed for inference"):
            self.require("inference")

    def test_every_other_required_failure_blocks_both_purposes(self):
        for name in COMMON_GATE_CHECKS:
            report = self.report(scale=1.)
            report["checks"][name] = False
            set_gate_purposes(report, "training")
            self.save(report)
            for purpose in ("training", "inference"):
                with self.subTest(check=name, purpose=purpose), self.assertRaisesRegex(GateError, name):
                    self.require(purpose)

    def test_bad_projection_data_cannot_be_waived_for_training(self):
        measured = torch.ones(100)
        valid = torch.ones(100, dtype=torch.bool)
        examples = [
            (torch.full((100,), float("nan")), measured, valid),
            (measured, torch.full((100,), float("inf")), valid),
            (measured, torch.zeros(100), valid),
            (measured, measured, torch.arange(100) < 94),
            (measured, measured, torch.zeros(100, dtype=torch.bool)),
        ]
        for prediction, observation, support in examples:
            with self.subTest(), self.assertRaises(ValueError):
                projection_comparison(prediction, observation, support)
        at_boundary = projection_comparison(measured, measured, torch.arange(100) < 95)
        self.assertAlmostEqual(at_boundary["valid_fraction"], .95, places=6)

    def test_report_requires_numeric_validity_evidence_not_only_true_flags(self):
        alterations = {"measured_valid_l2": 0., "valid_fraction": .94,
                       "measured_finite": False, "predicted_finite": False,
                       "relative_rmse": -1., "fitted_scale_applied": True}
        for field, value in alterations.items():
            report = self.report()
            report["projection_consistency"][field] = value
            set_gate_purposes(report, "training")
            self.save(report)
            with self.subTest(field=field), self.assertRaisesRegex(GateError, "projection_data_integrity"):
                self.require("training")
        report = self.report()
        del report["projection_consistency"]["measured_finite"]
        set_gate_purposes(report, "training")
        self.save(report)
        with self.assertRaisesRegex(GateError, "projection_data_integrity"):
            self.require("training")

    def test_declared_purposes_and_raised_threshold_do_not_override_evidence(self):
        report = self.report()
        report["permitted_purposes"].append("inference")
        self.save(report)
        with self.assertRaisesRegex(GateError, "purpose-specific"):
            self.require("inference")
        report = self.report()
        report["thresholds"]["projection_relative_rmse_max"] = 1.
        self.save(report)
        with self.assertRaisesRegex(GateError, "purpose-specific"):
            self.require("training")
        report = self.report()
        report["purpose_evaluations"]["training"]["required_checks"].remove("coordinate_convention")
        self.save(report)
        with self.assertRaisesRegex(GateError, "purpose-specific"):
            self.require("training")

    def test_execution_error_and_unknown_purpose_remain_blocked(self):
        report = self.report(scale=1.)
        report["error"] = "Interrupted geometry verification"
        set_gate_purposes(report, "training")
        self.save(report)
        for purpose in ("training", "inference"):
            with self.subTest(purpose=purpose), self.assertRaisesRegex(GateError, "execution error"):
                self.require(purpose)
        with self.assertRaisesRegex(GateError, "purpose must"):
            self.require("ignore_checks")

    def test_historical_v1_keeps_its_original_all_pass_contract(self):
        report = {"schema": GATE_SCHEMA, "case_id": "normal-a", "data_fingerprint": "data-a",
                  "status": "passed", "permitted_purposes": ["training", "inference"],
                  "checks": dict.fromkeys(LEGACY_GATE_CHECKS, True), "operator_source_hashes": self.sources}
        self.save(report)
        self.require("training")
        self.require("inference")
        report["checks"]["projection_consistency"] = False
        report["status"] = "blocked"
        report["permitted_purposes"] = []
        self.save(report)
        with self.assertRaisesRegex(GateError, "has not passed"):
            self.require("training")
        # Adding v2-looking declarations never upgrades an old blocked record.
        report["purpose_evaluations"] = self.report()["purpose_evaluations"]
        self.save(report)
        with self.assertRaisesRegex(GateError, "has not passed"):
            self.require("training")

    def test_new_purpose_contract_preserves_data_and_source_binding(self):
        report = self.report()
        self.save(report)
        with self.assertRaisesRegex(GateError, "fingerprint"):
            require_gate(self.path, "normal-a", "changed-data", "training")
        report["operator_source_hashes"] = {"clinical/operator.py": "old-source"}
        self.save(report)
        with self.assertRaisesRegex(GateError, "implementation changed"):
            self.require("training")


class GateRunPurposeTests(unittest.TestCase):
    def test_actual_gate_run_retains_mismatch_and_executes_derivative_before_training_pass(self):
        # A CPU mock of the deployed operator exercises gate control flow. This
        # does not certify CUDA physics; its numerical residual is genuinely 40%.
        reconstruction = torch.linspace(.001, .03, 64).reshape(4, 4, 4)
        observed = torch.ones(1, 10, 10)
        op = SimpleNamespace(volume_shape_zyx=(4, 4, 4), spacing_xyz_mm=(1., 1., 1.),
                             geometry_adapter=SimpleNamespace(verified=True, evidence={}),
                             valid_projection_mask=torch.ones_like(observed, dtype=torch.bool),
                             fdk=lambda _: reconstruction, project=lambda _: observed * 1.4,
                             describe=lambda: {"backend": "mock"})
        from clinical.data import ARRAY_KEYS
        sample = {"metadata": {"projection_geometry": {"scan_angle_degrees": 360},
                               "arrays": {name: {"npy_sha256": "payload"} for name in ARRAY_KEYS}},
                  "_paths": dict.fromkeys(ARRAY_KEYS, "mock-path")}
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=str(Path(directory) / "new-gate"), package="unused", case="normal-a",
                                   volume_bin=1, detector_bin=1, view_stride=1, backend="leap", device="cuda:0",
                                   fdk_mode="source_native", grid_policy="isotropic", convention=None,
                                   purpose="training")
            with patch("clinical.gate.load_case", return_value=sample), \
                    patch("clinical.gate.close_case"), \
                    patch("clinical.gate.case_fingerprint", return_value="data-a"), \
                    patch("clinical.gate.file_sha256", return_value="payload"), \
                    patch("clinical.gate.operator_source_hashes", return_value={"op": "same"}), \
                    patch("clinical.gate.build_operator", return_value=op), \
                    patch("clinical.gate.load_inputs", return_value={"projections": observed, "mask": op.valid_projection_mask}), \
                    patch("clinical.gate.physical_support_report", return_value={"full_support_preserved": True}), \
                    patch("clinical.gate.reference_overlap", return_value=(reconstruction.numpy(), reconstruction.numpy(), np.ones((4, 4, 4), bool))), \
                    patch("clinical.gate.save_montage"), \
                    patch("clinical.gate.gradient_probe", return_value={"passed": True}) as derivative, \
                    patch("clinical.gate.torch.cuda.is_available", return_value=True):
                report = run(args)
            derivative.assert_called_once()
            self.assertEqual(report["schema"], PURPOSE_GATE_SCHEMA)
            self.assertEqual(report["status"], "passed")
            self.assertAlmostEqual(report["projection_consistency"]["relative_rmse"], .4, places=6)
            self.assertFalse(report["checks"]["projection_consistency"])
            self.assertTrue(report["checks"]["projection_data_integrity"])
            self.assertEqual(report["purpose_evaluations"]["inference"]["status"], "blocked")
            saved = json.loads((Path(args.out) / "gate.json").read_text())
            self.assertEqual(saved, report)


if __name__ == "__main__":
    unittest.main()
