"""Public misuse scenarios for clinical reconstruction readiness and data binding."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from clinical.data import (GATE_SCHEMA, GateError, case_fingerprint, file_sha256,
                           operator_source_hashes, require_gate)
from clinical.gate import comparison
from clinical.model import CACHE_FORMAT
from clinical.runtime import reference_overlap


class ClinicalGateBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        metadata_path = self.root / "metadata.json"
        metadata_path.write_text('{"case_id":"case-a","review":0}\n')
        array_path = self.root / "volume.npy"
        np.save(array_path, np.arange(64, dtype=np.float32).reshape(4, 4, 4))
        self.sample = {"case_id": "case-a", "label": 0, "metadata": {},
                       "_paths": {"metadata": str(metadata_path), "volume": str(array_path)}}
        self.fingerprint = case_fingerprint(self.sample)
        self.report_path = self.root / "gate.json"

    def tearDown(self):
        self.directory.cleanup()

    def report(self, *, passed=True):
        # This fixture models a complete readiness report, not a computed pass.
        return {
            "schema": GATE_SCHEMA, "case_id": "case-a", "data_fingerprint": self.fingerprint,
            "status": "passed" if passed else "blocked",
            "permitted_purposes": ["training", "inference"] if passed else [],
            "blockers": [] if passed else ["Native detector convention is unresolved"],
            "checks": {"payload_integrity": True, "coordinate_convention": True,
                       "native_reference_agreement": True, "full_volume_support": True,
                       "projection_consistency": True, "leap_cuda_backend": True,
                       "operator_geometry_gradient": True, "full_acquisition": True,
                       "full_scan_supported": True, "operator_sources_stable": True},
            "operator_source_hashes": operator_source_hashes(),
        }

    def save_report(self, report):
        self.report_path.write_text(json.dumps(report))

    def test_packaging_integrity_cannot_authorize_reconstruction(self):
        self.save_report({"schema": "motion3d_dataset.validation.v1", "status": "passed",
                          "case_id": "case-a", "payload_integrity": True})
        for purpose in ("training", "inference"):
            with self.subTest(purpose=purpose), self.assertRaisesRegex(GateError, "packaging audit"):
                require_gate(self.report_path, "case-a", self.fingerprint, purpose=purpose)

    def test_blocked_report_and_missing_operator_evidence_are_rejected(self):
        self.save_report(self.report(passed=False))
        for purpose in ("training", "inference"):
            with self.subTest(purpose=purpose), self.assertRaisesRegex(GateError, "has not passed"):
                require_gate(self.report_path, "case-a", self.fingerprint, purpose=purpose)
        report = self.report()
        report["checks"]["operator_geometry_gradient"] = False
        self.save_report(report)
        with self.assertRaisesRegex(GateError, "operator_geometry_gradient"):
            require_gate(self.report_path, "case-a", self.fingerprint)

    def test_full_acquisition_and_short_scan_support_cannot_be_omitted(self):
        for missing in ("full_acquisition", "full_scan_supported", "full_volume_support"):
            report = self.report()
            del report["checks"][missing]
            self.save_report(report)
            with self.subTest(missing=missing), self.assertRaisesRegex(GateError, missing):
                require_gate(self.report_path, "case-a", self.fingerprint)

    def test_case_and_changed_data_cannot_reuse_a_passed_report(self):
        self.save_report(self.report())
        with self.assertRaisesRegex(GateError, "fingerprint"):
            require_gate(self.report_path, "other-case", self.fingerprint)
        # An actual edited NPY, rather than a mocked fingerprint mismatch.
        np.save(self.sample["_paths"]["volume"], np.ones((5, 4, 4), dtype=np.float32))
        new_fingerprint = case_fingerprint(self.sample)
        self.assertNotEqual(new_fingerprint, self.fingerprint)
        with self.assertRaisesRegex(GateError, "fingerprint"):
            require_gate(self.report_path, "case-a", new_fingerprint)

    def test_metadata_content_change_is_detected_even_if_size_and_mtime_restored(self):
        path = Path(self.sample["_paths"]["metadata"])
        before = path.stat()
        path.write_text('{"case_id":"case-a","review":1}\n')
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(path.stat().st_size, before.st_size)
        self.assertNotEqual(case_fingerprint(self.sample), self.fingerprint)

    def test_changed_operator_source_invalidates_a_previously_accepted_gate(self):
        # Isolate a deployment source tree; do not edit the shared implementation.
        deployment = self.root / "deployment"
        source = deployment / "clinical/operator.py"
        source.parent.mkdir(parents=True)
        source.write_text("operator_version = 1\n")
        with patch("clinical.data.ROOT", deployment):
            self.save_report(self.report())
            accepted = require_gate(self.report_path, "case-a", self.fingerprint)
            self.assertEqual(accepted["_report_sha256"], file_sha256(self.report_path))
            source.write_text("operator_version = 2\n")
            with self.assertRaisesRegex(GateError, "implementation changed"):
                require_gate(self.report_path, "case-a", self.fingerprint)

    def test_training_rejects_blocked_gate_before_constructing_model(self):
        from clinical.train import run_training

        self.save_report(self.report(passed=False))
        cache_dir = self.root / "cache"
        cache_dir.mkdir()
        cache = {"format": CACHE_FORMAT, "method": "data_tangent_analytic", "smoke_only": False,
                 "case_id": "case-a", "data_fingerprint": self.fingerprint,
                 "gate_sha256": file_sha256(self.report_path), "gate_report": str(self.report_path),
                 "x_t_mu": torch.ones(1, 8, 8, 8) * .02,
                 "velocity_mu": torch.ones(1, 8, 8, 8) * .001, "time": torch.tensor([.5])}
        torch.save(cache, cache_dir / "case-a.pt")
        split_path = self.root / "split.json"
        split_path.write_text(json.dumps({
            "schema": "clinical_fm3d.split.v1", "development_only": True,
            "accept_provisional_normal_labels": True,
            "cases": [{"case_id": "case-a", "split": "train", "patient_group_id": None}],
        }))
        output = self.root / "training-output"
        args = SimpleNamespace(steps=1, patches=1, lr=1e-3, mu_scale=.02, mu_offset=0,
                               patch=8, base=8, split=str(split_path), cache_dir=str(cache_dir),
                               package="unused-mocked-package", output=str(output))
        with patch("clinical.data.load_case", return_value=self.sample), \
                patch("clinical.train.build_model") as model_builder:
            with self.assertRaisesRegex(GateError, "has not passed"):
                run_training(args)
            model_builder.assert_not_called()
        self.assertFalse(output.exists())

    def test_inference_rejects_blocked_gate_before_checkpoint_or_operator_loading(self):
        from clinical.infer import run_inference

        self.save_report(self.report(passed=False))
        output = self.root / "inference-output"
        args = SimpleNamespace(ode_steps=1, motion_iters=1, knots=2, patch_batch=1,
                               trans_mm_p2p=1, rot_deg_p2p=1, motion_lr=.01,
                               motion_smoothness=0, dc_step=.25, prior_only=False,
                               package="unused-mocked-package", case="case-a",
                               gate=str(self.report_path), checkpoint="must-not-load.pt",
                               device="cpu", output=str(output))
        with patch("clinical.data.load_case", return_value=self.sample), \
                patch("clinical.infer.load_checkpoint") as checkpoint_loader, \
                patch("clinical.runtime.build_operator") as operator_builder:
            with self.assertRaisesRegex(GateError, "has not passed"):
                run_inference(args)
            checkpoint_loader.assert_not_called()
            operator_builder.assert_not_called()
        self.assertFalse(output.exists())


class ReferenceComparisonTests(unittest.TestCase):
    def test_correlated_but_wrong_native_intensity_is_not_normalized_away(self):
        reference = np.linspace(.001, .03, 64, dtype=np.float32).reshape(4, 4, 4)
        score = comparison(2 * reference, reference, np.ones(reference.shape, dtype=bool))
        self.assertAlmostEqual(score["correlation"], 1)
        self.assertAlmostEqual(score["relative_rmse"], 1)
        self.assertFalse(score["fitted_intensity_scale_applied"])
        self.assertFalse(score["alignment_applied"])

    def test_reference_crop_is_sampled_at_full_grid_centers_with_original_z_offset(self):
        # Linear field permits exact interpolation values independently of sampler.
        # Stored crop covers full-resolution saved z=2..5; full operator grid is /2.
        z, y, x = np.meshgrid(np.arange(2, 6), np.arange(6), np.arange(10), indexing="ij")
        reference = (100 * z + 10 * y + x).astype(np.float32)
        sample = {"metadata": {"crop": {"source_saved_z_start": 2,
                                        "source_shape_zyx": [8, 6, 10]}},
                  "spacing_xyz_mm": [1., 1., 1.],
                  "volume": reference, "fov_mask": np.ones(reference.shape, dtype=np.uint8)}
        low_z, low_y, low_x = np.meshgrid([.5, 2.5, 4.5, 6.5], [.5, 2.5, 4.5],
                                         [.5, 2.5, 4.5, 6.5, 8.5], indexing="ij")
        full_reconstruction = (100 * low_z + 10 * low_y + low_x).astype(np.float32)
        result, truth, mask = reference_overlap(sample, full_reconstruction,
                                                {"settings": {"volume_bin": 2}})
        self.assertEqual(result.shape, (2, 3, 5))
        self.assertTrue(mask.all())
        np.testing.assert_allclose(result, truth, atol=0)
        self.assertEqual(float(truth[0, 0, 0]), 255.5)


if __name__ == "__main__":
    unittest.main()
