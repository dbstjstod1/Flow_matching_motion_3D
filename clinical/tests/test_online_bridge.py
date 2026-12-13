"""Online bridge lifecycle, deterministic draws, and real disk provenance on CPU."""

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

from clinical.data import (GATE_THRESHOLDS, PURPOSE_GATE_CHECKS, PURPOSE_GATE_SCHEMA,
                           case_fingerprint, set_gate_purposes)
from clinical.online_bridge import OnlineBridgeSource
from clinical.roi import ClinicalROI


class OnlineBridgeSourceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.stack = ExitStack()
        self.seed_calls, self.builds = [], []
        self.live = weakref.WeakSet()
        self.max_live = 0
        self.sources = {"numerical-source": "fixed"}
        self.case_ids = ("case-a", "case-b")
        self.mask = np.ones((5, 8, 8), np.uint8)
        self.mask[:, 0, :] = 0
        self.samples = {}
        self.gate_paths = {}
        settings = {"backend": "leap", "fdk_mode": "source_native", "grid_policy": "isotropic",
                    "volume_bin": 1, "detector_bin": 1, "view_stride": 1}
        for index, cid in enumerate(self.case_ids):
            directory = self.root / cid
            directory.mkdir()
            metadata = {"label": 0, "spacing_xyz_mm": [1., 1., 1.],
                        "projection_geometry": {"scan_angle_degrees": 360,
                            "projection_domain": "fixture negative log", "mar_enabled": True,
                            "bh_enabled": True, "volume_flip_xyz": [0, 0, 1], "volume_xy_transpose": True}}
            path = directory / "metadata.json"
            path.write_text(json.dumps(metadata))
            self.samples[cid] = {"case_id": cid, "label": 0, "metadata": metadata,
                                 "fov_mask": self.mask, "projections": np.ones((12, 6, 6), np.float32) * (index + 1),
                                 "_paths": {"metadata": str(path)}}
            gate = {"schema": PURPOSE_GATE_SCHEMA, "case_id": cid,
                    "data_fingerprint": case_fingerprint(self.samples[cid]),
                    "settings": settings, "operator": {"native_shape_vu": [6, 6], "virtual_pitch_uv_mm": [1., 1.]},
                    "checks": dict.fromkeys(PURPOSE_GATE_CHECKS["inference"], True),
                    "projection_consistency": {"relative_rmse": .3, "valid_fraction": 1.,
                        "measured_valid_l2": 1., "measured_finite": True, "predicted_finite": True,
                        "fitted_scale_applied": False}, "thresholds": GATE_THRESHOLDS,
                    "operator_source_hashes": self.sources}
            gate["checks"]["projection_consistency"] = False
            set_gate_purposes(gate, "training")
            gate_path = directory / "gate.json"
            gate_path.write_text(json.dumps(gate))
            self.gate_paths[cid] = gate_path
        self.split_path = self.root / "split.json"
        self.split = {"schema": "clinical_fm3d.split.v1", "development_only": True,
                      "reviewed_normal_case_ids": list(self.case_ids),
                      "cases": [{"case_id": cid, "split": "train", "patient_group_id": None} for cid in self.case_ids]}
        self.split_path.write_text(json.dumps(self.split))
        self.gates_path = self.root / "status.json"
        self.gates_path.write_text(json.dumps({"status": "passed", "cases": {
            cid: {"status": "passed", "gate_report": str(path)} for cid, path in self.gate_paths.items()}}))
        self.stack.enter_context(patch("clinical.online_bridge._implementation_hashes", return_value=self.sources))
        self.stack.enter_context(patch("clinical.data.operator_source_hashes", return_value=self.sources))
        self.stack.enter_context(patch("clinical.online_bridge.load_case", side_effect=lambda package, cid: self.samples[cid]))
        self.stack.enter_context(patch("clinical.online_bridge.close_case"))
        self.stack.enter_context(patch("clinical.online_bridge.computational_grid", return_value={
            "volume_shape_zyx": (8, 8, 8), "spacing_xyz_mm": (1., 1., 1.), "grid_policy": "isotropic"}))
        self.stack.enter_context(patch("clinical.online_bridge.ClinicalROI.from_sample",
            side_effect=lambda sample, op, **kw: ClinicalROI((8, 8, 8), (1, 1, 1), (0, 5), sample["fov_mask"],
                                                             op.volume_shape_zyx, op.spacing_xyz_mm, **kw)))
        outer = self

        class FakeOperator:
            supports_geometry_grad = True
            volume_shape_zyx = (8, 8, 8)
            spacing_xyz_mm = (1., 1., 1.)
            projection_shape_vu = (6, 6)
            rectification = SimpleNamespace(pitch_uv_mm=(1., 1.))
            P_nom = torch.zeros(12, 3, 4)

            def __init__(self, cid):
                self.cid = cid
                outer.builds.append(cid)
                outer.live.add(self)
                outer.max_live = max(outer.max_live, len(outer.live))

            def fdk(self, projections):
                outer.seed_calls.append(self.cid)
                result = torch.full(self.volume_shape_zyx, float(projections.mean()) * .02)
                result[0, 0, 0] = -.01
                return result

            def project_tangent(self, *args):
                raise AssertionError("Test bridge construction is explicitly mocked")

        self.stack.enter_context(patch("clinical.online_bridge.build_operator",
            side_effect=lambda sample, gate, device: FakeOperator(sample["case_id"])))
        self.stack.enter_context(patch("clinical.online_bridge.load_inputs",
            side_effect=lambda sample, gate, device: {"projections": torch.from_numpy(sample["projections"])}))

        def bridge(op, seed, theta, t):
            tangent = torch.ones_like(seed) * theta[:, 0].mean() * .001
            return seed + t * tangent, tangent

        self.stack.enter_context(patch("clinical.online_bridge.analytic_bridge_pair", new=bridge))

    def tearDown(self):
        self.stack.close()
        self.directory.cleanup()

    def source(self, work="work"):
        return OnlineBridgeSource(self.root, self.split_path, self.gates_path, self.root / work,
                                  device="cpu", nodes=4)

    def test_preparation_is_required_and_seed_generation_is_once_per_case(self):
        with self.source() as source:
            with self.assertRaisesRegex(RuntimeError, "prepare_seeds"):
                _ = source.provenance
            with self.assertRaisesRegex(RuntimeError, "prepare_seeds"):
                source.draw(3)
            source.prepare_seeds()
            source.prepare_seeds()
            self.assertCountEqual(self.seed_calls, self.case_ids)
            self.assertIsNone(source._op)
            self.assertEqual(self.max_live, 1)
            for array in source._seeds.values():
                self.assertIsInstance(array, np.memmap)
                self.assertEqual(float(array[0, 0, 0]), 0.)

    def test_same_draw_seed_recreates_case_time_motion_and_cpu_pair_after_release(self):
        with self.source() as source:
            source.prepare_seeds()
            provenance = source.provenance
            first = source.draw(241)
            source.release_gpu()
            self.assertIsNone(source._op)
            self.assertFalse(source._roi._device_masks)
            # Global RNG consumption cannot change the explicit draw stream.
            torch.manual_seed(9)
            torch.rand(100)
            second = source.draw(241)
            self.assertEqual(first["metadata"]["draw_signature"], second["metadata"]["draw_signature"])
            for key in ("x_t_mu", "velocity_mu", "time", "theta_mm_rad"):
                torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
                self.assertEqual(first[key].device.type, "cpu")
            self.assertEqual(first["x_t_mu"].shape, (1, 5, 8, 8))
            self.assertEqual(first["x_t_mu"].dtype, torch.float32)
            self.assertEqual(float(first["x_t_mu"][0][~first["mask"]].abs().sum()), 0.)
            self.assertEqual(float(first["velocity_mu"][0][~first["mask"]].abs().sum()), 0.)
            self.assertEqual(provenance, source.provenance)
            external = source.provenance
            external["training_case_ids"].clear()
            self.assertEqual(source.provenance["training_case_ids"], list(self.case_ids))
            self.assertEqual(len(self.seed_calls), 2)
            self.assertLessEqual(self.max_live, 1)

    def test_resume_reuses_verified_full_seeds_and_preserves_provenance(self):
        with self.source() as source:
            source.prepare_seeds()
            expected = source.draw(17)
            provenance = source.provenance
        with self.source() as resumed:
            resumed.prepare_seeds()
            actual = resumed.draw(17)
            self.assertEqual(provenance, resumed.provenance)
            self.assertEqual(len(self.seed_calls), 2)
            self.assertEqual(expected["metadata"]["draw_signature"], actual["metadata"]["draw_signature"])
            torch.testing.assert_close(expected["x_t_mu"], actual["x_t_mu"], rtol=0, atol=0)

    def test_public_draw_payload_satisfies_existing_roi_cache_contract(self):
        from clinical.model import ModelConfig
        from clinical.train import validate_cache
        with self.source() as source:
            source.prepare_seeds()
            payload = source.draw(83)
            validate_cache(payload, ModelConfig(mu_scale=.02, patch=4, base=8))

    def test_non_normal_case_and_unreviewed_labels_are_rejected_before_gpu_work(self):
        self.samples["case-b"]["label"] = 1
        with self.assertRaisesRegex(ValueError, "Non-normal"):
            self.source()
        self.assertFalse(self.seed_calls)
        self.assertFalse(self.builds)
        self.samples["case-b"]["label"] = 0
        self.split["reviewed_normal_case_ids"] = []
        self.split_path.write_text(json.dumps(self.split))
        with self.assertRaisesRegex(ValueError, "normal label needs review"):
            self.source()

    def test_stale_gate_and_missing_case_are_not_silently_skipped(self):
        report = json.loads(self.gate_paths["case-b"].read_text())
        report["operator_source_hashes"] = {"old": "operator"}
        self.gate_paths["case-b"].write_text(json.dumps(report))
        with self.assertRaisesRegex(RuntimeError, "implementation changed"):
            self.source()
        manifest = json.loads(self.gates_path.read_text())
        del manifest["cases"]["case-b"]
        self.gates_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Every selected"):
            self.source()
        self.assertFalse(self.builds)

    def test_modified_seed_file_is_rejected_on_resume_without_reconstruction(self):
        with self.source() as source:
            source.prepare_seeds()
            path = Path(source.provenance["seed_artifacts"]["case-a"]["path"])
        seed = np.load(path)
        seed[0, 0, 1] += .001
        np.save(path, seed)
        with self.source() as resumed:
            with self.assertRaisesRegex(ValueError, "Stale or altered"):
                resumed.prepare_seeds()
        self.assertEqual(len(self.seed_calls), 2)

    def test_changed_gate_or_source_during_run_blocks_new_draw(self):
        with self.source() as source:
            source.prepare_seeds()
            # Find the selected case through its reproducible public draw signature.
            cid = source.draw(40)["case_id"]
            with self.gate_paths[cid].open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "gate changed"):
                source.draw(40)
            with patch("clinical.online_bridge._implementation_hashes", return_value={"new": "code"}):
                with self.assertRaisesRegex(RuntimeError, "implementation.*changed"):
                    source.draw(41)

    def test_explicit_close_invalidates_draws_and_releases_seed_maps(self):
        source = self.source()
        source.prepare_seeds()
        maps = list(source._seeds.values())
        source.close()
        self.assertTrue(all(array._mmap.closed for array in maps))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            source.draw(4)


if __name__ == "__main__":
    unittest.main()
