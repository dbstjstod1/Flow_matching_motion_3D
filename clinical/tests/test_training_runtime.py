"""Clinical trainer restart, atomic publication, and prior-domain contracts."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from clinical.model import CACHE_FORMAT, ModelConfig, load_checkpoint
from clinical.roi import ClinicalROI, ROI_CACHE_FORMAT, mask_payload_sha256
from clinical.train import (atomic_write, file_sha256, run_training, training_batch,
                            validate_cache)
from fm3d.prior_patch import make_tile_inputs, sample_patch_coords, volume_context


def cache_fixture(case_id="a"):
    generator = torch.Generator().manual_seed(12 if case_id == "a" else 29)
    return {"format": CACHE_FORMAT, "method": "data_tangent_analytic", "smoke_only": False,
            "case_id": case_id, "data_fingerprint": "fixture", "gate_sha256": "fixture",
            "gate_report": "fixture.json", "x_t_mu": torch.rand(2, 12, 12, 12, generator=generator)*.03,
            "velocity_mu": torch.randn(2, 12, 12, 12, generator=generator)*.002,
            "time": torch.tensor([.25, .75]), "mask": torch.ones(12, 12, 12, dtype=torch.bool),
            "metadata": {"acquisition_domain": {"format": "clinical_fm3d.acquisition-domain.v1",
                         "spacing_xyz_mm": [1., 1., 1.], "volume_shape_zyx": [12, 12, 12]}}}


class TrainingRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_atomic_failure_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"clinical_last.pt"
            path.write_bytes(b"previous complete checkpoint")

            def failed_writer(stream):
                stream.write(b"incomplete replacement")
                raise OSError("simulated interrupted save")

            with self.assertRaisesRegex(OSError, "interrupted save"):
                atomic_write(path, failed_writer)
            self.assertEqual(path.read_bytes(), b"previous complete checkpoint")
            self.assertEqual([p.name for p in Path(directory).iterdir()], [path.name])

    def test_patch_io_preserves_whole_prior_context_and_coordinates(self):
        payload = cache_fixture()
        config = ModelConfig(mu_scale=.02, mu_offset=.01, patch=8, base=8)
        actual_rng, expected_rng = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
        actual = training_batch(payload, config, actual_rng, patches=2, device="cpu", min_mask_fraction=0)
        index = int(torch.randint(len(payload["time"]), (), generator=expected_rng))
        x = config.to_net(payload["x_t_mu"][index])[None, None]
        coords = sample_patch_coords(x.shape[-3:], 8, 2, generator=expected_rng)
        expected = make_tile_inputs(x, coords, (8, 8, 8), volume_context(x, (8, 8, 8)))
        torch.testing.assert_close(actual[0], expected, rtol=2e-6, atol=2e-7)
        self.assertTrue(torch.equal(actual_rng.get_state(), expected_rng.get_state()))
        self.assertTrue(actual[2].all())

    def test_cropped_cache_uses_prior_grid_and_binds_mask_and_roi_source(self):
        mask = torch.ones(8, 16, 16, dtype=torch.bool)
        roi = ClinicalROI((16, 16, 16), (1., 1., 1.), (0, 8), mask,
                          (16, 16, 16), (1., 1., 1.))
        payload = cache_fixture()
        payload.update(format=ROI_CACHE_FORMAT, x_t_mu=torch.zeros(1, 8, 16, 16),
                       velocity_mu=torch.zeros(1, 8, 16, 16), time=torch.tensor([.5]), mask=mask)
        payload["metadata"] = {"acquisition_domain": {"format": "clinical_fm3d.acquisition-domain.v1",
                               "volume_shape_zyx": [16, 16, 16], "spacing_xyz_mm": [1., 1., 1.]},
                               "prior_domain": roi.prior_domain,
                               "roi_implementation_sha256": file_sha256(Path(__file__).parents[1]/"roi.py")}
        config = ModelConfig(mu_scale=.02, patch=8, base=8)
        validate_cache(payload, config)
        stale = copy.deepcopy(payload)
        stale["metadata"]["roi_implementation_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "ROI implementation changed"):
            validate_cache(stale, config)
        stale = copy.deepcopy(payload)
        stale["mask"][0, 0, 0] = False
        with self.assertRaisesRegex(ValueError, "mask shape/hash"):
            validate_cache(stale, config)
        stale["metadata"]["prior_domain"]["mask_payload_sha256"] = mask_payload_sha256(stale["mask"])
        validate_cache(stale, config)
        stale["x_t_mu"][0, 0, 0, 0] = .01
        with self.assertRaisesRegex(ValueError, "zero outside the FOV"):
            validate_cache(stale, config)

    def test_real_optimizer_resume_is_exact_and_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root/"split.json"
            split.write_text(json.dumps({"schema": "clinical_fm3d.split.v1", "development_only": True,
                "accept_provisional_normal_labels": True,
                "cases": [{"case_id": cid, "split": "train", "patient_group_id": None} for cid in ("a", "b")]}))
            caches = {"train": [cache_fixture("a"), cache_fixture("b")], "val": []}

            def arguments(output, steps, resume=False):
                return SimpleNamespace(output=str(root/output), steps=steps, resume=resume,
                    patches=2, lr=1e-4, mu_scale=.02, mu_offset=0., patch=8, base=8,
                    split=str(split), cache_dir="fixture", package="fixture", seed=17, device="cpu",
                    save_every=2, log_every=1, min_mask_fraction=.25)

            with patch("clinical.train.load_caches", return_value=(caches, {"fixture.pt": "fixture"}, "data_tangent_analytic")):
                run_training(arguments("uninterrupted", 4))
                run_training(arguments("resumed", 2))
                history_path = root/"resumed/history.jsonl"
                with history_path.open("a") as stream:
                    stream.write('{"step":999,"uncheckpointed":true}\n')
                run_training(arguments("resumed", 4, resume=True))
                whole = torch.load(root/"uninterrupted/clinical_last.pt", weights_only=True)
                resumed = torch.load(root/"resumed/clinical_last.pt", weights_only=True)
                for key in whole["state_dict"]:
                    torch.testing.assert_close(whole["state_dict"][key], resumed["state_dict"][key], rtol=0, atol=0)
                a, b = whole["training_state"], resumed["training_state"]
                self.assertTrue(torch.equal(a["patch_rng"], b["patch_rng"]))
                self.assertEqual(a["case_rng"], b["case_rng"])
                self.assertTrue(torch.equal(a["torch_rng_cpu"], b["torch_rng_cpu"]))
                for index, state in a["optimizer"]["state"].items():
                    for key, value in state.items():
                        torch.testing.assert_close(value, b["optimizer"]["state"][index][key], rtol=0, atol=0)
                self.assertEqual([json.loads(line)["step"] for line in history_path.read_text().splitlines()], [1, 2, 3, 4])
                _, _, inference_payload = load_checkpoint(root/"resumed/clinical_last.pt")
                self.assertEqual(inference_payload["step"], 4)
                before = file_sha256(root/"resumed/clinical_last.pt")
                changed = arguments("resumed", 5, resume=True)
                changed.lr = 2e-4
                with self.assertRaisesRegex(ValueError, "Resume model, data"):
                    run_training(changed)
                self.assertEqual(file_sha256(root/"resumed/clinical_last.pt"), before)
                mixed = copy.deepcopy(caches)
                mixed["train"][1]["format"] = ROI_CACHE_FORMAT
                with patch("clinical.train.load_caches", return_value=(mixed, {"fixture.pt": "fixture"}, "data_tangent_analytic")):
                    with self.assertRaisesRegex(ValueError, "cannot be mixed"):
                        run_training(arguments("mixed", 1))
                self.assertFalse((root/"mixed").exists())


if __name__ == "__main__":
    unittest.main()
