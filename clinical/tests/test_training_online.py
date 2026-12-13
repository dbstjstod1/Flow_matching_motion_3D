"""Online masked accumulation, deterministic cache resume and graceful stopping."""
import io
import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from clinical.model import ModelConfig, load_checkpoint
from clinical.train import file_sha256
from clinical.train_online import (accumulated_update, canonical_sha256, cosine_lr,
                                   microbatch, prepare_entry, run_training, update_ema)


class FakeSource:
    """Small explicitly synthetic CPU source; exercises trainer state, not physics."""
    version = 1
    signature_change = False

    def __init__(self, **kwargs):
        self.closed = False
        domain = {"format": "clinical_fm3d.acquisition-domain.v1", "volume_shape_zyx": [12]*3,
                  "spacing_xyz_mm": [1.]*3}
        prior = {"format": "clinical_fm3d.prior-domain.v1", "volume_shape_zyx": [12]*3,
                 "spacing_xyz_mm": [1.]*3}
        self.provenance = {"method": "data_tangent_analytic", "split_sha256": "cpu-fixture",
            "training_case_ids": ["a", "b"], "data_fingerprints": {"a": "fixture-a", "b": "fixture-b"},
            "acquisition_domains": [domain], "prior_domains": [prior],
            "roi_implementation_sha256": file_sha256(Path(__file__).parents[1]/"roi.py"),
            "network_domain_kind": "native_roi", "development_only": True,
            "test_fixture_version": self.version}

    def prepare_seeds(self):
        pass

    def release_gpu(self):
        pass

    def close(self):
        self.closed = True

    def draw(self, seed):
        rng = torch.Generator().manual_seed(seed)
        cid = "ab"[int(torch.randint(2, (), generator=rng))]
        t = torch.rand(1, generator=rng)
        mask = torch.ones(12, 12, 12, dtype=torch.bool)
        mask[:3, :5] = False
        x = torch.rand(1, 12, 12, 12, generator=rng)*.03*mask
        velocity = torch.randn(1, 12, 12, 12, generator=rng)*.002*mask
        signature = {"draw_seed": seed, "case_id": cid, "time": float(t[0]),
                     "theta_payload_sha256": "changed" if self.signature_change else str(seed),
                     "seed_npy_sha256": "test-only"}
        return {"case_id": cid, "x_t_mu": x, "velocity_mu": velocity, "time": t, "mask": mask,
                "metadata": {"prior_domain": self.provenance["prior_domains"][0],
                             "acquisition_domain": self.provenance["acquisition_domains"][0],
                             "draw_signature": signature}}


def arguments(root, name, **updates):
    values = dict(package="cpu-fixture", split="cpu-fixture", gates="cpu-fixture", seed_cache="cpu-fixture",
                  output=str(root/name), steps=4, batch=5, microbatch=2, patch=8, base=8, cache=2,
                  refresh=2, lr=1e-4, lr_final=1e-6, ema=.999, grad_clip=0., min_mask_fraction=.5,
                  mu_scale=.02, mu_offset=0., trans_mm=15., rot_deg=20., nodes=10, seed=17,
                  device="cpu", amp=False, compile=False, resume=False, save_every=2,
                  log_every=1, max_steps_this_run=0)
    values.update(updates)
    return SimpleNamespace(**values)


class TinyVelocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(5, 1, 1)

    def forward(self, x, t):
        return self.conv(x) + t[:, None, None, None, None]*.03


class OnlineTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def run_quiet(self, args, source=FakeSource):
        with patch("sys.stdout", new=io.StringIO()):
            return run_training(args, source_factory=source)

    def test_masked_microbatches_equal_one_effective_batch_with_unequal_support(self):
        config = ModelConfig(mu_scale=.02, patch=4, base=8)
        source = FakeSource()
        cache = [prepare_entry(source.draw(i), config, source.provenance, i) for i in (1, 2)]
        plan = [(0, (0, 0, 0)), (1, (3, 2, 1)), (0, (7, 4, 0)), (1, (0, 1, 6)), (0, (4, 5, 4))]
        batch = microbatch(cache, plan, config, torch.device("cpu"))
        total = int(batch[2].sum())
        self.assertNotEqual(int(batch[2][:2].sum())/2, int(batch[2][2:4].sum())/2)
        torch.manual_seed(3)
        baseline = TinyVelocity()
        expected = ((baseline(batch[0], batch[3])-batch[1]).square()*batch[2]).sum()/total
        opt = torch.optim.SGD(baseline.parameters(), lr=.01)
        expected.backward()
        expected_grad = {k: p.grad.clone() for k, p in baseline.named_parameters()}
        opt.step()
        for micro_size in (1, 2, 5):
            torch.manual_seed(3)
            model = TinyVelocity()
            optimizer = torch.optim.SGD(model.parameters(), lr=.01)
            result = accumulated_update(model, model, optimizer, torch.amp.GradScaler("cuda", enabled=False),
                cache, plan, total, config, torch.device("cpu"), micro_size=micro_size,
                amp=False, amp_dtype=torch.float16)
            self.assertFalse(result["optimizer_step_skipped"])
            self.assertAlmostEqual(result["synthetic_tangent_mse"], float(expected.detach()), places=6)
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(parameter.grad, expected_grad[name], rtol=2e-6, atol=2e-7)
                torch.testing.assert_close(parameter, dict(baseline.named_parameters())[name], rtol=2e-6, atol=2e-7)

    def test_resume_recreates_cache_and_exact_raw_ema_optimizer_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_quiet(arguments(root, "whole"))
            partial = self.run_quiet(arguments(root, "resumed", max_steps_this_run=2))
            self.assertEqual(partial["status"], "stopped")
            with (root/"resumed/history.jsonl").open("a") as stream:
                stream.write('{"step":999,"uncheckpointed":true}\n')
            resumed_report = self.run_quiet(arguments(root, "resumed", resume=True))
            self.assertEqual(resumed_report["completed_steps"], 4)
            whole = torch.load(root/"whole/clinical_last.pt", weights_only=True)
            resumed = torch.load(root/"resumed/clinical_last.pt", weights_only=True)
            for location in ("state_dict",):
                for key in whole[location]:
                    torch.testing.assert_close(whole[location][key], resumed[location][key], rtol=0, atol=0)
            a, b = whole["training_state"], resumed["training_state"]
            for key in a["raw_state_dict"]:
                torch.testing.assert_close(a["raw_state_dict"][key], b["raw_state_dict"][key], rtol=0, atol=0)
            for index, state in a["optimizer"]["state"].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, b["optimizer"]["state"][index][key], rtol=0, atol=0)
            for key in ("sample_rng", "draw_rng"):
                self.assertTrue(torch.equal(a[key], b[key]))
            for key in ("cache_recipes", "refresh_count", "successful_updates", "skipped_updates",
                        "patch_samples_per_case", "draws_per_case", "scaler"):
                self.assertEqual(a[key], b[key])
            self.assertTrue(torch.equal(a["global_rng"]["torch_cpu"], b["global_rng"]["torch_cpu"]))
            self.assertEqual(a["global_rng"]["python"], b["global_rng"]["python"])
            self.assertTrue(torch.equal(a["global_rng"]["numpy"]["keys"], b["global_rng"]["numpy"]["keys"]))
            self.assertEqual([json.loads(s)["step"] for s in (root/"resumed/history.jsonl").read_text().splitlines()], [1, 2, 3, 4])
            _, config, loaded = load_checkpoint(root/"resumed/clinical_last.pt")
            self.assertEqual(config.patch, 8)
            self.assertEqual(loaded["weights_kind"], "ema")
            self.assertEqual(loaded["provenance"]["online_source_sha256"],
                             canonical_sha256(loaded["provenance"]["online_source_provenance"]))

    def test_resume_rejects_changed_schedule_source_or_regenerated_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_quiet(arguments(root, "run", max_steps_this_run=1))
            checkpoint = root/"run/clinical_last.pt"
            before = file_sha256(checkpoint)
            report_before = file_sha256(root/"run/training_report.json")
            with self.assertRaisesRegex(ValueError, "schedule or training"):
                self.run_quiet(arguments(root, "run", resume=True, steps=5))
            with patch.object(FakeSource, "version", 2):
                with self.assertRaisesRegex(ValueError, "source/data"):
                    self.run_quiet(arguments(root, "run", resume=True))
            with patch.object(FakeSource, "signature_change", True):
                with self.assertRaisesRegex(ValueError, "Regenerated online cache"):
                    self.run_quiet(arguments(root, "run", resume=True))
            self.assertEqual(before, file_sha256(checkpoint))
            self.assertEqual(report_before, file_sha256(root/"run/training_report.json"))

    def test_qualification_failure_precedes_model_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("clinical.train_online.build_model") as builder:
                with self.assertRaisesRegex(RuntimeError, "gate blocked"):
                    self.run_quiet(arguments(root, "blocked"), source=lambda **kw: (_ for _ in ()).throw(RuntimeError("gate blocked")))
                builder.assert_not_called()
            self.assertFalse((root/"blocked/clinical_last.pt").exists())

    def test_sigterm_finishes_effective_batch_and_publishes_resumable_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            actual_update = accumulated_update
            def signal_after_update(*args, **kwargs):
                result = actual_update(*args, **kwargs)
                os.kill(os.getpid(), signal.SIGTERM)
                return result
            with patch("clinical.train_online.accumulated_update", side_effect=signal_after_update):
                report = self.run_quiet(arguments(root, "signal"))
            self.assertEqual(report["status"], "stopped")
            self.assertEqual(report["completed_steps"], 1)
            self.assertEqual(report["stop_signal"], signal.SIGTERM)
            ck = torch.load(root/"signal/clinical_last.pt", weights_only=True)
            self.assertEqual(ck["step"], 1)
            self.assertEqual(sum(ck["training_state"]["patch_samples_per_case"].values()), 5)

    def test_skipped_optimizer_does_not_update_ema_and_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            skipped = {"synthetic_tangent_mse": 1., "gradient_norm_before_clip": None,
                       "optimizer_step_skipped": True, "scaler_scale": 8.}
            with patch("clinical.train_online.accumulated_update", return_value=skipped):
                report = self.run_quiet(arguments(root, "skip", max_steps_this_run=1))
            self.assertEqual(report["successful_optimizer_updates"], 0)
            self.assertEqual(report["skipped_optimizer_updates"], 1)
            self.assertIsNone(report["last_history"]["ema_decay"])
            ck = torch.load(root/"skip/clinical_last.pt", weights_only=True)
            for key in ck["state_dict"]:
                torch.testing.assert_close(ck["state_dict"][key], ck["training_state"]["raw_state_dict"][key], rtol=0, atol=0)

    def test_cq500_cosine_schedule_and_warmup_ema(self):
        self.assertEqual(cosine_lr(0, 500000, 1e-4, 1e-6), 1e-4)
        self.assertEqual(cosine_lr(500000, 500000, 1e-4, 1e-6), 1e-6)
        self.assertAlmostEqual(cosine_lr(250000, 500000, 1e-4, 1e-6), .0000505)
        model, ema = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2)
            ema.weight.zero_()
        decay = update_ema(ema, model, 1, .999)
        self.assertAlmostEqual(decay, 2/11)
        self.assertAlmostEqual(float(ema.weight.detach()), 2*(1-2/11), places=6)


if __name__ == "__main__":
    unittest.main()
