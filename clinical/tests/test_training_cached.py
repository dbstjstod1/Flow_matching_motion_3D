"""Persistent-bank continuation preserves optimizer history and exact resume."""
import copy
import io
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import torch

from clinical.model import load_checkpoint
from clinical.train import file_sha256
from clinical.train_cached import run_training, source_hashes as actual_source_hashes
from clinical.train_online import run_training as online_training, accumulated_update
from clinical.tests.test_training_online import FakeSource, arguments as online_arguments


class FakeBank:
    """Deterministic CPU delivery fixture; no physics or background processes."""
    corrupt_signature = False

    def __init__(self, source, bank_dir, **kwargs):
        self.source = source
        self.seeds = []
        self.rng = torch.Generator().manual_seed(kwargs["seed"] + 456)
        self.commits = []
        self.closed = False
        self.acks = []

    def prepare(self, parent_draw_seeds=None):
        self.seeds = [101, 102, 103, 104]

    def get(self, seed):
        payload = self.source.draw(seed)
        if self.corrupt_signature:
            payload["metadata"]["draw_signature"]["theta_payload_sha256"] = "changed"
        return payload

    def draw_cached(self, selection_seed):
        rng = torch.Generator().manual_seed(selection_seed)
        index = int(torch.randint(len(self.seeds), (), generator=rng))
        payload = self.get(self.seeds[index])
        payload["metadata"]["bank_selection_seed"] = selection_seed
        return payload

    def advance(self, step):
        self.seeds = self.seeds[1:] + [int(torch.randint(0, 2**63-1, (), generator=self.rng))]
        self.commits.append(step)

    def snapshot_state(self):
        return {"seeds": list(self.seeds), "rng": self.rng.get_state(), "commits": list(self.commits)}

    def restore(self, state):
        self.seeds = list(state["seeds"])
        self.rng.set_state(state["rng"])
        self.commits = list(state["commits"])

    def set_active_draw_seeds(self, seeds):
        self.active = list(seeds)

    def checkpoint_committed(self, state, active_draw_seeds=()):
        self.acks.append(copy.deepcopy(state))

    def close(self):
        self.closed = True


def arguments(root, name, **updates):
    args = online_arguments(root, name, steps=8)
    args.bank_dir = str(root / (name + "-bank"))
    args.max_bank_entries = 8
    args.bank_min_per_case = 2
    args.fresh_every = 3
    args.prefetch = 2
    args.bank_wait_timeout = 30
    args.continue_from = None
    args.initialize_only = False
    for key, value in updates.items():
        setattr(args, key, value)
    return args


def assert_nested_equal(test, left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_nested_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_nested_equal(test, a, b)
    else:
        test.assertEqual(left, right)


class CachedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def original(self, root):
        with patch("sys.stdout", new=io.StringIO()):
            online_training(online_arguments(root, "original", steps=8, max_steps_this_run=1), source_factory=FakeSource)
        return root / "original/clinical_last.pt"

    def run_quiet(self, args, **kwargs):
        def fixture_hashes():
            hashes = actual_source_hashes()
            hashes["clinical/bridge_bank.py"] = "FakeBank-test-fixture"
            return hashes
        with patch("sys.stdout", new=io.StringIO()), patch("clinical.train_cached.source_hashes", side_effect=fixture_hashes):
            return run_training(args, source_factory=FakeSource, bank_factory=kwargs.pop("bank_factory", FakeBank), **kwargs)

    def test_initial_continuation_preserves_every_training_state_and_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.original(root)
            parent_sha = file_sha256(parent)
            report = self.run_quiet(arguments(root, "new", continue_from=str(parent), initialize_only=True))
            self.assertEqual(report["completed_steps"], 1)
            old = torch.load(parent, weights_only=True)
            new = torch.load(root/"new/clinical_last.pt", weights_only=True)
            assert_nested_equal(self, old["state_dict"], new["state_dict"])
            for key in ("raw_state_dict", "optimizer", "scaler", "sample_rng", "draw_rng", "global_rng",
                        "cache_recipes", "refresh_count", "successful_updates", "skipped_updates", "history",
                        "patch_samples_per_case", "draws_per_case"):
                assert_nested_equal(self, old["training_state"][key], new["training_state"][key])
            self.assertEqual(file_sha256(parent), parent_sha)
            self.assertEqual(new["training_state"]["continuation"]["parent_checkpoint_sha256"], parent_sha)
            self.assertEqual(new["training_state"]["cached_deliveries_per_case"], {"a": 0, "b": 0})
            _, _, loaded = load_checkpoint(root/"new/clinical_last.pt")
            self.assertEqual(loaded["weights_kind"], "ema")
            self.assertEqual(loaded["provenance"]["bridge_delivery"]["storage_dtype"], "float32")

    def test_resume_matches_uninterrupted_updates_bank_rng_and_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.original(root)
            self.run_quiet(arguments(root, "whole", continue_from=str(parent)))
            self.run_quiet(arguments(root, "split", continue_from=str(parent), max_steps_this_run=3))
            with (root/"split/history.jsonl").open("a") as stream:
                stream.write('{"step":999,"uncheckpointed":true}\n')
            report = self.run_quiet(arguments(root, "split", resume=True))
            self.assertEqual(report["completed_steps"], 8)
            whole = torch.load(root/"whole/clinical_last.pt", weights_only=True)
            resumed = torch.load(root/"split/clinical_last.pt", weights_only=True)
            assert_nested_equal(self, whole["state_dict"], resumed["state_dict"])
            for key in ("raw_state_dict", "optimizer", "scaler", "sample_rng", "draw_rng", "global_rng",
                        "cache_recipes", "refresh_count", "successful_updates", "skipped_updates",
                        "patch_samples_per_case", "draws_per_case", "cached_deliveries_per_case", "bank_state", "bank_fresh_commits"):
                assert_nested_equal(self, whole["training_state"][key], resumed["training_state"][key])
            self.assertEqual(resumed["training_state"]["bank_state"]["commits"], [3, 6])
            rows = [json.loads(line) for line in (root/"split/history.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows], list(range(1, 9)))
            self.assertEqual(sum(report["cached_deliveries_per_case"].values()), 4)
            self.assertEqual(report["draws_per_case"], torch.load(parent, weights_only=True)["training_state"]["draws_per_case"])

    def test_continuation_rejects_original_source_hash_or_optimizer_recipe_change_before_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.original(root)
            checkpoint = torch.load(parent, weights_only=True)
            checkpoint["training_state"]["identity"]["training_sources"]["clinical/train_online.py"] = "changed"
            corrupted = root / "corrupted.pt"
            torch.save(checkpoint, corrupted)
            with patch("clinical.tests.test_training_cached.FakeBank", autospec=True) as factory:
                with self.assertRaisesRegex(ValueError, "unchanged original"):
                    self.run_quiet(arguments(root, "badsource", continue_from=str(corrupted)), bank_factory=factory)
                with self.assertRaisesRegex(ValueError, "unchanged original"):
                    self.run_quiet(arguments(root, "badrecipe", continue_from=str(parent), lr=2e-4), bank_factory=factory)
                factory.assert_not_called()

    def test_bad_resume_does_not_replace_checkpoint_or_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_quiet(arguments(root, "run", max_steps_this_run=2))
            paths = [root/"run/clinical_last.pt", root/"run/training_report.json"]
            hashes = [file_sha256(p) for p in paths]
            with self.assertRaisesRegex(ValueError, "Cached resume"):
                self.run_quiet(arguments(root, "run", resume=True, fresh_every=4))
            with patch.object(FakeBank, "corrupt_signature", True):
                with self.assertRaisesRegex(ValueError, "Stored active bridge"):
                    self.run_quiet(arguments(root, "run", resume=True))
            self.assertEqual(hashes, [file_sha256(p) for p in paths])

    def test_sigterm_finishes_update_then_saves_matching_bank_and_active_recipes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def signal_after_update(*args, **kwargs):
                result = accumulated_update(*args, **kwargs)
                os.kill(os.getpid(), signal.SIGTERM)
                return result
            with patch("clinical.train_cached.accumulated_update", side_effect=signal_after_update):
                report = self.run_quiet(arguments(root, "signal"))
            self.assertEqual(report["completed_steps"], 1)
            self.assertEqual(report["stop_signal"], signal.SIGTERM)
            checkpoint = torch.load(root/"signal/clinical_last.pt", weights_only=True)
            state = checkpoint["training_state"]
            self.assertEqual(sum(state["patch_samples_per_case"].values()), 5)
            self.assertTrue(all(r["draw_seed"] in state["bank_state"]["seeds"] for r in state["cache_recipes"]))

    def test_cached_recipe_records_actual_motion_seed_not_selection_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_quiet(arguments(root, "seeds", initialize_only=True))
            checkpoint = torch.load(root/"seeds/clinical_last.pt", weights_only=True)
            for recipe in checkpoint["training_state"]["cache_recipes"]:
                self.assertIn(recipe["draw_seed"], [101, 102, 103, 104])
                self.assertEqual(recipe["draw_seed"], recipe["signature"]["draw_seed"])


if __name__ == "__main__":
    unittest.main()
