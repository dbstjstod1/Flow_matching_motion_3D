"""CPU-only lossless bank, ordered refresh, corruption, and checkpoint pin tests."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from clinical.bridge_bank import (PersistentBridgeBank, _case_for_seed, _entry_paths,
                                 _stem, canonical_sha256, publish_entry, run_worker,
                                 write_worker_config)
from clinical.online_bridge import _atomic_json
from clinical.roi import ROI_CACHE_FORMAT


class FakeSource:
    def __init__(self, root):
        self.package = self.work_dir = Path(root)
        self.split_path, self.gates_path = Path(root) / "split.json", Path(root) / "gates.json"
        self.seed, self.trans_mm, self.rot_deg, self.nodes = 77, 15., 20., 10
        self.case_ids = ("case-a", "case-b")
        self._roi = SimpleNamespace(mask=torch.ones(3, 4, 4, dtype=torch.bool))
        self._roi.mask[:, 0, :] = False
        self.calls = []
        self.base = {"prior_domains": [{"roi": "fixed"}], "roi_implementation_sha256": "roi-sha",
                     "cases": {}, "seed_artifacts": {}}
        for cid in self.case_ids:
            self.base["cases"][cid] = {"data_fingerprint": "data-" + cid,
                "gate_report": str(Path(root) / (cid + ".gate.json")), "gate_sha256": "gate-" + cid,
                "acquisition_domain": {"scanner": "same", "view_count": 10}, "operator_settings": {"source_native": True}}
            self.base["seed_artifacts"][cid] = {"npy_sha256": "seed-" + cid}

    @property
    def provenance(self):
        return copy.deepcopy(self.base)

    def prepare_seeds(self):
        pass

    def release_gpu(self):
        pass

    def close(self):
        pass

    def draw(self, seed):
        self.calls.append(seed)
        rng = torch.Generator().manual_seed(seed)
        cid = self.case_ids[int(torch.randint(2, (), generator=rng))]
        t = torch.rand(1, generator=rng)
        theta = torch.rand(1, 10, 6, generator=rng)
        x = torch.rand(1, 3, 4, 4, generator=rng) * .017315789
        v = (torch.rand(1, 3, 4, 4, generator=rng) - .5) * .00003157
        x *= self._roi.mask
        v *= self._roi.mask
        record = self.base["cases"][cid]
        signature = {"draw_seed": seed, "case_id": cid, "time": float(t[0]),
                     "seed_npy_sha256": self.base["seed_artifacts"][cid]["npy_sha256"],
                     "theta_payload_sha256": hashlib.sha256(memoryview(theta[0].numpy()).cast("B")).hexdigest()}
        return {"format": ROI_CACHE_FORMAT, "method": "data_tangent_analytic",
                "smoke_only": False, "case_id": cid,
                **{key: record[key] for key in ("data_fingerprint", "gate_report", "gate_sha256")},
                "x_t_mu": x, "velocity_mu": v, "time": t, "theta_mm_rad": theta, "mask": self._roi.mask,
                "metadata": {"draw_seed": seed, "draw_signature": signature,
                             "source_label": "normal", "clinical_ground_truth": False,
                             "acquisition_domain": record["acquisition_domain"],
                             "operator_settings": record["operator_settings"],
                             "prior_domain": self.base["prior_domains"][0],
                             "roi_implementation_sha256": self.base["roi_implementation_sha256"]}}


class BridgeBankTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = FakeSource(self.root)
        self.banks = []

    def tearDown(self):
        for bank in self.banks:
            bank.close()
        self.tmp.cleanup()

    def bank(self, directory="bank", *, synchronous=True, **kwargs):
        values = {"max_entries": 4, "min_per_case": 1, "fresh_every": 3,
                  "prefetch": 2, "seed": 271, "wait_timeout": .1, **kwargs}
        bank = PersistentBridgeBank(self.source, self.root / directory, **values)
        self.banks.append(bank)
        if synchronous:
            original = bank._request
            def request(seed):
                original(seed)
                publish_entry(self.source, bank.root, seed)
            bank._request = request
        return bank

    def test_fp32_roundtrip_is_byte_exact_and_shared_mask_is_not_stored(self):
        bank = self.bank()
        before = self.source.provenance
        expected = self.source.draw(123)
        actual = bank.get(123)
        for key in ("x_t_mu", "velocity_mu", "time", "theta_mm_rad"):
            self.assertEqual(actual[key].numpy().tobytes(), expected[key].numpy().tobytes())
            self.assertEqual(actual[key].dtype, torch.float32)
        self.assertIs(actual["mask"], self.source._roi.mask)
        stored = torch.load(_entry_paths(bank.root, 123)[0], weights_only=False)
        self.assertNotIn("mask", stored)
        self.assertEqual(actual["metadata"]["draw_signature"], expected["metadata"]["draw_signature"])
        self.assertEqual(self.source.provenance, before)
        calls = len(self.source.calls)
        bank.get(123)
        self.assertEqual(len(self.source.calls), calls)

    def test_selection_seed_never_relabels_actual_motion_seed(self):
        bank = self.bank()
        bank.prepare()
        first, second = bank.draw_cached(9191), bank.draw_cached(9191)
        self.assertEqual(first["metadata"], second["metadata"])
        meta = first["metadata"]
        self.assertEqual(meta["bank_selection_seed"], 9191)
        self.assertEqual(meta["draw_seed"], meta["actual_motion_draw_seed"])
        self.assertEqual(meta["draw_signature"]["draw_seed"], meta["draw_seed"])
        self.assertNotEqual(meta["draw_seed"], 9191)

    def test_parent_draws_are_preserved_and_case_selection_stays_uniform(self):
        bank = self.bank(max_entries=8, min_per_case=2)
        parent = [seed for seed in range(100) if _case_for_seed(self.source.case_ids, seed) == "case-a"][:3]
        state = bank.prepare(parent)
        self.assertEqual(len(state["entries"]), 5)
        self.assertEqual(set(state["active_draw_seeds"]), set(parent))
        counts = dict.fromkeys(self.source.case_ids, 0)
        for seed in range(100):
            counts[bank.draw_cached(seed)["case_id"]] += 1
        # This exactly compares to uniform case sampling, independent of unequal occupancy.
        for cid in self.source.case_ids:
            self.assertEqual(counts[cid], sum(_case_for_seed(self.source.case_ids, seed) == cid for seed in range(100)))

    def test_refresh_and_resume_reproduce_exact_membership_future_plan_and_draws(self):
        bank = self.bank()
        bank.prepare([17, 19])
        self.assertIsNone(bank.advance(1))
        bank.advance(3)
        snapshot = json.loads(json.dumps(bank.snapshot_state()))
        self.assertIsNone(bank.advance(3))
        bank.advance(6)
        expected = bank.snapshot_state()
        selected = bank.draw_cached(343)["metadata"]
        bank.close()
        resumed = self.bank()
        resumed.restore(snapshot)
        resumed.advance(6)
        self.assertEqual(resumed.snapshot_state(), expected)
        self.assertEqual(resumed.draw_cached(343)["metadata"], selected)

    def test_checkpoint_pins_protect_old_bank_active_and_future_artifacts_until_ack(self):
        bank = self.bank(fresh_every=1)
        old = bank.prepare([99])
        bank.checkpoint_committed(old)
        pinned = ({entry["draw_seed"] for entry in old["entries"]}
                  | set(old["pending_draw_seeds"]) | {99})
        for step in range(1, 13):
            bank.advance(step)
        bank.collect_garbage()
        for seed in pinned:
            self.assertTrue(_entry_paths(bank.root, seed)[2].exists())
        current = bank.snapshot_state()
        deleted = set(bank.checkpoint_committed(current))
        current_pins = ({entry["draw_seed"] for entry in current["entries"]}
                        | set(current["pending_draw_seeds"]) | {99})
        self.assertTrue((pinned - current_pins).issubset(deleted))
        self.assertLessEqual(len(list((bank.root / "entries").glob("*.pt"))), 4 + 2 + 1)
        self.assertTrue(_entry_paths(bank.root, 99)[0].exists())

    def test_payload_checksum_rejects_corruption_after_prior_read(self):
        bank = self.bank()
        bank.get(3)
        path = _entry_paths(bank.root, 3)[0]
        with path.open("r+b") as stream:
            stream.seek(-10, 2)
            value = stream.read(1)
            stream.seek(-1, 1)
            stream.write(bytes([value[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "payload checksum"):
            bank.get(3)

    def test_metadata_corruption_and_stale_source_fail_closed(self):
        bank = self.bank()
        bank.get(4)
        metadata = _entry_paths(bank.root, 4)[1]
        metadata.write_text(metadata.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "metadata checksum"):
            bank.get(4)
        self.source.base["roi_implementation_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            bank.get(5)

    def test_malformed_or_failed_jobs_do_not_wait_forever(self):
        bank = self.bank(synchronous=False)
        _atomic_json(bank.root / "failures" / (_stem(6) + ".json"), {"error": "fixture failure"})
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            bank.get(6)
        with self.assertRaisesRegex(TimeoutError, "timed out"):
            bank.get(7)
        _atomic_json(bank.root / "requests" / (_stem(8) + ".json"), {"draw_seed": 9})
        with self.assertRaisesRegex(ValueError, "conflicting identity"):
            bank.get(8)

    def test_client_lock_and_resume_identity_are_enforced(self):
        bank = self.bank()
        with self.assertRaisesRegex(RuntimeError, "Another trainer"):
            self.bank()
        state = bank.prepare()
        bank.close()
        other = self.bank(max_entries=8)
        with self.assertRaisesRegex(ValueError, "configuration/source changed"):
            other.restore(state)

    def test_nonfinite_wrong_precision_and_wrong_mask_are_not_published(self):
        for mode in ("nan", "half", "mask"):
            with self.subTest(mode=mode):
                original = self.source.draw
                def altered(seed):
                    result = original(seed)
                    if mode == "nan":
                        result["velocity_mu"][0, 0, 0, 0] = float("nan")
                    elif mode == "half":
                        result["x_t_mu"] = result["x_t_mu"].half()
                    else:
                        result["mask"] = result["mask"].float()
                    return result
                with patch.object(self.source, "draw", side_effect=altered):
                    with self.assertRaises(ValueError):
                        publish_entry(self.source, self.root / mode, 5)
                self.assertFalse(_entry_paths(self.root / mode, 5)[2].exists())

    def test_worker_records_failure_for_malformed_request_and_releases_lock(self):
        bank = self.bank(synchronous=False)
        bank._request(71)
        job = bank.root / "requests" / (_stem(71) + ".json")
        record = json.loads(job.read_text())
        record["source_sha256"] = "wrong"
        _atomic_json(job, record)
        with patch("clinical.bridge_bank.OnlineBridgeSource", return_value=self.source):
            with self.assertRaisesRegex(ValueError, "job/source identity"):
                run_worker(bank.worker_config, device="cpu", idle_timeout=.01)
        self.assertTrue((bank.root / "worker_error.json").exists())
        self.assertTrue((bank.root / "failures" / job.name).exists())

    def test_worker_source_provenance_mismatch_fails_before_drawing(self):
        bank = self.bank(synchronous=False)
        config = json.loads(bank.worker_config.read_text())
        config["expected_source_sha256"] = "wrong"
        _atomic_json(bank.worker_config, config)
        with patch("clinical.bridge_bank.OnlineBridgeSource", return_value=self.source):
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                run_worker(bank.worker_config, device="cpu", idle_timeout=.01)
        self.assertEqual(self.source.calls, [])


if __name__ == "__main__":
    unittest.main()
