"""Online checkpoints identify their real operator source, not fabricated cache files."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from clinical.model import ModelConfig, build_model, load_checkpoint, save_checkpoint


class OnlineCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "checkpoint.pt"
        self.config = ModelConfig(mu_scale=.02, patch=8, base=8, ch_mults=(1, 2), num_res_blocks=1)
        self.model = build_model(self.config)
        source = {"case_ids": ["normal-a"], "gate_sha256": {"normal-a": "bound-gate"},
                  "seed_cache_sha256": {"normal-a": "bound-seed"}}
        self.provenance = {"method": "data_tangent_analytic", "split_sha256": "bound-split",
                           "acquisition_domains": [{"fixture": True}],
                           "bridge_source_kind": "online_operator", "online_source_provenance": source,
                           "online_source_sha256": hashlib.sha256(json.dumps(
                               source, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}

    def tearDown(self):
        self.temp.cleanup()

    def save(self, provenance):
        save_checkpoint(self.path, self.model, self.config, provenance=provenance, step=1)

    def test_online_source_roundtrip_without_fixed_tensor_cache(self):
        self.save(self.provenance)
        _, config, payload = load_checkpoint(self.path)
        self.assertEqual(config, self.config)
        self.assertNotIn("cache_sha256", payload["provenance"])

    def test_changed_source_is_rejected_even_with_offline_cache_field(self):
        p = copy.deepcopy(self.provenance)
        p["online_source_provenance"]["case_ids"] = ["other-case"]
        p["cache_sha256"] = {"fake.pt": "not-an-online-binding"}
        self.save(p)
        with self.assertRaisesRegex(ValueError, "provenance"):
            load_checkpoint(self.path)

    def test_missing_online_binding_is_rejected(self):
        p = copy.deepcopy(self.provenance)
        del p["online_source_sha256"]
        self.save(p)
        with self.assertRaisesRegex(ValueError, "provenance"):
            load_checkpoint(self.path)

    def test_unknown_source_kind_does_not_fall_back_to_cache(self):
        p = copy.deepcopy(self.provenance)
        p["bridge_source_kind"] = "unrecognized"
        p["cache_sha256"] = {"existing.pt": "digest"}
        self.save(p)
        with self.assertRaisesRegex(ValueError, "provenance"):
            load_checkpoint(self.path)


if __name__ == "__main__":
    unittest.main()
