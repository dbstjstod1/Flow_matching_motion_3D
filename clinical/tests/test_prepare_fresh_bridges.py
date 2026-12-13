"""Fresh-motion reservations and original patch preprocessing without GPU work."""
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from clinical.bridge_bank import canonical_sha256, write_worker_config
from clinical.evaluate_fixed_bridges import batch_inputs, load_dataset, TIME_BINS
from clinical.model import ModelConfig
from clinical.prepare_fresh_bridges import build, case_and_time, collect_seen_seeds, plan_draws, SCOPE
from clinical.tests.test_bridge_bank import FakeSource
from clinical.train_online import prepare_entry, microbatch


class PatchSource(FakeSource):
    def __init__(self, root):
        super().__init__(root)
        self._roi.mask = torch.ones(12, 12, 12, dtype=torch.bool)
        self._roi.mask[:, 0, :] = False
        self.base["training_case_ids"] = list(self.case_ids)
        self.base["acquisition_domains"] = [self.base["cases"][self.case_ids[0]]["acquisition_domain"]]
        self.closed = False

    def draw(self, seed):
        # Keep FakeSource's exact signature/motion, with enough volume for patch support.
        original_mask = self._roi.mask
        self._roi.mask = original_mask[:3, :4, :4]
        try:
            result = super().draw(seed)
        finally:
            self._roi.mask = original_mask
        rng = torch.Generator().manual_seed(seed+1)
        result["x_t_mu"] = torch.rand(1,12,12,12,generator=rng)*.02*original_mask
        result["velocity_mu"] = (torch.rand(1,12,12,12,generator=rng)-.5)*.003*original_mask
        result["mask"] = original_mask
        return result

    def close(self):
        self.closed = True


class FreshBridgeTests(unittest.TestCase):
    def test_planner_is_deterministic_balanced_and_excludes_seen_draws(self):
        cases = tuple(f"case-{i}" for i in range(8))
        first = plan_draws(cases, set(), seed=20261020)
        self.assertEqual(first, plan_draws(cases, set(), seed=20261020))
        self.assertEqual(len(first), 8)
        self.assertEqual([row["case_id"] for row in first], list(cases))
        self.assertEqual([sum(row["requested_time_bin"]==label for row in first) for label,_,_ in TIME_BINS], [3,3,2])
        excluded = {row["draw_seed"] for row in first}
        second = plan_draws(cases, excluded, seed=20261020, entries_per_case=3)
        self.assertEqual(len(second), 24)
        self.assertFalse(excluded & {row["draw_seed"] for row in second})
        for row in second:
            cid,t = case_and_time(cases,row["draw_seed"])
            self.assertEqual((cid,t),(row["case_id"],row["time"]))
            label,lo,hi = next(v for v in TIME_BINS if v[0]==row["requested_time_bin"])
            self.assertTrue(lo<=t<hi)

    def test_exclusion_reads_actual_seeds_from_queue_history_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("entries","requests","failures"):
                (root/name).mkdir()
            (root/"requests"/"draw_0000000000000000011.json").write_text("{}")
            (root/"entries"/"draw_0000000000000000012.ready.json").write_text("{}")
            history=root/"history.jsonl"
            history.write_text('{"draw_seed": 13, "bank_selection_seed": 99}\n'
                               '{"cache_draw_seeds": [14,15]}\n{"incomplete":')
            checkpoint={"training_state":{"cache_recipes":[{"draw_seed":16}],
                "history":[{"cache_draw_seeds":[17]}],"bank_state":{
                    "pending_draw_seeds":[18],"active_draw_seeds":[19],"entries":[{"draw_seed":20}]}}}
            excluded,evidence=collect_seen_seeds(root,checkpoint,[history])
            self.assertEqual(excluded,set(range(11,21)))
            self.assertNotIn(99,excluded)
            self.assertEqual(evidence[0]["records"],2)

    def fixture(self, root):
        source=PatchSource(root)
        bank=root/"bank"
        write_worker_config(source,bank)
        config=ModelConfig(mu_scale=.02,patch=4,base=8)
        checkpoint={"step":123,"model_config":asdict(config),"training_state":{},
            "provenance":{**source.provenance,"online_source_provenance":source.provenance}}
        args=SimpleNamespace(checkpoint=str(root/"checkpoint.pt"),bank_dir=str(bank),output=str(root/"fresh"),
            patches_per_entry=4,min_mask_fraction=.9,threads=1,seed=20261020,entries_per_case=1,
            training_history=[],device="cpu")
        return source,config,checkpoint,args

    def test_generated_dataset_matches_training_inputs_and_never_writes_full_bridges(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp);source,config,checkpoint,args=self.fixture(root)
            stack.enter_context(patch("clinical.prepare_fresh_bridges.OnlineBridgeSource",return_value=source))
            stack.enter_context(patch("clinical.prepare_fresh_bridges.read_checkpoint",return_value=(checkpoint,"ckpt-sha")))
            report=build(args)
            self.assertTrue(source.closed)
            self.assertEqual(report["patches"],8)
            self.assertEqual(report["scope"],SCOPE)
            self.assertFalse(report["full_bridge_volumes_saved"])
            self.assertFalse(report["reservation"]["future_training_exclusion_enforced"])
            self.assertEqual(list((root/"bank").glob("**/*.pt")),[])
            self.assertEqual(sorted(p.name for p in (root/"fresh").iterdir()),["dataset.pt","manifest.json","reservation.json"])
            dataset,loaded_manifest=load_dataset(root/"fresh"/"dataset.pt")
            self.assertEqual(loaded_manifest["scope"],SCOPE)
            actual=batch_inputs(dataset,[0,1,2,3],"cpu")
            seed=dataset["entries"][0]["draw_seed"]
            payload=source.draw(seed)
            entry=prepare_entry(payload,config,checkpoint["provenance"],seed)
            plan=[(0,tuple(p["coords_zyx"])) for p in dataset["patches"][:4]]
            expected=microbatch([entry],plan,config,"cpu")
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertEqual(dataset["source_sha256"],canonical_sha256(source.provenance))

    def test_changed_source_is_rejected_before_any_bridge_draw(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp);source,config,checkpoint,args=self.fixture(root)
            source.base["roi_implementation_sha256"]="changed"
            stack.enter_context(patch("clinical.prepare_fresh_bridges.OnlineBridgeSource",return_value=source))
            stack.enter_context(patch("clinical.prepare_fresh_bridges.read_checkpoint",return_value=(checkpoint,"ckpt-sha")))
            with self.assertRaisesRegex(ValueError,"source differs"):
                build(args)
            self.assertEqual(source.calls,[])
            self.assertFalse((root/"fresh"/"dataset.pt").exists())
            self.assertTrue(source.closed)

    def test_reserved_seed_appearing_during_generation_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp);source,config,checkpoint,args=self.fixture(root)
            original=source.draw
            def draw(seed):
                payload=original(seed)
                requests=root/"bank"/"requests"
                requests.mkdir(exist_ok=True)
                (requests/f"draw_{seed:019d}.json").write_text("{}")
                return payload
            stack.enter_context(patch.object(source,"draw",side_effect=draw))
            stack.enter_context(patch("clinical.prepare_fresh_bridges.OnlineBridgeSource",return_value=source))
            stack.enter_context(patch("clinical.prepare_fresh_bridges.read_checkpoint",return_value=(checkpoint,"ckpt-sha")))
            with self.assertRaisesRegex(ValueError,"appeared in training during"):
                build(args)
            self.assertFalse((root/"fresh"/"dataset.pt").exists())


if __name__ == "__main__":
    unittest.main()
