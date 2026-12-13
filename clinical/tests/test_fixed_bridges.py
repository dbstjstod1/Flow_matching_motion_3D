"""Fixed synthetic diagnostics test numerical parity and meaningful baselines."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import torch

from clinical.evaluate_fixed_bridges import (FORMAT, SCOPE, aggregate, batch_inputs,
    evaluate_checkpoint, extract_patches, load_dataset, metric_sums, select_entries, summarize)
from clinical.model import CHECKPOINT_FORMAT, ModelConfig, build_model
from clinical.tests.test_training_online import FakeSource
from clinical.train import file_sha256
from clinical.train_online import canonical_sha256, microbatch, prepare_entry
from clinical.train_cached import original_provenance


class FixedBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def fixture(self):
        source=FakeSource();config=ModelConfig(mu_scale=.02,patch=4,base=8)
        dataset={"format":FORMAT,"scope":SCOPE,"model_config":asdict(config),
            "source_provenance":source.provenance,"source_sha256":canonical_sha256(source.provenance),
            "volume_shape_zyx":[12]*3,"entries":[],"patches":[]}
        cache=[]
        for seed in (1,2):
            payload=source.draw(seed)
            ctx,patches=extract_patches(payload,config,source.provenance,
                torch.Generator().manual_seed(seed+100),count=2,minimum_fraction=.5)
            for patch in patches:patch["entry_index"]=len(dataset["entries"])
            dataset["entries"].append({"case_id":payload["case_id"],"draw_seed":seed,
                "time":float(payload["time"][0]),"actual_time_bin":"middle","context":ctx})
            dataset["patches"].extend(patches)
            cache.append(prepare_entry(payload,config,source.provenance,seed))
        return dataset,cache,config,source

    def test_metrics_perfect_zero_reverse_and_masked_outlier(self):
        target=torch.tensor([1.,2.,99.]);mask=torch.tensor([1.,1.,0.])
        perfect=summarize(metric_sums(target,target,mask),.02)
        self.assertEqual(perfect["normalized_mse"],0.)
        self.assertAlmostEqual(perfect["velocity_cosine"],1.)
        self.assertEqual(perfect["gain_along_target"],1.)
        zero=summarize(metric_sums(torch.zeros_like(target),target,mask),.02)
        self.assertEqual(zero["normalized_mse"],1.)
        self.assertEqual(zero["zero_velocity_mse_net"],2.5)
        self.assertIsNone(zero["velocity_cosine"])
        reversed=summarize(metric_sums(-target,target,mask),.02)
        self.assertEqual(reversed["normalized_mse"],4.)
        self.assertAlmostEqual(reversed["velocity_cosine"],-1.)
        self.assertEqual(reversed["gain_along_target"],-1.)
        self.assertEqual(reversed["valid_voxels"],2)

    def test_aggregation_uses_energy_weighted_ratio_not_mean_of_patch_ratios(self):
        rows=[metric_sums(torch.tensor([0.]),torch.tensor([1.]),torch.ones(1)),
              metric_sums(torch.tensor([10.]),torch.tensor([10.]),torch.ones(1))]
        result=aggregate(rows,.02)
        self.assertAlmostEqual(result["normalized_mse"],1/101)
        self.assertNotAlmostEqual(result["normalized_mse"],.5)

    def test_saved_patch_inputs_equal_existing_training_microbatch(self):
        dataset,cache,config,_=self.fixture()
        plan=[(p["entry_index"],tuple(p["coords_zyx"])) for p in dataset["patches"]]
        expected=microbatch(cache,plan,config,torch.device("cpu"))
        actual=batch_inputs(dataset,list(range(4)),"cpu")
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertNotEqual(dataset["patches"][0]["coords_zyx"],dataset["patches"][1]["coords_zyx"])

    def test_case_time_selection_balanced_and_missing_bin_explicit(self):
        records=[];metadata={}
        for cid,times in (("a",[.1,.5,.9,.95]),("b",[.05,.1,.2,.25])):
            for t in times:
                seed=len(records)+1;records.append({"case_id":cid,"draw_seed":seed})
                metadata[seed]={"draw_signature":{"time":t}}
        selected=select_entries(records,metadata,["a","b"])
        self.assertEqual(len(selected),6)
        self.assertEqual(len({s["record"]["draw_seed"] for s in selected}),6)
        self.assertTrue(all(s["bin_available"] for s in selected[:3]))
        self.assertEqual([s["bin_available"] for s in selected[3:]],[True,False,False])

    def test_dataset_content_tamper_rejected(self):
        dataset,_,_,_=self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"dataset.pt";torch.save(dataset,path)
            manifest={"format":FORMAT,"dataset_sha256":file_sha256(path),"source_sha256":dataset["source_sha256"],
                "model_config":dataset["model_config"],"patches":4}
            path.with_name("manifest.json").write_text(json.dumps(manifest))
            loaded,_=load_dataset(path);self.assertEqual(len(loaded["patches"]),4)
            dataset["patches"][0]["velocity_mu"].add_(1);torch.save(dataset,path)
            with self.assertRaisesRegex(ValueError,"content/hash"):load_dataset(path)

    def test_zero_model_measures_baseline_and_rejects_different_source(self):
        dataset,_,config,source=self.fixture()
        model=build_model(config)
        for parameter in model.parameters():parameter.data.zero_()
        checkpoint={"format":CHECKPOINT_FORMAT,"model_config":asdict(config),"state_dict":model.state_dict(),
            "step":10,"smoke_only":False,"weights_kind":"ema","provenance":original_provenance(source.provenance)}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"zero.pt";torch.save(checkpoint,path)
            result=evaluate_checkpoint(dataset,path,batch=2)
            self.assertEqual(result["global"]["normalized_mse"],1.)
            self.assertEqual(result["global"]["gain_along_target"],0.)
            self.assertEqual(len(result["patches"]),4)
            dataset["source_sha256"]="different"
            with self.assertRaisesRegex(ValueError,"source differs"):evaluate_checkpoint(dataset,path)


if __name__=="__main__":unittest.main()
