import json

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch

from clinical.comparators.autofocus import (
    generation_seeds, load_manifest, load_network, quality_input,
)


def test_refresh_changes_only_scheduled_slot_and_resumes_identically():
    initial = generation_seeds(2, 32, 0, 1, 123)
    refreshed = generation_seeds(2, 32, 3, 1, 123)
    assert sum(a != b for a, b in zip(initial, refreshed)) == 3
    assert len(set(refreshed)) == 32
    assert refreshed == generation_seeds(2, 32, 3, 1, 123)
    assert set(refreshed).isdisjoint(generation_seeds(1, 32, 3, 1, 123))


def test_physical_intensity_transform_keeps_gradients():
    volume = torch.full((16, 16, 16), 0.02, requires_grad=True)
    inp = quality_input(volume, size=8)
    assert inp.shape == (1, 1, 8, 8, 8)
    assert torch.allclose(inp, torch.full_like(inp, 0.024 / 0.054))
    inp.mean().backward()
    assert torch.isfinite(volume.grad).all() and (volume.grad > 0).all()


def test_manifest_rejects_patient_leakage():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "manifest.json"
        path.write_text(json.dumps({"normal_ids": ["a"], "motion_ids": ["a"]}))
        with unittest.TestCase().assertRaisesRegex(ValueError, "overlap"):
            load_manifest(path)


def test_original_quality_checkpoint_loads_and_freezes_input_gradient():
    from clinical.comparators.autofocus import DEFAULT_INIT
    net, _ = load_network(DEFAULT_INIT, torch.device("cpu"))
    net.freeze()
    value = torch.rand(1, 1, 16, 16, 16, requires_grad=True)
    net.score(value).mean().backward()
    assert torch.isfinite(value.grad).all() and value.grad.norm() > 0
    assert all(not p.requires_grad for p in net.parameters())


def test_checkpoint_zero_recovers_interrupted_initial_bank():
    from clinical.comparators.autofocus import parser, train
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        manifest, init, output = directory / "manifest.json", directory / "init.pt", directory / "run"
        manifest.write_text(json.dumps({"normal_ids": ["normal"], "motion_ids": ["motion"]}))
        init.write_bytes(b"stand-in provenance file for CPU optimizer recovery check")
        args = parser().parse_args(["train", "--manifest", str(manifest), "--output", str(output),
                                    "--init-checkpoint", str(init), "--steps", "2", "--monitor-every", "0"])
        tiny_net = lambda *unused: (torch.nn.Conv3d(1, 1, 1), {})
        with (patch("clinical.comparators.autofocus.check_device", return_value=torch.device("cpu")),
              patch("clinical.comparators.autofocus.load_network", side_effect=tiny_net),
              patch("clinical.comparators.autofocus.torch.cuda.get_rng_state", return_value=torch.tensor([1], dtype=torch.uint8)),
              patch("clinical.comparators.autofocus.torch.cuda.set_rng_state"),
              patch("clinical.comparators.autofocus.NormalPairBank") as bank):
            bank.return_value.ensure.side_effect = RuntimeError("interrupted pair construction")
            with unittest.TestCase().assertRaisesRegex(RuntimeError, "interrupted pair"):
                train(args)
            last = output / "checkpoint_last.pt"
            ck = torch.load(last, weights_only=False)
            assert ck["iter"] == 0 and ck["optimizer"]["state"] == {}
            bank.return_value.ensure.side_effect = None
            bank.return_value.draw.return_value = (torch.ones(1, 1, 2, 2, 2), torch.zeros(1, 1, 2, 2, 2))
            args.resume = str(last)
            train(args)
            final = torch.load(output / "checkpoint_final.pt", weights_only=False)
            assert final["iter"] == 2 and final["optimizer"]["state"]
            assert json.loads((output / "training_report.json").read_text())["status"] == "complete"


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in
                              globals().items() if name.startswith("test_"))


if __name__ == "__main__":
    unittest.main()
