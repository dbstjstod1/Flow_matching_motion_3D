"""CPU gate: passive tracing preserves the actual released sampler's outputs and RNG."""
from pathlib import Path
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import torch
from run_jrm_released_case_20260909 import (
    MotionRecorder, traced_sampler_class, AdaptativeDiffusionSampler)
from src.sampler.diffusion_utils import OneStepDDIMSampler
from fm3d.rigid_motion import reprojection_error, zero_centre_gauge


class Identity:
    def transform(self, x): return x
    def transposed_transform(self, x): return x


class Model:
    def __call__(self, x, t): return x * .9


class ImageSolver:
    def __init__(self): self.calls = []
    def solve(self, x, theta, b, model, gamma, iterations):
        self.calls.append(iterations)
        return model + torch.randn_like(model) * .01


class MotionSolver:
    def __init__(self):
        self.calls = []
        self.motion_pattern_generator = self
    def solve(self, x, b, iterations):
        self.calls.append(iterations)
        theta = torch.eye(3, 4).repeat(360, 1, 1)
        theta[:, :, 3] = torch.randn(360, 3) * .1 + len(self.calls)*.001
        return theta, theta.clone()
    def get_control_points(self): return torch.zeros(6, 30)


class Transition(OneStepDDIMSampler):
    def __init__(self):
        self.T, self.steps = 1000, 100
    def sample_one_step(self, xt, x0, x0_no_step, time_step, prev_time_step):
        return .4*xt + .6*x0 + torch.randn_like(xt)*.01


def execute(cls):
    image, motion = ImageSolver(), MotionSolver()
    sampler = cls(model=Model(), operator=Identity(), data_fidelity=None,
                  x_solver=image, motion_solver=motion, one_step_sampler=Transition())
    torch.manual_seed(9842)
    xt = torch.randn(1,1,4,4,4)
    initial = torch.eye(3,4).repeat(360,1,1)
    with patch("torch.cuda.empty_cache"), patch("torch.cuda.reset_peak_memory_stats"):
        outputs = sampler.sample(xt=xt, thetas=initial, b=torch.zeros(1), gamma=10000.)
    return outputs, torch.get_rng_state(), image.calls, motion.calls


def main():
    torch.set_num_threads(2)
    run = ROOT / "data/jrm_released_weights_test30_20260909"
    directory = Path(tempfile.mkdtemp(prefix="jrm_passive_trace_validation_"))
    truth = torch.load(ROOT/"data/fm3d_test30_databridge/p00/result.pt",
                       map_location="cpu",weights_only=False,mmap=True)["theta_true"]
    recorder = MotionRecorder(directory, truth)
    with (run/"trace_validation.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        base, rng_base, images_base, motions_base = execute(AdaptativeDiffusionSampler)
        traced, rng_traced, images_traced, motions_traced = execute(
            traced_sampler_class(AdaptativeDiffusionSampler, recorder))
        assert all(torch.equal(a,b) for a,b in zip(base,traced))
        assert torch.equal(rng_base,rng_traced)
        assert images_base == images_traced == [15]*10+[10]*90
        assert motions_base == motions_traced == [10]*10+[5]*90
        assert len(recorder.rows)==101
        assert recorder.rows[0]["completed_steps"]==0
        assert recorder.rows[-1]["completed_steps"]==100
        assert recorder.rows[1]["diffusion_time"]==991 and recorder.rows[-1]["diffusion_time"]==1
        assert torch.equal(recorder.affines[-1],traced[1])
        theta = recorder.poses[-1]
        raw = reprojection_error(theta,truth.double(),recorder.P)["rpe_mm"]
        zc = reprojection_error(zero_centre_gauge(theta),truth.double(),recorder.P)["rpe_mm"]
        assert abs(raw-recorder.rows[-1]["rpe_raw_mm"])<1e-12
        assert abs(zc-recorder.rows[-1]["rpe_zero_mean_mm"])<1e-12
    audit = dict(passed=True, cpu_only=True, scope="Actual100-step released sampler with lightweight deterministic/stochastic test subproblems.",
                 outputs_bit_identical=True, rng_state_bit_identical=True, initial_plus_steps=101,
                 image_updates=1050,motion_updates=550, metric_reference_equal=True,
                 temporary_trace_directory=str(directory),
                 source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__).resolve(), ROOT/"scripts/run_jrm_released_case_20260909.py",
                              ROOT/"refs/jrm-adm/src/sampler/adaptative_diffusion_sampler.py")})
    (run/"trace_validation.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit),flush=True)


if __name__=="__main__":
    main()
