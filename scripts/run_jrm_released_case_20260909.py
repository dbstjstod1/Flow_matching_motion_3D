"""Run the released prior with the existing cohort adapter and passive pose tracing.

The upstream sampler/optimizers are unmodified. Pose observations are made after
each DDIM transition; they never enter either optimization subproblem.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
JRM = ROOT / "refs/jrm-adm"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(JRM)]
import torch
from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
from fm3d.rigid_motion import (_project_points, apply_rigid_motion,
                              rigid_motion_matrices, sphere_points, zero_centre_gauge)
from jrm_theta_convert import jrm_thetas_to_ours
from src.sampler.adaptative_diffusion_sampler import AdaptativeDiffusionSampler


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class MotionRecorder:
    def __init__(self, directory, theta_true, steps=100):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if (self.directory / "motion_history.pt").exists():
            raise RuntimeError("Trace already exists; preserve it rather than overwrite an earlier run.")
        self.truth = theta_true.detach().cpu().double().clone()
        self.steps = steps
        self.P = build_conebeam_orbit(ConeBeam3DConfig.thies(n_views=len(self.truth)),
                                      device="cpu", dtype=torch.float64)
        self.points = sphere_points(dtype=torch.float64)
        self.target_uv = _project_points(
            apply_rigid_motion(self.P, rigid_motion_matrices(self.truth)), self.points)
        self.affines, self.poses, self.rows = [], [], []
        self.started = time.perf_counter()
        self.overhead_seconds = 0.

    def observe(self, affines, diffusion_time=None, next_diffusion_time=None):
        start = time.perf_counter()
        step = len(self.rows)
        assert step <= self.steps
        saved = affines.detach().cpu().clone()
        assert saved.shape == (len(self.truth), 3, 4) and torch.isfinite(saved).all()
        # Match the native scoring converter's float32 affine input.
        theta = jrm_thetas_to_ours(saved.float()).double()
        with torch.no_grad():
            values = {}
            for key, estimate in (("rpe_raw_mm", theta),
                                  ("rpe_zero_mean_mm", zero_centre_gauge(theta))):
                uv = _project_points(
                    apply_rigid_motion(self.P, rigid_motion_matrices(estimate)), self.points)
                values[key] = float((uv - self.target_uv).norm(dim=-1).mean())
        self.affines.append(saved)
        self.poses.append(theta)
        row = dict(completed_steps=step, elapsed_seconds=start-self.started,
                   diffusion_time=None if diffusion_time is None else int(diffusion_time),
                   next_diffusion_time=None if next_diffusion_time is None else int(next_diffusion_time),
                   **values)
        self.rows.append(row)
        payload = dict(completed_steps=list(range(step+1)), thetas_hist=torch.stack(self.affines),
                       theta_hist=torch.stack(self.poses), theta_true=self.truth,
                       observations=self.rows, complete=step == self.steps,
                       expected_steps=self.steps,
                       metric="Detector-plane RPE on 300 fixed points; zero-mean gauge independent of GT.",
                       step_definition="Initial pose at 0; after a full sampling cycle at steps 1..100.")
        tmp = self.directory / "motion_history.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(self.directory / "motion_history.pt")
        tmp = self.directory / "rpe.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(self.rows)
        tmp.replace(self.directory / "rpe.csv")
        self.overhead_seconds += time.perf_counter()-start
        atomic_json(self.directory / "progress.json",
                    dict(**row, expected_steps=self.steps, complete=step == self.steps,
                         trace_overhead_seconds=self.overhead_seconds))
        print("TRACE " + json.dumps(row), flush=True)


def traced_sampler_class(base_class, recorder):
    class TracedSampler(base_class):
        def blind_step(self, *args, **kwargs):
            result = super().blind_step(*args, **kwargs)
            self.trace_current_thetas = result[0]
            return result

        def sample(self, *args, **kwargs):
            initial = kwargs["thetas"] if "thetas" in kwargs else args[1]
            recorder.observe(initial)
            original_transition = self.one_step_sampler.sample_one_step

            def transition(xt, x0, x0_no_step, time_step, prev_time_step):
                result = original_transition(xt, x0, x0_no_step, time_step, prev_time_step)
                recorder.observe(self.trace_current_thetas, time_step, prev_time_step)
                return result

            self.one_step_sampler.sample_one_step = transition
            try:
                result = super().sample(*args, **kwargs)
                assert len(recorder.rows) == recorder.steps + 1
                assert torch.equal(recorder.affines[-1], result[1].detach().cpu())
                return result
            finally:
                self.one_step_sampler.sample_one_step = original_transition
    return TracedSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=JRM / "weights/model_state_dict.pth")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "data/fm3d_test30_databridge")
    parser.add_argument("--soft-tissue-trace", action="store_true")
    args = parser.parse_args()
    assert 0 <= args.patient < 30
    out = args.run_dir.resolve()
    tag = f"p{args.patient:02d}"
    case_path = JRM / "data/ours_cohort" / f"{tag}.pt"
    case = torch.load(case_path, map_location="cpu", weights_only=False, mmap=True)
    reference = torch.load(args.reference_dir / tag / "result.pt",
                           map_location="cpu", weights_only=False, mmap=True)
    assert torch.equal(case["theta_true"], reference["theta_true"])
    assert not (out / "recon" / f"{tag}_result.pt").exists()
    recorder = MotionRecorder(out / "traces" / tag, case["theta_true"])
    del case, reference
    import run_on_ours
    sampler_class = traced_sampler_class(AdaptativeDiffusionSampler, recorder)
    if args.soft_tissue_trace:
        from jrm_soft_tissue_trace import with_soft_tissue_trace
        sampler_class = with_soft_tissue_trace(sampler_class, out / "diagnostics/soft_tissue/trajectory" / tag)
    run_on_ours.AdaptativeDiffusionSampler = sampler_class
    os.chdir(JRM)
    sys.argv = ["run_on_ours.py", "--case", str(case_path), "--out", str(out / "recon"),
                "--vol", "224", "224", "224", "--gamma", "10000", "--angle_batch", "36",
                "--prior_zflip", "--model_path", str(args.model_path.resolve()),
                "--update_schedule", "released", "--seed", "42"]
    run_on_ours.main()


if __name__ == "__main__":
    main()
