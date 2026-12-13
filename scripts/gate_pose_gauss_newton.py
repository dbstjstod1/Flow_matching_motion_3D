"""Gate: the fused Gauss-Newton kernel reproduces the six-tangent pose linearization.

Runs on one simulated CQ500 scan (GPU). Compares the per-view 6x6 curvature, residual gradient
and squared residual of `_linearize_fused` with the reference `_linearize` on the full grid and
on the 2x coarse grid, and prints both timings.

    python scripts/gate_pose_gauss_newton.py [--run 0 --seed 1000]
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fm3d import rigid_pose_quadratic as rpq
from fm3d.geometry_3d import detector_coords_3d
from fm3d.motion_estimation import make_estimator
from scripts.run_posterior3d import build_world


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "logs/fm3d_linbridge/ckpt_iter500000.pth")
    parser.add_argument("--run", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    world = build_world(ckpt=args.ckpt, root=str(ROOT / "data/CQ500"), split="test", run=args.run,
                        motion_kind="akima", seed=args.seed, trans_mm=10., rot_deg=10.)
    gen, y, device = world["gen"], world["y"][0], world["y"].device
    image = world["gt3"].clamp_min(0)
    generator = torch.Generator(device=device).manual_seed(0)
    offset = torch.randn(world["theta_true"].shape, device=device, generator=generator)
    pose = world["theta_true"] + 0.5 * offset * offset.new_tensor([1, 1, 1, .01, .01, .01])
    scales = pose.new_tensor([1., 1., 1., .01, .01, .01])

    coarse_cfg = replace(gen.cfg, det_bin=2 * gen.cfg.det_bin)
    grids = {
        "full": (gen.cfg, gen.u_coords, gen.v_coords, gen.dx, image, y),
        "coarse": (coarse_cfg, *detector_coords_3d(coarse_cfg, device=device), 2 * gen.dx,
                   F.avg_pool3d(image[None, None], 2)[0, 0], F.avg_pool2d(y[None], 2)[0]),
    }
    worst = 0.
    for name, (cfg, u, v, voxel, volume, observations) in grids.items():
        est = make_estimator("net", cfg, gen.P_nom, u, v, device, lr=3e-3, dx=voxel, dy=voxel, dz=voxel,
                             loss="l2", views_per_iter=24)
        rpq._linearize_fused(est, volume, observations, pose, scales, 0.02)      # compile
        start = clock()
        fused = rpq._linearize_fused(est, volume, observations, pose, scales, 0.02)
        fused_seconds = clock() - start
        start = clock()
        reference = rpq._linearize(est, volume, observations, pose, scales, 24, 0.02)
        reference_seconds = clock() - start
        errors = [float((a.double() - b.double()).norm() / b.double().norm())
                  for a, b in zip(fused, reference)]
        worst = max(worst, *errors)
        print(f"{name:6s} | relative difference: curvature {errors[0]:.2e}, gradient {errors[1]:.2e}, "
              f"squared residual {errors[2]:.2e} | fused {fused_seconds*1e3:.0f} ms, "
              f"six tangents {reference_seconds*1e3:.0f} ms ({reference_seconds/fused_seconds:.1f}x)",
              flush=True)
    passed = worst < 2e-3
    print("PASS" if passed else "FAIL", f"(worst relative difference {worst:.2e}, bar 2e-3)")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
