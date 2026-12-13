"""Gate: the fused ordered-subsets sweep reproduces the reference statements.

Runs `RigidEndpointADMM` twice on one simulated CQ500 scan (GPU): once on the fused kernels
(residual inside the forward ray pass, one-pass image update) and once on the reference path
(LEAP forward, PyTorch image arithmetic). Two consecutive calls are compared, so the second
exercises the persisted split and dual variables. Prints both timings.

    python scripts/gate_endpoint_admm_fused.py [--run 0 --seed 1000]
"""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fm3d.rigid_endpoint_admm import RigidEndpointADMM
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
    gen, y = world["gen"], world["y"][0]
    start = gen.fdk(y[None], gen.P_nom[None])[0]
    poses = (world["theta_true"] * 0.9, world["theta_true"])

    outputs, seconds = {}, {}
    for name in ("fused", "reference"):
        admm = RigidEndpointADMM(gen, y)
        if name == "reference":
            admm.fused = False
        elif not admm.fused:
            raise SystemExit("The fused path is unavailable on this acquisition")
        image, results = start, []
        for pose in poses:
            image = admm(image, pose)
            results.append(image)
        tick = clock()
        admm(image, poses[-1])
        seconds[name] = clock() - tick
        outputs[name] = results
    worst = 0.
    for index, (a, b) in enumerate(zip(outputs["fused"], outputs["reference"])):
        difference = float((a - b).norm() / b.norm())
        worst = max(worst, difference)
        print(f"call {index + 1}: relative difference {difference:.2e} "
              f"(max voxel {float((a - b).abs().max()):.2e} of peak {float(b.max()):.3f})")
    print(f"one call: fused {seconds['fused']*1e3:.0f} ms, reference {seconds['reference']*1e3:.0f} ms "
          f"({seconds['reference']/seconds['fused']:.2f}x)")
    passed = worst < 2e-3
    print("PASS" if passed else "FAIL", f"(worst relative difference {worst:.2e}, bar 2e-3)")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
