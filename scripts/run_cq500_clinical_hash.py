"""Use the clinical normalized Hash-INR estimator inside the CQ500 posterior loop.

Image-prior weights, synthetic measurements, image updates and evaluation are the
existing CQ500 protocol. Only the scan-specific pose estimator is replaced.
Optional --relative-l1 and --relative-smooth coefficients default to the clinical
values 1 and 10000. These wrapper flags are removed before posterior parsing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_wrapper_options(argv):
    """Consume only this wrapper's coefficient flags; preserve posterior arguments."""
    def coefficient(value):
        parsed = float(value)
        if not math.isfinite(parsed) or parsed < 0:
            raise argparse.ArgumentTypeError("coefficient must be finite and nonnegative")
        return parsed

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--relative-l1", type=coefficient, default=1.0)
    parser.add_argument("--relative-smooth", type=coefficient, default=1e4)
    return parser.parse_known_args(argv)


def main():
    coefficients, argv = parse_wrapper_options(sys.argv[1:])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("This experiment is restricted to physical GPU 1.")
    import torch
    import run_posterior3d as posterior
    from clinical_hash_estimator import ClinicalHashEstimator

    required = {"--estimator": "net", "--loss": "l2si", "--lr": "0.001"}
    for option, value in required.items():
        if option not in argv or argv[argv.index(option) + 1] != value:
            raise ValueError(f"Clinical configuration requires {option} {value}")
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    estimators = []
    original_world = posterior.build_world

    def build_world(**kw):
        world = original_world(**kw)
        gen, measured = world["gen"], world["y"]
        original_fdk = gen.fdk

        def fdk_with_baseline(y, geometry, *args, **kwargs):
            reconstructed = original_fdk(y, geometry, *args, **kwargs)
            if estimators and not getattr(estimators[0], "_cq500_baseline_initialized", False):
                # This is the exact cold FDK constructed by posterior.main after
                # estimator creation, before any prior or data updates.
                if y is not measured or not torch.equal(geometry, gen.P_nom[None]):
                    raise RuntimeError("Unexpected FDK before cold-image normalization.")
                est = estimators[0]
                est.initialize_baseline(
                    reconstructed[0], measured[0], P_nom=gen.P_nom,
                    u=gen.u_coords, v=gen.v_coords,
                    dx=gen.dx, dy=gen.dy, dz=gen.dz, chunk_views=40)
                est._cq500_baseline_initialized = True
                write_metadata(est, "initialized")
            return reconstructed

        gen.fdk = fdk_with_baseline
        return world

    def make_estimator(name, *args, **kw):
        if name != "net":
            raise ValueError("Only the clinical Hash-INR estimator is supported.")
        est = ClinicalHashEstimator(
            *args, relative_l1=coefficients.relative_l1,
            relative_smooth=coefficients.relative_smooth, **kw)
        estimators.append(est)
        return est

    def write_metadata(est, status):
        details = est.diagnostic_config()
        details.update(
            status=status,
            baseline_scope="Full-grid initial uncorrected FDK before first prior update; fixed through coarse-to-fine fitting.",
            image_prior="CQ500-trained checkpoint supplied by --ckpt; no clinical image-prior weights.",
            gpu_physical_index=1)
        if status == "complete":
            details["pose_activity"] = est.pose_activity()
        target = out / "estimator_config.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    posterior.build_world = build_world
    posterior.make_estimator = make_estimator
    sys.argv = [sys.argv[0], *argv]
    posterior.main()
    if len(estimators) != 1 or not estimators[0]._cq500_baseline_initialized:
        raise RuntimeError("Clinical estimator was not initialized exactly once.")
    write_metadata(estimators[0], "complete")


if __name__ == "__main__":
    main()
