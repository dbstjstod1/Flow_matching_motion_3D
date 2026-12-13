r"""Run the cohort adapter with paired native FP32 projection.

All run_on_ours.py arguments are accepted, plus --operator-microbatch (default
36) and --operator-warp native|fast (default native). Angle_batch, loss scaling,
optimizer, prior, precision, and update schedule retain the native adapter's
defaults.

The explicit experimental --operator-warp fast option keeps the native forward
and replaces the affine-grid backward with separable sums. Its floating-point
accumulation differs from native FP32; final reconstruction parity is unverified.

Example (from the repository root):
    python scripts/run_jrm_accelerated.py \
        --case refs/jrm-adm/data/ours_cohort/p00.pt \
        --vol 224 224 224 --seed 42

Relative input/output paths are resolved from the invocation directory. The
default output is refs/jrm-adm/data/recon_accelerated. Existing result files
are protected from overwrite, and each result includes operator metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
JRM = ROOT / "refs/jrm-adm"


def _resolve_paths(arguments):
    """Resolve CLI paths before entering the upstream working directory."""
    result = list(arguments)
    path_options = {"--case", "--out", "--model_path"}
    for i, token in enumerate(result):
        key, separator, value = token.partition("=")
        if key not in path_options:
            continue
        if separator:
            result[i] = key + "=" + str(Path(value).expanduser().resolve())
        elif i + 1 < len(result):
            result[i + 1] = str(Path(result[i + 1]).expanduser().resolve())
    return result


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--operator-microbatch", type=int, default=36)
    parser.add_argument("--operator-warp", choices=("native", "fast"), default="native")
    options, native_args = parser.parse_known_args()
    if options.operator_microbatch < 1:
        parser.error("--operator-microbatch must be positive")
    native_args = _resolve_paths(native_args)
    if not any(token == "--out" or token.startswith("--out=") for token in native_args):
        native_args += ["--out", str(JRM / "data/recon_accelerated")]

    io_parser = argparse.ArgumentParser(add_help=False)
    io_parser.add_argument("--case")
    io_parser.add_argument("--out", type=Path)
    paths, _ = io_parser.parse_known_args(native_args)
    help_requested = "--help" in native_args or "-h" in native_args
    if help_requested:
        print(__doc__)
        print("Additional operator options: --operator-microbatch N (default: 36), "
              "--operator-warp {native,fast} (default: native; fast is experimental)\n")
    if paths.case is None and not help_requested:
        parser.error("--case is required (an exported cohort .pt file)")
    result_path = None if paths.case is None else paths.out / (Path(paths.case).stem + "_result.pt")
    if result_path is not None and result_path.exists() and not help_requested:
        raise FileExistsError(f"Result already exists: {result_path}")

    sys.path[:0] = [str(ROOT / "scripts"), str(JRM)]
    import torch
    import run_on_ours
    from jrm_paired_operator import PairedExtractorRadonRigidWarper
    if options.operator_warp == "fast":
        from jrm_fast_warp import FastRigidWarper

    source_paths = [Path(__file__), ROOT / "scripts/jrm_paired_operator.py",
                    JRM / "src/physics/physics.py", JRM / "src/physics/composed_physics.py"]
    if options.operator_warp == "fast":
        source_paths.append(ROOT / "scripts/jrm_fast_warp.py")

    metadata = {
        "name": "paired_native_fp32_fast_warp" if options.operator_warp == "fast" else "paired_native_fp32",
        "metadata_version": 1,
        "implementation": "scripts/jrm_paired_operator.py",
        "operator_microbatch": options.operator_microbatch,
        "operator_warp": options.operator_warp,
        "experimental": options.operator_warp == "fast",
        "warp_gradient_note": (
            "Different affine-gradient evaluation order; observed FP32 gradient/state differences, final reconstruction parity unverified"
            if options.operator_warp == "fast" else "Upstream affine-grid backward unchanged"
        ),
        "logical_angle_batch_unchanged": True,
        "loss_normalization_unchanged": True,
        "projector": "installed torch_radon native single-angle calls",
        "warper": ("FastRigidWarper: native affine_grid/grid_sample forward, "
                   "separable affine-grid gradient sums (align_corners=False)"
                   if options.operator_warp == "fast" else
                   "upstream RigidWarper (affine_grid/grid_sample, align_corners=False)"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_paths
        },
    }

    def make_operator(extractor, radon, warper):
        if options.operator_warp == "fast":
            warper = FastRigidWarper()
        return PairedExtractorRadonRigidWarper(
            extractor, radon, warper, microbatch=options.operator_microbatch
        )

    original_operator = run_on_ours.ExtractorRadonRigidWarper
    original_save = torch.save
    original_argv = sys.argv
    original_cwd = Path.cwd()

    def save_with_metadata(obj, destination, *args, **kwargs):
        if result_path is not None and isinstance(destination, (str, os.PathLike)):
            if Path(destination).resolve() == result_path:
                if result_path.exists():
                    raise FileExistsError(f"Result appeared during inference: {result_path}")
                obj = {**obj, "operator_acceleration": metadata}
        return original_save(obj, destination, *args, **kwargs)

    run_on_ours.ExtractorRadonRigidWarper = make_operator
    torch.save = save_with_metadata
    try:
        os.chdir(JRM)
        sys.argv = [str(JRM / "run_on_ours.py"), *native_args]
        if not help_requested:
            print("Operator acceleration: " + json.dumps(metadata), flush=True)
        run_on_ours.main()
    finally:
        run_on_ours.ExtractorRadonRigidWarper = original_operator
        torch.save = original_save
        sys.argv = original_argv
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
