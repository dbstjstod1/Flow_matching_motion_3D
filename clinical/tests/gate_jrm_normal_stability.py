#!/usr/bin/env python3
"""CPU gate for gross instability in a completed 100-step normal-case JRM run.

The nominal normal-case FDK is a diagnostic reference, NOT motion-free ground
truth. Passing detects none of the specified gross failures; it does not
establish clinical accuracy, image superiority, or motion-estimation accuracy.

Defaults: maximum translation norm 5 mm; maximum rotation-vector norm 5 deg;
DC ROI fraction above 90% MU_MAX no larger than max(2*baseline, baseline+.01);
prior and DC ROI RMSE versus the clipped normal FDK no larger than .01 mu.
All thresholds are explicit CLI options. Do not tune them on motion cases.

The expected checkpoint defaults to model_state_dict.pth beside the supplied
normal_fdk_cache directory. --checkpoint can identify it explicitly. Its bytes
must match both the report's declared checkpoint hash and its checkpoint file.
The gate always writes JSON, including on invalid/missing input, and returns
nonzero for any failure. It never allocates CUDA tensors or runs reconstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MU_MAX = .0193 * 3


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_repository_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def json_safe(value):
    """Keep failure reports serializable even for invalid NaN CLI thresholds."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def evaluate(report_path, normal_cache_path, *, checkpoint=None,
             max_translation_mm=5., max_rotation_deg=5.,
             high_mu_fraction=.9, saturation_multiplier=2.,
             saturation_margin=.01, max_rmse_mu=.01):
    thresholds = dict(max_translation_norm_mm=max_translation_mm,
                      max_rotation_angle_deg=max_rotation_deg,
                      high_mu_fraction=high_mu_fraction,
                      saturation_multiplier=saturation_multiplier,
                      saturation_margin=saturation_margin,
                      max_prior_and_dc_rmse_mu=max_rmse_mu)
    result = dict(schema="clinical-comparator.jrm.normal-stability-gate.v1",
                  status="failed", passed=False,
                  purpose="Gross-artifact diagnostic; normal nominal FDK is not ground truth",
                  limitations="Passing does not establish clinical or motion-estimation accuracy",
                  report=str(Path(report_path).resolve()), normal_cache=str(Path(normal_cache_path).resolve()),
                  thresholds=thresholds, checks=[], observations=[])

    def check(name, passed, **details):
        result["checks"].append(dict(name=name, passed=bool(passed), **details))
        return bool(passed)

    try:
        if not check("thresholds_valid", all(math.isfinite(v) and v >= 0 for v in thresholds.values())
                     and 0 < high_mu_fraction <= 1 and saturation_multiplier >= 1):
            return result
        report_path, normal_cache_path = Path(report_path), Path(normal_cache_path)
        report = json.loads(report_path.read_text())
        result["report_sha256"] = sha256(report_path)
        cache = torch.load(normal_cache_path, map_location="cpu", weights_only=False)
        result["normal_cache_sha256"] = sha256(normal_cache_path)
        config = report.get("provenance", {}).get("config", {})
        check("completed_100_step_inference", report.get("status") == "completed"
              and report.get("stage") == "infer" and report.get("outer_step") == 100
              and config.get("steps") == 100,
              status=report.get("status"), outer_step=report.get("outer_step"),
              configured_steps=config.get("steps"))
        check("case_id_matches_normal_cache", report.get("case_id") == cache.get("case_id")
              and config.get("case_id") == cache.get("case_id"),
              report_case=report.get("case_id"), cache_case=cache.get("case_id"))
        manifest_path = resolve_repository_path(config["manifest"])
        manifest = json.loads(manifest_path.read_text())
        case_id = cache.get("case_id")
        check("case_is_normal_cohort", case_id in manifest.get("normal_ids", [])
              and case_id not in manifest.get("motion_ids", []))
        check("manifest_file_hash", sha256(manifest_path) == report["provenance"].get("manifest_sha256"))
        canonical_manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        check("normal_cache_manifest_hash", canonical_manifest_hash == cache.get("manifest_sha256"))

        declared_checkpoint = resolve_repository_path(config["checkpoint"])
        expected_checkpoint = (Path(checkpoint) if checkpoint is not None else
                               normal_cache_path.parent.parent / "model_state_dict.pth")
        declared_hash = sha256(declared_checkpoint)
        expected_hash = sha256(expected_checkpoint)
        check("checkpoint_matches_report_and_normal_training", declared_hash == expected_hash
              and declared_hash == report["provenance"].get("checkpoint_sha256"),
              checkpoint=str(declared_checkpoint.resolve()),
              expected_checkpoint=str(expected_checkpoint.resolve()), sha256=declared_hash)

        reference = cache["mu"].detach().cpu().numpy()
        mask_raw = cache["mask"].detach().cpu().numpy()
        if not check("normal_cache_shape_and_values", reference.ndim == 3
                     and reference.shape == mask_raw.shape and np.isfinite(reference).all()
                     and np.isfinite(mask_raw).all() and np.isin(mask_raw, [0, 1]).all()
                     and bool(mask_raw.any()), shape=list(reference.shape)):
            return result
        mask = mask_raw.astype(bool)
        shape = tuple(reference.shape)
        check("reported_network_shape", report.get("network_shape") == list(shape)
              and report.get("volume_shape") == list(shape), expected=list(shape))

        arrays = {}
        required = ("volume_mu", "dc_volume_mu", "theta_hat_mm_rad", "projection_matrices")
        for name in required:
            entry = report.get("outputs", {}).get(name)
            if not check(name+"_artifact_declared", isinstance(entry, dict)
                         and isinstance(entry.get("file"), str) and isinstance(entry.get("sha256"), str)):
                continue
            path = report_path.parent / entry["file"]
            if not check(name+"_file_exists", path.is_file(), file=str(path)):
                continue
            if not check(name+"_sha256", sha256(path) == entry["sha256"]):
                continue
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if not check(name+"_finite_float", np.issubdtype(value.dtype, np.floating)
                         and bool(np.isfinite(value).all()), shape=list(value.shape)):
                continue
            arrays[name] = value

        for name in ("volume_mu", "dc_volume_mu"):
            if name in arrays and not check(name+"_shape", arrays[name].shape == shape,
                                            actual=list(arrays[name].shape), expected=list(shape)):
                del arrays[name]
        pose = arrays.get("theta_hat_mm_rad")
        cameras = arrays.get("projection_matrices")
        pose_valid = pose is not None and check("pose_shape", pose.ndim == 2 and pose.shape[1] == 6
                                               and len(pose) > 0, actual=list(pose.shape))
        if cameras is not None:
            check("projection_matrix_shape", cameras.ndim == 3 and cameras.shape[1:] == (3, 4)
                  and len(cameras) > 0 and (not pose_valid or len(cameras) == len(pose)),
                  actual=list(cameras.shape))
        if pose_valid:
            translation = float(np.linalg.norm(pose[:, :3].astype(np.float64), axis=1).max())
            rotation = float(np.rad2deg(np.linalg.norm(pose[:, 3:].astype(np.float64), axis=1)).max())
            check("translation_gross_stability", translation <= max_translation_mm,
                  observed_max_norm_mm=translation, threshold_mm=max_translation_mm)
            check("rotation_gross_stability", rotation <= max_rotation_deg,
                  observed_max_angle_deg=rotation, threshold_deg=max_rotation_deg)

        clipped_reference = np.clip(reference[mask], 0, MU_MAX).astype(np.float64)
        baseline_fraction = float(np.mean(clipped_reference > high_mu_fraction*MU_MAX))
        saturation_limit = max(saturation_multiplier*baseline_fraction,
                               baseline_fraction+saturation_margin)
        metrics = dict(baseline_high_mu_fraction=baseline_fraction,
                       dc_high_mu_fraction_limit=saturation_limit)
        for name, label in (("volume_mu", "prior"), ("dc_volume_mu", "dc")):
            if name not in arrays:
                continue
            values = arrays[name][mask].astype(np.float64)
            rmse = float(np.sqrt(np.mean((values-clipped_reference)**2)))
            fraction = float(np.mean(values > high_mu_fraction*MU_MAX))
            metrics[label] = dict(rmse_vs_clipped_normal_fdk_mu=rmse,
                                  high_mu_fraction=fraction, roi_mean_mu=float(values.mean()))
            check(label+"_gross_rmse", rmse <= max_rmse_mu,
                  observed_rmse_mu=rmse, threshold_mu=max_rmse_mu)
            if label == "dc":
                check("dc_upper_plateau_gross_stability", fraction <= saturation_limit,
                      observed_fraction=fraction, threshold_fraction=saturation_limit,
                      baseline_fraction=baseline_fraction)
        result["metrics"] = metrics
        result["observations"].append(
            "Pose limits flag gross drift relative to the nominal camera geometry; normal acquisition is not assumed to have exactly zero patient motion.")
        result["observations"].append(
            "RMSE and upper-plateau checks detect severe deformation/intensity failures, not clinical improvement relative to FDK.")
    except Exception as exc:
        check("input_or_evaluation_error", False, error=f"{type(exc).__name__}: {exc}")
    finally:
        result["failed_checks"] = [entry["name"] for entry in result["checks"] if not entry["passed"]]
        result["passed"] = bool(result["checks"]) and not result["failed_checks"]
        result["status"] = "passed" if result["passed"] else "failed"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--normal-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-translation-mm", type=float, default=5.)
    parser.add_argument("--max-rotation-deg", type=float, default=5.)
    parser.add_argument("--high-mu-fraction", type=float, default=.9)
    parser.add_argument("--saturation-multiplier", type=float, default=2.)
    parser.add_argument("--saturation-margin", type=float, default=.01)
    parser.add_argument("--max-rmse-mu", type=float, default=.01)
    args = parser.parse_args(argv)
    result = evaluate(args.report, args.normal_cache, checkpoint=args.checkpoint,
                      max_translation_mm=args.max_translation_mm, max_rotation_deg=args.max_rotation_deg,
                      high_mu_fraction=args.high_mu_fraction, saturation_multiplier=args.saturation_multiplier,
                      saturation_margin=args.saturation_margin, max_rmse_mu=args.max_rmse_mu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name+f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False)+"\n")
    temporary.replace(args.output)
    print(json.dumps(dict(status=result["status"], output=str(args.output), failed_checks=result["failed_checks"])))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
