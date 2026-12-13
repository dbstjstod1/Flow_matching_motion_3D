"""Portable clinical loading and binding of runs to validated data/operators."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = ROOT / "data/motion3d_dataset"
# Keep the historical name for readers of archived all-purpose reports.
GATE_SCHEMA = "clinical_fm3d.reconstruction-gate.v1"
PURPOSE_GATE_SCHEMA = "clinical_fm3d.reconstruction-gate.v2"
ARRAY_KEYS = ("volume", "baseline", "fov_mask", "projections", "geometry", "projection_matrices")
LEGACY_GATE_CHECKS = ("payload_integrity", "coordinate_convention", "native_reference_agreement",
                      "full_volume_support", "projection_consistency", "leap_cuda_backend",
                      "operator_geometry_gradient", "full_acquisition", "full_scan_supported",
                      "operator_sources_stable")
COMMON_GATE_CHECKS = tuple(name for name in LEGACY_GATE_CHECKS if name != "projection_consistency") + (
    "projection_data_integrity",)
PURPOSE_GATE_CHECKS = {"training": COMMON_GATE_CHECKS,
                       "inference": COMMON_GATE_CHECKS + ("projection_consistency",)}
GATE_THRESHOLDS = {"reference_relative_rmse_max": .15, "reference_correlation_min": .95,
                   "projection_relative_rmse_max": .25, "projection_valid_fraction_min": .95}
GATE_CHECK_REASONS = {
    "payload_integrity": "Packaged payload integrity not established",
    "coordinate_convention": "Native detector sampler/orientation source convention not verified",
    "native_reference_agreement": "Reconstruction has not matched the stored native FDK within fixed thresholds",
    "full_volume_support": "Full original reconstruction support not established",
    "projection_consistency": "Full-support production forward projection agreement not established",
    "projection_data_integrity": "Finite, nonempty measured/projected data with at least 95% valid rays not established",
    "leap_cuda_backend": "Production LEAP Joseph/VD CUDA backend not validated",
    "operator_geometry_gradient": "Production geometry gradient/tangent checks not passed",
    "full_acquisition": "Diagnostic detector/view subsampling cannot certify the full acquisition",
    "full_scan_supported": "240 degree short scans are not supported by this FDK path",
    "operator_sources_stable": "Operator/validation implementation changed during validation",
}


class GateError(RuntimeError):
    """The requested clinical operation is not covered by a passed integrity gate."""


def package_loader(package=DEFAULT_PACKAGE):
    package = Path(package).expanduser().resolve()
    if package.name == "data" and (package.parent / "dataset.py").exists():
        package = package.parent
    spec = importlib.util.spec_from_file_location("fm3d_clinical_package_loader", package / "dataset.py")
    if spec is None or spec.loader is None:
        raise FileNotFoundError(package / "dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return package, module.MotionDataset


def load_case(package=DEFAULT_PACKAGE, case_id=None):
    if not case_id:
        raise ValueError("An explicit case_id is required")
    package, loader = package_loader(package)
    ds = loader(package, cohort=None, include_projections=True)
    sample = ds[case_id]
    row = next(row for row in ds.records if row["case_id"] == case_id)
    sample["_package"] = str(package)
    sample["_paths"] = {key: str(package / "data" / value) for key, value in row["paths"].items()}
    return sample


def close_case(sample):
    for value in sample.values():
        if isinstance(value, np.memmap):
            value._mmap.close()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def case_fingerprint(sample):
    """Bind to metadata bytes and current array size/mtime after gate's full hashes.

    Full payload validation is done by the gate. This lightweight identity detects
    subsequent ordinary edits without hashing gigabytes on every training step.
    """
    files = {}
    for key, name in sorted(sample["_paths"].items()):
        path = Path(name)
        stat = path.stat()
        files[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    value = {"case_id": sample["case_id"], "files": files,
             "metadata_sha256": file_sha256(sample["_paths"]["metadata"])}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


data_fingerprint = case_fingerprint


def operator_source_hashes():
    names = ("clinical/geometry.py", "clinical/operator.py", "clinical/runtime.py",
             "clinical/gate.py", "clinical/data.py", "clinical/source_convention.py",
             "clinical/native_filter.py", "clinical/native_reference.py",
             "fm3d/leap_projector.py", "fm3d/projector_3d.py", "fm3d/filters.py",
             "fm3d/geometry_3d.py", "fm3d/triton_leap_grad.py", "fm3d/rigid_motion.py")
    hashes = {name: file_sha256(ROOT / name) for name in names if (ROOT / name).exists()}
    spec = importlib.util.find_spec("leapctype")
    if spec is not None and spec.origin:
        binding = Path(spec.origin).resolve()
        hashes["external/leapctype.py"] = file_sha256(binding)
        libraries = sorted(binding.parent.glob("*leapct*.so")) + sorted(binding.parent.glob("*leapct*.dll"))
        backup = binding.parent.parent / "build/lib/libleapct.so"
        if backup.exists():
            libraries.append(backup)
        for library in libraries:
            hashes["external/" + str(library.resolve())] = file_sha256(library)
    return hashes


def read_json(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject)


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def projection_data_integrity(metrics):
    """The measured-fit cutoff is separate from basic projection validity."""
    if not isinstance(metrics, dict):
        return False
    values = [metrics.get(name) for name in ("relative_rmse", "valid_fraction", "measured_valid_l2")]
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not np.isfinite(value) for value in values):
        return False
    residual, fraction, measured_norm = values
    return bool(residual >= 0 and GATE_THRESHOLDS["projection_valid_fraction_min"] <= fraction <= 1
                and measured_norm > 1e-12 and metrics.get("measured_finite") is True
                and metrics.get("predicted_finite") is True
                and metrics.get("fitted_scale_applied") is False)


def gate_purpose_evaluations(report):
    """Evaluate the fixed v2 contract; neither labels nor user flags replace evidence.

    Training uses synthetic A(seed) bridge pairs. The measured A(FDK(y))-y
    residual remains reported, but its magnitude is not a motion/seed label.
    Measured inference retains the original residual limit.
    """
    checks = dict(report.get("checks", {}))
    metrics = report.get("projection_consistency", {})
    integrity = projection_data_integrity(metrics)
    checks["projection_data_integrity"] = checks.get("projection_data_integrity") is True and integrity
    checks["projection_consistency"] = (checks.get("projection_consistency") is True and integrity
                                        and metrics["relative_rmse"] <= GATE_THRESHOLDS["projection_relative_rmse_max"])
    evaluations = {}
    for purpose, required in PURPOSE_GATE_CHECKS.items():
        blockers = [f"{name}: {GATE_CHECK_REASONS[name]}" for name in required if checks.get(name) is not True]
        if "error" in report:
            blockers.append("Gate execution error: " + str(report["error"]))
        evaluations[purpose] = {"status": "blocked" if blockers else "passed",
                                "required_checks": list(required), "blockers": blockers}
    return evaluations


def set_gate_purposes(report, requested_purpose):
    """Attach explicit per-purpose results; top-level status serves the CLI request."""
    if requested_purpose not in PURPOSE_GATE_CHECKS:
        raise ValueError("Gate purpose must be training or inference")
    evaluations = gate_purpose_evaluations(report)
    selected = evaluations[requested_purpose]
    report.update(requested_purpose=requested_purpose, status_scope="requested_purpose",
                  purpose_evaluations=evaluations, status=selected["status"],
                  blockers=list(selected["blockers"]),
                  permitted_purposes=[purpose for purpose, result in evaluations.items()
                                      if result["status"] == "passed"])
    return report


def require_gate(report_path, case_id, fingerprint, purpose="inference"):
    if purpose not in PURPOSE_GATE_CHECKS:
        raise GateError("Gate purpose must be training or inference")
    report_path = Path(report_path).resolve()
    report = read_json(report_path)
    if report.get("schema") not in (GATE_SCHEMA, PURPOSE_GATE_SCHEMA):
        raise GateError("Expected a clinical reconstruction gate report, not a packaging audit")
    if report.get("case_id") != case_id or report.get("data_fingerprint") != fingerprint:
        raise GateError("Gate case/data fingerprint does not match the current clinical input")
    if report["schema"] == GATE_SCHEMA:
        # Never reinterpret a blocked historical v1 as a training authorization.
        # Its original strict all-purpose contract and source binding still apply.
        if (report.get("status") != "passed" or "error" in report
                or purpose not in report.get("permitted_purposes", [])):
            raise GateError("Clinical reconstruction gate has not passed: " +
                            "; ".join(report.get("blockers", ["missing validation"])))
        missing = [name for name in LEGACY_GATE_CHECKS if report.get("checks", {}).get(name) is not True]
        if missing:
            raise GateError("Incomplete gate evidence: " + ", ".join(missing))
    else:
        expected = gate_purpose_evaluations(report)
        requested = report.get("requested_purpose")
        allowed = [name for name, result in expected.items() if result["status"] == "passed"]
        if (requested not in expected or report.get("status_scope") != "requested_purpose"
                or report.get("purpose_evaluations") != expected
                or report.get("permitted_purposes") != allowed
                or report.get("status") != expected[requested]["status"]
                or report.get("blockers") != expected[requested]["blockers"]
                or report.get("thresholds") != GATE_THRESHOLDS):
            raise GateError("Inconsistent or incomplete purpose-specific gate evidence")
        if expected[purpose]["status"] != "passed":
            raise GateError(f"Clinical reconstruction gate has not passed for {purpose}: " +
                            "; ".join(expected[purpose]["blockers"]))
    if report.get("operator_source_hashes") != operator_source_hashes():
        raise GateError("Operator implementation changed since validation; rerun the gate")
    report["_report_path"] = str(report_path)
    report["_report_sha256"] = file_sha256(report_path)
    return report
