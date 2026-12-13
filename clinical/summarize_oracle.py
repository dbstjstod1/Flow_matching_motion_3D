"""Verify completed fixed-image oracle artifacts and summarize raw recovery errors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import file_sha256, operator_source_hashes
from .oracle_motion import raw_motion_metrics, estimator_source_hashes


def summarize(base: Path, expected_calls: int = 20):
    names = ("oracle_zero_fullres", "oracle_5mm5deg_fullres", "oracle_10mm10deg_fullres")
    records = []
    gt_hashes = set()
    gate_hashes = set()
    for name in names:
        folder = base / name
        report_path = folder / "report.json"
        report = json.loads(report_path.read_text())
        zero = name == names[0]
        calls = 1 if zero else expected_calls
        if (report["status"] != "completed" or report["completed_calls"] != calls
                or report["requested_total_calls"] != calls):
            raise ValueError(f"{name}: expected a completed {calls}-call run")
        identity = report["identity"]
        if identity["operator_source_hashes"] != operator_source_hashes():
            raise ValueError(f"{name}: operator implementation changed")
        if identity["estimator_implementation_hashes"] != estimator_source_hashes():
            raise ValueError(f"{name}: estimator implementation changed")
        if identity["detector_bin"] != 1 or identity["estimator"] != "akima_gd":
            raise ValueError("This summary requires the adopted estimator and full detector")
        if report["image_optimized"] or report["ground_truth_motion_supplied_to_estimator"]:
            raise ValueError("Expected fixed-image motion-only estimation without oracle pose leakage")
        if not report["adapter_validation"]["passed"] or not report["fixed_gt_unchanged"]:
            raise ValueError("The adapter or fixed-image invariant failed")
        if report["fixed_gt_payload_sha256"] != report["fixed_gt_final_payload_sha256"]:
            raise ValueError("The fixed image changed")
        if file_sha256(folder / "fixed_gt_mu.npy") != report["fixed_gt_sha256"]:
            raise ValueError("The saved fixed image changed")
        gt_hashes.add(report["fixed_gt_payload_sha256"])
        gate_hashes.add(identity["source_gate_sha256"])
        if [r["call"] for r in report["trace"]] != list(range(calls + 1)):
            raise ValueError("Missing or duplicated refinement calls")
        if file_sha256(folder / "theta_true_mm_rad.npy") != report["true_motion_protocol"]["theta_sha256"]:
            raise ValueError("The saved ground-truth motion changed")
        true = np.load(folder / "theta_true_mm_rad.npy", allow_pickle=False)
        final = np.load(folder / "theta_final_mm_rad.npy", allow_pickle=False)
        best = np.load(folder / "theta_best_residual_mm_rad.npy", allow_pickle=False)
        final_errors = raw_motion_metrics(final, true)
        best_errors = raw_motion_metrics(best, true)
        final_translation_norm = np.linalg.norm(
            final[:, :3].astype(np.float64) - true[:, :3].astype(np.float64), axis=1)
        for calculated, recorded in ((final_errors, report["trace"][-1]["motion_errors"]),
                                     (best_errors, report["best_motion_errors"])):
            for key in ("per_component_rmse_mm_deg", "translation_vector_rmse_mm",
                        "rotation_geodesic_rmse_deg"):
                np.testing.assert_allclose(calculated[key], recorded[key], rtol=1e-9, atol=1e-12)
        selected = min(report["trace"], key=lambda row: row["full_fit_grid_residual"]["relative_l2"])
        if selected["call"] != report["best_call"]:
            raise ValueError("Best pose was not selected by all-view projection residual")
        if zero and (np.any(true) or np.any(final)):
            raise ValueError("Zero-motion check drifted")
        records.append({"name": name, "case_id": identity["case_id"],
                        "motion_zero": zero, "node_p2p_mm_deg": [0., 0.] if zero else [identity["trans_mm_p2p"], identity["rot_deg_p2p"]],
                        "realized_axis_p2p_mm_deg": report["true_motion_protocol"]["realized_p2p_mm_deg"],
                        "seed": identity["seed"], "calls": calls,
                        "iterations_per_call": identity["iters_per_call"],
                        "total_iterations": calls * identity["iters_per_call"],
                        "initial_raw_errors": report["trace"][0]["motion_errors"],
                        "final_raw_errors": final_errors, "best_residual_raw_errors": best_errors,
                        "final_translation_error_distribution": {
                            "median_mm": float(np.median(final_translation_norm)),
                            "p95_mm": float(np.percentile(final_translation_norm, 95)),
                            "max_mm": float(final_translation_norm.max()),
                            "max_error_view_index": int(final_translation_norm.argmax()),
                            "first_view_mm": float(final_translation_norm[0]),
                            "last_view_mm": float(final_translation_norm[-1])},
                        "best_call": report["best_call"],
                        "full_native_projection_relative_l2": {
                            k: v["relative_l2"] for k, v in report["full_native_panel_validation"].items()},
                        "optimization_and_call_evaluation_seconds": sum(row.get("call_seconds", 0) for row in report["trace"]),
                        "report_path": str(report_path.resolve()), "report_sha256": file_sha256(report_path),
                        "theta_final_sha256": file_sha256(folder / "theta_final_mm_rad.npy"),
                        "theta_true_sha256": file_sha256(folder / "theta_true_mm_rad.npy")})
    if len(gt_hashes) != 1 or len(gate_hashes) != 1:
        raise ValueError("Runs did not use identical fixed anatomy and reconstruction validation")
    gate_path = base / "normal_cuda_fullres_gate" / "gate.json"
    gate = json.loads(gate_path.read_text())
    if gate["status"] != "passed" or file_sha256(gate_path) not in gate_hashes:
        raise ValueError("Expected a shared passed full-resolution gate")
    result = {"schema": "clinical_fm3d.oracle-recovery-summary.v1", "status": "verified_completed",
              "scope": "one fixed clinical normal reconstruction, known synthetic motion, no learned image prior",
              "clinical_motion_accuracy_established": False,
              "same_operator_synthesis_and_fitting": True,
              "raw_metrics_without_gauge_alignment": True,
              "identical_fixed_anatomy_in_all_runs": True,
              "full_acquisition_views": 720, "native_detector_shape_vu": [948, 670],
              "operator_grid": gate["computational_grid"],
              "protocol": {"reference": "scripts/run_proposed_akima.py / scripts/motion_scheme_estimators.py",
                           "estimator": "Akima 30 controls, SGD lr1000, decay0.97 reset each200 iterations, L2,24 sampled views/iteration",
                           "image_network_training": False, "first_view_anchor": False,
                           "adopted_CQ500_outer_call_budget": 50,
                           "current_oracle_outer_call_budget": expected_calls,
                           "note": "The estimator is reused; this fixed-image diagnostic has its own explicit iteration budget."},
              "runs": records}
    target = base / "oracle_recovery_summary.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/clinical_validation/20261019"))
    parser.add_argument("--expected-calls", type=int, default=20)
    args = parser.parse_args()
    print(summarize(args.base, args.expected_calls))


if __name__ == "__main__":
    main()
