"""Read-only audit of the portable clinical package, without original source files.

Recompute both SHA256 values and numeric statistics over every array byte; check
the manifest, CSV, metadata, labels, view correspondence, and matrix rank. Writes
only new JSON/CSV reports. This is a packaging audit, not reconstruction validation
or a clinical reassessment of motion labels.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


KEYS = ("volume", "baseline", "fov_mask", "projections", "geometry", "projection_matrices")


def inspect_array(path, array, expected, chunk_bytes=16 * 1024 * 1024):
    with path.open("rb") as stream:
        header = stream.read(array.offset)
    payload_hash, file_hash = hashlib.sha256(), hashlib.sha256(header)
    flat = array.reshape(-1)
    chunk_elements = max(1, chunk_bytes // array.dtype.itemsize)
    minimum, maximum = float("inf"), float("-inf")
    nonfinite = negative = zeros = mask_invalid = 0
    for offset in range(0, flat.size, chunk_elements):
        chunk = flat[offset:offset + chunk_elements]
        buffer = memoryview(chunk).cast("B")
        payload_hash.update(buffer)
        file_hash.update(buffer)
        nonfinite += int(np.count_nonzero(~np.isfinite(chunk)))
        negative += int(np.count_nonzero(chunk < 0))
        zeros += int(np.count_nonzero(chunk == 0))
        if array.dtype == np.uint8:
            mask_invalid += int(np.count_nonzero(chunk > 1))
        minimum = min(minimum, float(np.min(chunk)))
        maximum = max(maximum, float(np.max(chunk)))
    result = dict(shape=list(array.shape), dtype=array.dtype.str,
                  payload_bytes=array.nbytes, payload_sha256=payload_hash.hexdigest(),
                  npy_sha256=file_hash.hexdigest(), minimum=minimum, maximum=maximum,
                  nonfinite_count=nonfinite, negative_count=negative, zero_count=zeros)
    checks = {
        "payload_sha256": result["payload_sha256"] == expected["payload_sha256"],
        "npy_sha256": result["npy_sha256"] == expected["npy_sha256"],
        "shape": result["shape"] == expected["shape"],
        "dtype": result["dtype"] == expected["dtype"],
        "payload_bytes": result["payload_bytes"] == expected["payload_bytes"],
        "finite": nonfinite == 0 and expected["finite"] is True,
        "minimum": minimum == expected["minimum"],
        "maximum": maximum == expected["maximum"],
    }
    if array.dtype == np.uint8:
        result["nonbinary_count"] = mask_invalid
        checks["binary_mask"] = mask_invalid == 0
    result["checks"] = checks
    result["all_passed"] = all(checks.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parents[1] / "data/motion3d_dataset")
    parser.add_argument("--output", type=Path, required=True,
                        help="New JSON report path; a case summary CSV is written alongside")
    args = parser.parse_args()
    package = args.package.resolve()
    root = package / "data"
    output = args.output.resolve()
    if output.suffix.lower() != ".json":
        parser.error("--output must have a .json extension")
    csv_output = output.with_suffix(".csv")
    if output.exists() or csv_output.exists():
        parser.error("Choose new report paths; existing reports are never overwritten")
    if root in output.parents or root in csv_output.parents:
        parser.error("Report paths must be outside the packaged data directory")
    spec = importlib.util.spec_from_file_location("clinical_dataset_audit_loader", package / "dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.MotionDataset(root, cohort=None, include_projections=True)
    descriptor = json.loads((root / "dataset.json").read_text(encoding="utf-8-sig"))
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    csv_by_id = {row["case_id"]: row for row in csv_rows}
    manifest_hash = hashlib.sha256((root / "manifest.jsonl").read_bytes()).hexdigest()
    global_checks = {
        "manifest_sha256": manifest_hash == descriptor["manifest_sha256"],
        "case_count": len(dataset) == descriptor["case_count"],
        "csv_unique_case_ids": len(csv_rows) == len(csv_by_id),
        "csv_case_ids": set(csv_by_id) == set(dataset.case_ids),
        "case_directories": {p.name for p in (root / "cases").iterdir() if p.is_dir()} == set(dataset.case_ids),
    }
    started = time.monotonic()
    report = {"audit_time": datetime.now(timezone(timedelta(hours=9))).isoformat(),
              "scope": "Full current NPY payloads and file hashes versus packaged metadata; no original raw files or reconstruction execution",
              "checks": global_checks, "cases": []}
    summaries = []
    counts = defaultdict(Counter)
    for number, row in enumerate(dataset.records, 1):
        sample = dataset[row["case_id"]]
        try:
            meta = sample["metadata"]
            csv_row = csv_by_id[row["case_id"]]
            checks = {
                "manifest_metadata": all(meta[key] == value for key, value in row.items()),
                "csv_labels_and_paths": all(csv_row[key] == str(row[key]) for key in
                                            ("case_id", "label", "motion_class", "cohort", "teeth_in_crop", "split"))
                    and csv_row["patient_group_id"] == (row["patient_group_id"] or "")
                    and all(csv_row[key] == value for key, value in row["paths"].items()),
                "csv_shape_spacing": [int(csv_row[f"shape_{a}"]) for a in "zyx"] == row["shape_zyx"]
                    and [float(csv_row[f"spacing_{a}_mm"]) for a in "xyz"] == row["spacing_xyz_mm"],
            }
            arrays = {key: inspect_array(root / row["paths"][key], sample[key], meta["arrays"][key])
                      for key in KEYS}
            views = sample["projections"].shape[0]
            checks["view_counts"] = views == sample["geometry"].shape[0] == sample["projection_matrices"].shape[0]
            checks["view_indices"] = np.array_equal(sample["geometry"][:, 6], np.arange(views, dtype=np.float32))
            matrix = np.asarray(sample["projection_matrices"], dtype=np.float64)
            rank = np.linalg.matrix_rank(matrix)
            left_rank = np.linalg.matrix_rank(matrix[:, :, :3])
            checks["projection_matrix_full_rank"] = bool(np.all(rank == 3))
            checks["finite_sources"] = bool(np.all(left_rank == 3))
            sources = -np.linalg.solve(matrix[:, :, :3], matrix[:, :, 3:4])[..., 0]
            source_error = np.linalg.norm(sources - sample["geometry"][:, :3], axis=1)
            checks["source_geometry_agreement_below_0_1mm"] = bool(np.max(source_error) < 0.1)
            outside_nonzero = {key: 0 for key in ("volume", "baseline")}
            for z in range(sample["fov_mask"].shape[0]):
                outside = sample["fov_mask"][z] == 0
                for key in outside_nonzero:
                    outside_nonzero[key] += int(np.count_nonzero(sample[key][z][outside]))
            checks["zero_outside_fov"] = not any(outside_nonzero.values())
            # Exact byte hashes expose repeated frames without treating them as corrupt.
            view_hashes, zero_views, constant_views = [], [], []
            projections = sample["projections"]
            for i in range(views):
                frame = projections[i]
                view_hashes.append(hashlib.sha256(memoryview(frame).cast("B")).hexdigest())
                if not np.any(frame):
                    zero_views.append(i)
                if np.min(frame) == np.max(frame):
                    constant_views.append(i)
            checks["no_zero_or_constant_views"] = not zero_views and not constant_views
            case = {"case_id": row["case_id"], "cohort": row["cohort"], "label": row["label"],
                    "checks": checks, "arrays": arrays,
                    "source_geometry_error_mm_max": float(np.max(source_error)),
                    "outside_fov_nonzero_counts": outside_nonzero,
                    "duplicate_projection_view_count": views - len(set(view_hashes)),
                    "zero_projection_views": zero_views, "constant_projection_views": constant_views,
                    "baseline_equals_volume": arrays["volume"]["payload_sha256"] == arrays["baseline"]["payload_sha256"],
                    "all_passed": all(checks.values()) and all(info["all_passed"] for info in arrays.values())}
            report["cases"].append(case)
            counts[row["cohort"]][row["motion_class"]] += 1
            geometry = meta["projection_geometry"]
            summaries.append({"case_id": row["case_id"], "cohort": row["cohort"],
                              "label": row["label"], "motion_class": row["motion_class"],
                              "normal_label_is_provisional": meta["normal_label_is_provisional"],
                              "views": views, "detector_v": projections.shape[1], "detector_u": projections.shape[2],
                              "scan_angle_degrees": geometry["scan_angle_degrees"],
                              "spacing_x_mm": row["spacing_xyz_mm"][0],
                              "spacing_y_mm": row["spacing_xyz_mm"][1],
                              "spacing_z_mm": row["spacing_xyz_mm"][2],
                              "projection_min": arrays["projections"]["minimum"],
                              "projection_max": arrays["projections"]["maximum"],
                              "projection_negative_count": arrays["projections"]["negative_count"],
                              "source_geometry_error_mm_max": case["source_geometry_error_mm_max"],
                              "baseline_equals_volume": case["baseline_equals_volume"],
                              "all_passed": case["all_passed"]})
            print(f"[{number}/{len(dataset)}] {row['case_id']} pass={case['all_passed']} elapsed={time.monotonic()-started:.1f}s", flush=True)
        finally:
            for value in sample.values():
                if isinstance(value, np.memmap):
                    value._mmap.close()
    report["counts_by_cohort"] = {key: dict(value) for key, value in counts.items()}
    global_checks["descriptor_counts"] = report["counts_by_cohort"] == descriptor["counts_by_cohort"]
    report["all_passed"] = all(global_checks.values()) and all(case["all_passed"] for case in report["cases"])
    report["total_arrays"] = sum(len(case["arrays"]) for case in report["cases"])
    report["total_payload_bytes"] = sum(info["payload_bytes"] for case in report["cases"] for info in case["arrays"].values())
    report["elapsed_seconds"] = time.monotonic() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with csv_output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps({key: report[key] for key in ("all_passed", "total_arrays", "total_payload_bytes", "elapsed_seconds")}))
    print(output)
    raise SystemExit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
