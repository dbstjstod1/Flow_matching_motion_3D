"""Generate a case-bound convention from the delivered, exact native engine.

This supports the delivered bright4tft, preprocessed BIN2, nonstitched path with
zero Gantry stitch columns. It establishes the scanner coordinate convention;
it does not grant clinical reconstruction, training, or inference readiness.
"""
from __future__ import annotations

import argparse
import configparser
import hashlib
import json
from pathlib import Path

import numpy as np

from clinical.data import DEFAULT_PACKAGE, file_sha256, read_json, write_json_new
from clinical.geometry import (SOURCE_EVIDENCE_SHA256, build_geometry_adapter,
                                source_native_detector_transform)

CONVENTION_ID = "dentium_mar512bin2_bright4tft_zero_stitch.v1"


def _payload_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def _metadata_hash(metadata):
    # Runtime replaces the crop with a full-support grid, so bind invariant native
    # geometry fields instead of the mutable computational crop/shape fields.
    value = {key: metadata[key] for key in (
        "case_id", "projection_geometry", "projection_binning",
        "geometry_reference_volume_shape_zyx", "spacing_xyz_mm",
        "projection_shape_view_v_u", "native_parameters")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _read_config(paths, metadata, native_geometry):
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(paths["Parameter.ini"], encoding="utf-8-sig")
    parameters = parser["Reconstruction Parameters"]
    fixed = {"Stitching": 0, "Gantry_interpolationStitch": 0, "Rotation Dir": -1,
             "ureverse": -1, "vreverse": -1, "binning": 0, "projection_bin2": 1}
    for key, expected in fixed.items():
        value = parameters.get(key, "0" if key == "Gantry_interpolationStitch" else None)
        if value is None or float(value) != expected:
            raise ValueError(f"Source-backed convention requires {key}={expected}")
    geo = metadata["projection_geometry"]
    # These parameters determine source filtering and absolute attenuation scale.
    # Bind them to the delivered INI, not only a caller-edited metadata record.
    filter_keys = ("CUTOFF_V", "SMOOTH_V", "proj_extrapolation",
                   "proj_extrapolation_ulen", "proj_extrapolation_method",
                   "proj_extrapolation_val")
    for key in filter_keys:
        if not np.isclose(float(parameters[key]), float(metadata["native_parameters"][key]),
                          rtol=1e-7, atol=1e-8):
            raise ValueError(f"Delivered native filter parameter {key} disagrees with metadata")
    for key, expected in zip(("SOD", "SDD"), geo["sod_sdd_mm"]):
        if not np.isclose(float(parameters[key]), expected, rtol=1e-7, atol=1e-6):
            raise ValueError(f"Delivered source distance {key} disagrees with metadata")
    for key, expected in (("dynamic_calibration", geo["dynamic_calibration"]),
                          ("Scan Angle", geo["scan_angle_degrees"]),
                          ("Number of view", metadata["projection_shape_view_v_u"][0]),
                          ("X_flip", geo["volume_flip_xyz"][0]),
                          ("Y_flip", geo["volume_flip_xyz"][1]),
                          ("Z_flip", geo["volume_flip_xyz"][2])):
        if not np.isclose(float(parameters[key]), float(expected), rtol=0, atol=1e-6):
            raise ValueError(f"Delivered config {key} disagrees with clinical metadata")
    angle = float(parameters["Start Angle Bot"]) % 360
    if not np.isclose(angle, float(geo["start_angle_degrees"]) % 360, atol=5e-5, rtol=0):
        raise ValueError("Delivered start angle disagrees with clinical metadata")
    if geo["volume_xy_transpose"] is not True:
        raise ValueError("Delivered bright4tft output must apply its saved XY transpose")
    if any(geo[key] != -1 for key in ("rotation_dir", "ureverse", "vreverse")):
        raise ValueError("Only the source's (-1,-1,-1) preprocessed view/axis path is supported")
    for axis, key in enumerate(("detu", "detv")):
        if not np.isclose(2 * float(parameters[key]), geo["detector_pixel_uv_mm"][axis],
                          rtol=1e-6, atol=1e-8):
            raise ValueError("Delivered detector pitch and packaged BIN2 pitch disagree")
    for axis, key in enumerate(("nBins", "nZZ")):
        if float(parameters[key]) / 2 != metadata["projection_binning"]["detector_extent_after_uv"][axis]:
            raise ValueError("Delivered detector extent and packaged BIN2 extent disagree")
    # Reproduce AVG_find's sequential float32 accumulation before C++ round(),
    # including the separate odd-width weighting-shift correction after BIN2.
    before_uv = np.asarray(native_geometry[:, 3:5], dtype=np.float32) * np.float32(2)
    if int(geo["dynamic_calibration"]) == 1:
        shift_statistic = before_uv.max(axis=0)
    else:
        accumulator = np.zeros(2, dtype=np.float32)
        for row in before_uv:
            accumulator += row
        shift_statistic = accumulator / np.float32(len(before_uv))
    before_shift = np.copysign(np.floor(np.abs(shift_statistic).astype(float) + .5), shift_statistic)
    binning = metadata["projection_binning"]
    old_shape_uv = np.asarray(binning["before_shape_view_v_u"])[[2, 1]]
    after_shift = before_shift / 2 - (old_shape_uv % 2) / 4
    before_center = old_shape_uv / 2 - before_shift
    for key, expected in (("array_shift_before_uv_pixels", before_shift),
                          ("array_shift_after_uv_pixels", after_shift),
                          ("array_center_before_uv_pixels", before_center),
                          ("array_center_after_uv_pixels", before_center / 2)):
        if not np.allclose(binning[key], expected, rtol=0, atol=1e-6):
            raise ValueError(f"Packaged {key} disagrees with source-derived geometry shifts")
    case = read_json(paths["case.json"])
    if (case["case_id"] != metadata["case_id"]
            or case["projection_shape_view_v_u"] != metadata["projection_shape_view_v_u"]
            or case["shape_zyx"] != metadata["geometry_reference_volume_shape_zyx"]):
        raise ValueError("Delivered case identity, projection grid, or native shape disagrees")
    gantry = np.loadtxt(paths["Gantry.dat"], dtype=np.float64)
    if gantry.ndim != 2 or gantry.shape[1] != 33 or not np.isfinite(gantry).all():
        raise ValueError("Expected finite 33-column bright4tft Gantry calibration")
    if np.any(gantry[:, 31:33] != 0):
        raise ValueError("Nonzero Gantry stitch columns require explicit interpolation support")
    return {"gantry_rows": int(len(gantry)), "gantry_stitch_columns_exactly_zero": True,
            "dynamic_calibration": int(geo["dynamic_calibration"]),
            "native_filter_parameters_checked": list(filter_keys),
            "source_distances_and_array_weight_centers_checked": True,
            "saved_axis_order": "flips_then_xy_transpose", "rotation_sign": 1}


def verify_case_binding(evidence, metadata, native_pmat, native_geometry,
                         detector_transform, rotation_sign, pixel_center_offset):
    """Recheck a generated convention against the current case, config, and formula."""
    if evidence.get("source_convention_id") != CONVENTION_ID:
        raise ValueError("Unsupported source convention identifier")
    binding = evidence["case_binding"]
    if binding["case_id"] != metadata["case_id"] or binding["geometry_metadata_sha256"] != _metadata_hash(metadata):
        raise ValueError("Source convention is bound to different case geometry metadata")
    if (binding["native_pmat_payload_sha256"] != _payload_hash(native_pmat)
            or binding["native_geometry_payload_sha256"] != _payload_hash(native_geometry)):
        raise ValueError("Source convention is bound to different native P/geometry arrays")
    for name, path in binding["config_paths"].items():
        if file_sha256(path) != binding["config_sha256"][name]:
            raise ValueError(f"Delivered case config changed since convention generation: {name}")
    _read_config(binding["config_paths"], metadata, native_geometry)
    expected = source_native_detector_transform(metadata, native_geometry,
                                                stitch_uv=np.zeros((len(native_geometry), 2)))
    if (np.asarray(detector_transform).shape != expected.shape
            or not np.array_equal(np.asarray(detector_transform), expected)):
        raise ValueError("Detector transform differs from the exact source-derived sampler")
    if rotation_sign != 1 or pixel_center_offset != -.5:
        raise ValueError("Exact source uses +Start_LAM rotation and -.5 detector center offset")


def generate_convention(engine_directory, metadata, native_pmat, native_geometry):
    engine = Path(engine_directory).expanduser().resolve()
    manifest = read_json(engine / "MANIFEST.json")
    manifest_hashes = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    source_paths = {name: str(engine / "source" / name) for name in SOURCE_EVIDENCE_SHA256}
    for name, expected in SOURCE_EVIDENCE_SHA256.items():
        if file_sha256(source_paths[name]) != expected or manifest_hashes["source/" + name] != expected:
            raise ValueError(f"Delivered source bytes do not match reviewed archive: {name}")
    cid = metadata["case_id"]
    config_paths = {name: str(engine / "configs" / cid / name)
                    for name in ("Parameter.ini", "Gantry.dat", "case.json")}
    config_hashes = {name: file_sha256(path) for name, path in config_paths.items()}
    for name, actual_hash in config_hashes.items():
        if manifest_hashes[f"configs/{cid}/{name}"] != actual_hash:
            raise ValueError(f"Delivered case config checksum mismatch: {name}")
    contract = _read_config(config_paths, metadata, native_geometry)
    transform = source_native_detector_transform(metadata, native_geometry,
                                                 stitch_uv=np.zeros((len(native_geometry), 2)))
    resolved = {"detector_transform": transform.tolist(), "rotation_sign": 1,
                "pixel_center_offset": -.5, "detector_coordinate_kind": "zero_based_pixel_centers",
                "native_axis_order": ["x", "z", "y"],
                "saved_orientation_order": ["flips", "xy_transpose"]}
    evidence = {
        "source_convention_id": CONVENTION_ID, "source_paths": source_paths,
        "resolved_conventions": resolved,
        "source_review": {
            "detector_sampler": {"file": "cuFDK.cu", "start_line": 2603, "end_line": 2763},
            "saved_orientation": {"file": "FDK_Reconstruction.cpp", "start_line": 780, "end_line": 812},
            "start_angle_rotation": {"file": "FDK_Reconstruction.cpp", "start_line": 4732, "end_line": 4773},
            "binning_sampling": {"file": "motion_bin2.cpp.inc", "start_line": 52, "end_line": 78},
            "saved_transpose_kernel": {"file": "cuFDK.cu", "start_line": 4186, "end_line": 4201},
        },
        "case_binding": {"case_id": cid, "geometry_metadata_sha256": _metadata_hash(metadata),
                         "native_pmat_payload_sha256": _payload_hash(native_pmat),
                         "native_geometry_payload_sha256": _payload_hash(native_geometry),
                         "config_paths": config_paths, "config_sha256": config_hashes},
        "case_contract": contract,
        "derivation": {
            "detector_u_zero_based": "(P0.X/P2.X)/du + stitch_u + dynamic_u - (extent_u-roi_x-roi_width) - 0.5",
            "detector_v_zero_based": "(P1.X/P2.X)/dv - stitch_v + dynamic_v - (extent_v-roi_y-roi_height) - 0.5",
            "dynamic_uv": "geometry_uv - max(geometry_uv) - (max(geometry_uv)-min(geometry_uv)); zero when static",
            "saved_index_to_native": "undo crop, XY transpose and xyz flips; apply original voxel centers, +Start_LAM; native=(x,z,y)",
            "binning": "Already-applied pitch*2 and float ROI/2; no further detector binning or shift correction",
            "reference": "Backprojection convention; native MAR forward projector is not adopted as the new operator",
        },
    }
    convention = {"schema": "clinical_fm3d.source-convention.v1", "case_id": cid,
                  "detector_transform": transform.tolist(), "rotation_sign": 1,
                  "pixel_center_offset": -.5, "evidence": evidence}
    # Exercise the production verification route before emitting a usable file.
    adapter = build_geometry_adapter(metadata, native_pmat, native_geometry,
                                     detector_transform=transform, rotation_sign=1,
                                     pixel_center_offset=-.5, evidence=evidence)
    if not adapter.verified:
        raise RuntimeError("Generated source convention did not verify")
    return convention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, help="Extracted reconstruction engine delivery directory")
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--case", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    package = Path(args.package).expanduser().resolve()
    case_dir = package / "data" / "cases" / args.case
    metadata = read_json(case_dir / "metadata.json")
    pmat = np.load(case_dir / "projection_matrices.npy", allow_pickle=False)
    geometry = np.load(case_dir / "geometry.npy", allow_pickle=False)
    result = generate_convention(args.engine, metadata, pmat, geometry)
    write_json_new(args.out, result)
    print(f"Source convention verified for {args.case}; numerical clinical gate still required: {args.out}")


if __name__ == "__main__":
    main()
