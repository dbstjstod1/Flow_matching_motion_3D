"""Explicit native clinical geometry conversions, independent of ``fm3d``.

The saved-volume affine composes the exported metadata. Source-backed conventions
are generated from the archived engine by :mod:`clinical.source_convention`.
An explicitly unverified metadata-only candidate remains available for diagnosis.
Numerical self-consistency alone never establishes a detector pixel origin or
orientation. Independent reconstruction validation remains a separate gate even
when the exact source and its case-specific convention have been verified.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np


SOURCE_EVIDENCE_SHA256 = {
    "FDK_Reconstruction.cpp": "7ca3ecb18b254404d08e3cf24d8cae4e0decc002606aaf39122455e8c3240f83",
    "cuFDK.cu": "e01cab8ec411264d57392cd64273c5cbc8494f16d40b359a902f7102f8d5aa1d",
    "motion_bin2.cpp.inc": "40118eaacfe87fb7bc95823dcaa8256beb609dbdc19224517f21ce18665e6d7b",
    "motion_bin2_sampling.h": "1e73b5c8ebdfbdef2762dbeaa14874dc62fa86cadc8328c62d0e57910140dfbe",
}


class ConventionNotVerified(ValueError):
    """The available evidence does not establish a clinical sampler convention."""


def _vector(value: Any, size: int, name: str, positive: bool = False) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite values")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must contain positive values")
    return array


def _layout(metadata: Mapping[str, Any]):
    geo = metadata["projection_geometry"]
    shape = _vector(metadata["shape_zyx"], 3, "shape_zyx", True)[::-1]
    full_shape = _vector(metadata["geometry_reference_volume_shape_zyx"], 3,
                         "geometry_reference_volume_shape_zyx", True)[::-1]
    if np.any(shape != np.floor(shape)) or np.any(full_shape != np.floor(full_shape)):
        raise ValueError("Volume shapes must be integer valued")
    crop = metadata["crop"]
    start = float(crop["source_saved_z_start"])
    stop = float(crop["source_saved_z_stop_exclusive"])
    if start != int(start) or stop != int(stop) or start < 0 or stop > full_shape[2]:
        raise ValueError("Saved crop is outside the full reconstruction")
    if stop - start != shape[2] or not np.array_equal(shape[:2], full_shape[:2]):
        raise ValueError("Expected a saved z crop with unchanged x/y dimensions")
    crop_source = crop.get("source_shape_zyx")
    if crop_source is not None and not np.array_equal(crop_source, full_shape[::-1]):
        raise ValueError("Crop source and geometry reference shapes disagree")
    spacing = _vector(metadata["spacing_xyz_mm"], 3, "spacing_xyz_mm", True)
    pre_spacing = _vector(geo["voxel_spacing_xyz_mm_preorientation"], 3,
                          "voxel_spacing_xyz_mm_preorientation", True)
    transpose = geo["volume_xy_transpose"]
    if not isinstance(transpose, (bool, np.bool_)):
        raise ValueError("volume_xy_transpose must be a boolean")
    expected_spacing = pre_spacing[[1, 0, 2]] if transpose else pre_spacing
    if not np.allclose(spacing, expected_spacing, rtol=2e-6, atol=1e-8):
        raise ValueError("Saved spacing is inconsistent with orientation metadata")
    flips = _vector(geo["volume_flip_xyz"], 3, "volume_flip_xyz")
    if not np.isin(flips, [0, 1]).all():
        raise ValueError("volume_flip_xyz must contain zero/one flags")
    return geo, shape, full_shape, spacing, pre_spacing, transpose, flips, start


def saved_index_xyz_to_native(metadata: Mapping[str, Any], rotation_sign: int = 1) -> np.ndarray:
    """Map *cropped saved* voxel indices ``[ix,iy,iz,1]`` to native ``[X,Y,Z,1]``.

    Compose crop placement, undo saved XY transpose, undo configured xyz flips,
    original voxel-center coordinates, Start_LAM rotation, then native (x,z,y).
    ``rotation_sign`` remains explicit for exploratory comparisons; the verified
    engine implementation uses +1, the counterclockwise column-vector rotation.
    This is an engine coordinate transform, not a patient LPS/RAS transform.
    """
    if rotation_sign not in (-1, 1):
        raise ValueError("rotation_sign must be -1 or +1")
    geo, _, full_shape, _, pre_spacing, transpose, flips, start = _layout(metadata)
    crop_to_full = np.eye(4)
    crop_to_full[2, 3] = start
    undo_transpose = np.eye(4)
    pre_shape = full_shape.copy()
    if transpose:
        undo_transpose[[0, 1]] = undo_transpose[[1, 0]]
        pre_shape = pre_shape[[1, 0, 2]]
    undo_flips = np.eye(4)
    for axis in range(3):
        if flips[axis]:
            undo_flips[axis, axis] = -1
            undo_flips[axis, 3] = pre_shape[axis] - 1
    voxel_centers = np.eye(4)
    voxel_centers[:3, :3] = np.diag(pre_spacing)
    center = _vector(geo["volume_center_xyz_mm_before_start_angle_rotation"], 3,
                     "volume_center_xyz_mm_before_start_angle_rotation")
    voxel_centers[:3, 3] = (0.5 - pre_shape / 2) * pre_spacing + center
    angle = float(geo["start_angle_degrees"])
    if not np.isfinite(angle):
        raise ValueError("start_angle_degrees must be finite")
    radians = np.deg2rad(rotation_sign * angle)
    c, s = np.cos(radians), np.sin(radians)
    rotate = np.eye(4)
    rotate[:2, :2] = [[c, -s], [s, c]]
    native_axis_order = np.eye(4)[[0, 2, 1, 3]]
    return native_axis_order @ rotate @ voxel_centers @ undo_flips @ undo_transpose @ crop_to_full


def saved_mm_xyz_to_native(metadata: Mapping[str, Any], rotation_sign: int = 1) -> np.ndarray:
    """Map centered saved xyz millimeters to native coordinates, preserving crop offset.

    A resampled operator grid may use this transform as long as its voxel-center
    grid preserves the original saved field of view (shape times spacing).
    """
    _, shape, _, spacing, *_ = _layout(metadata)
    mm_to_index = np.eye(4)
    mm_to_index[:3, :3] = np.diag(1 / spacing)
    mm_to_index[:3, 3] = (shape - 1) / 2
    return saved_index_xyz_to_native(metadata, rotation_sign) @ mm_to_index


def exploratory_native_detector_transform(metadata: Mapping[str, Any],
                                           pixel_center_offset: float = 0.0) -> np.ndarray:
    """Candidate native homogeneous detector mm -> saved zero-based pixel map.

    This is inferred from the documented ROI, pitch, and exported per-view U/V
    reference identity.  It is not source-verified texture sampling.  In
    particular the remaining half-pixel and reversal conventions are unknown.
    Already-applied BIN2 pitch and ROI are used without another binning operation.
    """
    geo = metadata["projection_geometry"]
    pitch = _vector(geo["detector_pixel_uv_mm"], 2, "detector_pixel_uv_mm", True)
    extent = _vector(metadata["projection_binning"]["detector_extent_after_uv"],
                     2, "detector_extent_after_uv", True)
    roi = _vector(geo["binned_geometry_roi_xywh"], 4, "binned_geometry_roi_xywh")
    if np.any(roi[2:] <= 0):
        raise ValueError("Binned geometry ROI must have positive dimensions")
    shape = _vector(metadata["projection_shape_view_v_u"], 3,
                     "projection_shape_view_v_u", True)
    offset = float(pixel_center_offset)
    if not np.isfinite(offset):
        raise ValueError("pixel_center_offset must be finite")
    transform = np.eye(3)
    transform[0, 0], transform[1, 1] = 1 / pitch
    transform[:2, 2] = shape[[2, 1]] / 2 - extent + roi[:2] + roi[2:] / 2 + offset
    return transform


def source_native_detector_transform(metadata: Mapping[str, Any], native_geometry: np.ndarray,
                                      *, stitch_uv: np.ndarray) -> np.ndarray:
    """Exact bright4tft BIN2 native BP detector mm -> zero-based pixel map.

    cuFDK.cu 2643-2655/2719-2731/3055-3092: ``Gind=U/du+stitchU-Lu`` and
    ``Zind=V/dv-stitchV-Lv``, followed by interpolation at ``Gind-.5,Zind-.5``.
    Dynamic paths add ``current-max-(max-min)`` independently on each axis.
    Short-scan extension pads are excluded because exported measurements precede
    extrapolation. This function defines geometry, not short-scan FDK support.

    ``stitch_uv`` is required: absence of exported stitch arrays cannot silently
    imply zero. The source convention generator checks the supplied Gantry file
    has exactly zero stitch columns before constructing zeros for these cases.
    """
    geo = metadata["projection_geometry"]
    g = np.asarray(native_geometry, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != 7 or len(g) == 0 or not np.isfinite(g).all():
        raise ValueError("native_geometry must be finite [view,7]")
    stitch = np.asarray(stitch_uv, dtype=np.float64)
    if stitch.shape != (len(g), 2) or not np.isfinite(stitch).all():
        raise ValueError("stitch_uv must contain verified finite [view,2] binned offsets")
    pitch = _vector(geo["detector_pixel_uv_mm"], 2, "detector_pixel_uv_mm", True)
    extent = _vector(metadata["projection_binning"]["detector_extent_after_uv"],
                     2, "detector_extent_after_uv", True)
    roi = _vector(geo["binned_geometry_roi_xywh"], 4, "binned_geometry_roi_xywh")
    dynamic = geo["dynamic_calibration"]
    if dynamic not in (0, 1):
        raise ValueError("Only static/dynamic bright4tft calibration flags 0/1 are supported")
    transform = np.broadcast_to(np.eye(3), (len(g), 3, 3)).copy()
    transform[:, 0, 0], transform[:, 1, 1] = 1 / pitch
    transform[:, :2, 2] = roi[:2] + roi[2:] - extent - .5
    transform[:, :2, 2] += stitch * [1, -1]
    if dynamic:
        shifts = g[:, 3:5]
        maximum = shifts.max(axis=0)
        transform[:, :2, 2] += shifts - maximum - (maximum - shifts.min(axis=0))
    if np.all(transform == transform[0]):
        return transform[0].copy()
    return transform


def native_reference_consistency(metadata: Mapping[str, Any], native_pmat: np.ndarray,
                                 native_geometry: np.ndarray) -> dict:
    """Audit the independent P/geometry/ROI reference identity, without certifying it.

    Estimate Xref from ``P_row3 @ [Xref,1] = geometry.W``.  For the packaged data,
    U/V then match ``extent - ROI_center - P(Xref)_uv / effective_pitch``.
    W is used only as a homogeneous reference scale, never as a physical SDD.
    """
    p = np.asarray(native_pmat, dtype=np.float64)
    g = np.asarray(native_geometry, dtype=np.float64)
    geo = metadata["projection_geometry"]
    roi = np.asarray(geo["binned_geometry_roi_xywh"], dtype=np.float64)
    extent = np.asarray(metadata["projection_binning"]["detector_extent_after_uv"], dtype=np.float64)
    pitch = np.asarray(geo["detector_pixel_uv_mm"], dtype=np.float64)
    ref, _, rank, _ = np.linalg.lstsq(p[:, 2, :3], g[:, 5] - p[:, 2, 3], rcond=None)
    h = np.einsum("vij,j->vi", p, np.r_[ref, 1])
    if np.any(np.abs(h[:, 2]) < 1e-10):
        raise ValueError("Homogeneous reference lies on a camera plane")
    uv = h[:, :2] / h[:, 2, None]
    expected_shift = extent - roi[:2] - roi[2:] / 2 - uv / pitch
    return {
        "reference_native_xyz_mm": ref.tolist(),
        "reference_fit_rank": int(rank),
        "reference_scale_residual_max": float(np.max(np.abs(h[:, 2] - g[:, 5]))),
        "processed_shift_residual_max_pixels": np.max(np.abs(expected_shift - g[:, 3:5]), axis=0).tolist(),
        "does_not_verify": ["absolute_detector_pixel_center", "detector_axis_reversal",
                            "Start_LAM_rotation_sign", "clinical_reconstruction_parity"],
    }


def _verify_source_evidence(evidence: Mapping[str, Any], transform: np.ndarray,
                            rotation_sign: int, pixel_center_offset: float,
                            supplied_transform: bool, metadata: Mapping[str, Any],
                            native_pmat: np.ndarray, native_geometry: np.ndarray) -> dict:
    """Validate a source review's provenance, not its reconstruction accuracy.

    A source review is explicit developer/user input, not a bare approval flag.
    File hashes bind it to the archived implementation.  The final clinical
    reconstruction gate must still independently confirm the resolved mapping.
    """
    paths = evidence.get("source_paths")
    if paths is None:
        return {"verified": False, "reason": "exact_native_sources_not_provided"}
    if not supplied_transform:
        raise ValueError("A source-backed convention needs an explicit detector_transform")
    if not isinstance(paths, Mapping):
        raise ValueError("source_paths must map exact archived basenames to local paths")
    line_counts = {}
    checked = {}
    for name, expected_hash in SOURCE_EVIDENCE_SHA256.items():
        if name not in paths:
            raise ValueError(f"Source review requires {name}")
        path = Path(paths[name]).expanduser()
        payload = path.read_bytes()
        actual_hash = hashlib.sha256(payload).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"Source review hash mismatch for {name}")
        checked[name] = actual_hash
        line_counts[name] = len(payload.splitlines())
    resolved = evidence.get("resolved_conventions", {})
    if resolved.get("rotation_sign") != rotation_sign:
        raise ValueError("Resolved rotation sign does not match the requested transform")
    if resolved.get("pixel_center_offset") != pixel_center_offset:
        raise ValueError("Resolved pixel-center offset does not match the requested transform")
    declared_transform = np.asarray(resolved.get("detector_transform"), dtype=np.float64)
    if declared_transform.shape != transform.shape or not np.array_equal(declared_transform, transform):
        raise ValueError("Resolved detector transform must exactly match detector_transform")
    if resolved.get("detector_coordinate_kind") != "zero_based_pixel_centers":
        raise ValueError("Resolved detector coordinates must explicitly be zero_based_pixel_centers")
    if resolved.get("native_axis_order") != ["x", "z", "y"]:
        raise ValueError("Resolved native axes must match the implemented x,z,y mapping")
    if resolved.get("saved_orientation_order") != ["flips", "xy_transpose"]:
        raise ValueError("Resolved saved orientation must match flips then XY transpose")
    review = evidence.get("source_review", {})
    for subject in ("detector_sampler", "saved_orientation", "start_angle_rotation"):
        entry = review.get(subject, {})
        name = entry.get("file")
        first, last = entry.get("start_line"), entry.get("end_line")
        if (name not in checked or not isinstance(first, int) or not isinstance(last, int)
                or first < 1 or last < first or last > line_counts[name]):
            raise ValueError(f"Source review needs a valid source line span for {subject}")
    if evidence.get("source_convention_id"):
        from clinical.source_convention import verify_case_binding
        verify_case_binding(evidence, metadata, native_pmat, native_geometry, transform,
                            rotation_sign, pixel_center_offset)
    return {"verified": True, "source_sha256": checked, "source_review": dict(review),
            "scope": "exact_source_provenance_and_explicit_conventions; numerical_clinical_gate_still_required"}


@dataclass(frozen=True)
class GeometryAdapter:
    pixel_pmat: np.ndarray
    saved_index_xyz_to_native: np.ndarray
    saved_mm_xyz_to_native: np.ndarray
    detector_transform: np.ndarray
    shape_zyx: tuple
    spacing_xyz_mm: tuple
    verified: bool
    evidence: dict

    def require_verified(self) -> None:
        if not self.verified:
            raise ConventionNotVerified(
                "Clinical detector sampling remains unverified. Exact archived engine "
                "sampler/orientation source and independent reconstruction validation "
                "are required before using measured projections for training or inference.")


def build_geometry_adapter(metadata: Mapping[str, Any], native_pmat: np.ndarray,
                           native_geometry: np.ndarray,
                           detector_transform: Optional[np.ndarray] = None,
                           rotation_sign: int = 1,
                           evidence: Optional[Mapping[str, Any]] = None,
                           allow_unverified: bool = False,
                           pixel_center_offset: float = 0.0) -> GeometryAdapter:
    """Compose native calibrated P with explicit volume and detector conventions.

    ``allow_unverified=True`` enables exploratory reconstruction only. A verified
    source review must provide ``source_paths`` matching all archived SHA256s,
    explicit ``resolved_conventions`` matching this transform, and line spans in
    ``source_review``. A caller's ``verified`` boolean has no effect. This certifies
    provenance and source-based convention review; the caller must additionally
    enforce independent reconstruction and operator gradient validation.
    """
    p = np.asarray(native_pmat, dtype=np.float64)
    g = np.asarray(native_geometry, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (3, 4) or len(p) == 0:
        raise ValueError("native_pmat must have nonempty shape [view,3,4]")
    if g.shape != (len(p), 7):
        raise ValueError("native_geometry must have shape [view,7] matching P")
    if not np.isfinite(p).all() or not np.isfinite(g).all():
        raise ValueError("Native geometry contains nonfinite values")
    if np.any(np.linalg.matrix_rank(p[:, :, :3]) < 3):
        raise ValueError("Native camera matrices must have nonsingular 3x3 parts")
    sources = np.linalg.solve(p[:, :, :3], -p[:, :, 3, None])[..., 0]
    source_error = float(np.max(np.linalg.norm(sources - g[:, :3], axis=1)))
    if source_error > 0.001:
        raise ValueError(f"P and geometry source positions disagree by {source_error:.6g} mm")
    affine_index = saved_index_xyz_to_native(metadata, rotation_sign)
    affine_mm = saved_mm_xyz_to_native(metadata, rotation_sign)
    supplied = detector_transform is not None
    transform = np.asarray(detector_transform, dtype=np.float64) if supplied else \
        exploratory_native_detector_transform(metadata, pixel_center_offset)
    if transform.shape not in ((3, 3), (len(p), 3, 3)):
        raise ValueError("detector_transform must have shape [3,3] or [view,3,3]")
    if not np.isfinite(transform).all() or np.any(np.linalg.matrix_rank(transform) < 3):
        raise ValueError("detector_transform must be finite and nonsingular")
    source_verification = _verify_source_evidence(evidence or {}, transform, rotation_sign,
                                                  pixel_center_offset, supplied, metadata, p, g)
    verified = source_verification["verified"]
    pixel_pmat = transform @ p @ affine_mm
    evidence_record = {
        "status": "source_review_verified_numerical_gate_required" if verified else "unverified_native_sampler_and_rotation",
        "convention_document": "data/motion3d_dataset/GEOMETRY_CONVENTION.txt",
        "documented_source_sha256": dict(SOURCE_EVIDENCE_SHA256),
        "exact_sources_available_and_checked": verified,
        "source_verification": source_verification,
        "detector_transform_kind": ("source_reviewed" if verified else "caller_supplied_unverified") if supplied else "metadata_reference_candidate",
        "rotation_sign": int(rotation_sign),
        "pixel_center_offset": float(pixel_center_offset),
        "source_position_error_max_mm": source_error,
        "reference_consistency": native_reference_consistency(metadata, p, g),
        "unresolved": ["clinical_reconstruction_parity"] if verified else [
            "absolute_detector_pixel_center", "detector_axis_reversal",
            "Start_LAM_rotation_sign", "clinical_reconstruction_parity"],
        "caller_evidence_claims": dict(evidence or {}),
    }
    result = GeometryAdapter(
        pixel_pmat=np.ascontiguousarray(pixel_pmat),
        saved_index_xyz_to_native=affine_index,
        saved_mm_xyz_to_native=affine_mm,
        detector_transform=transform.copy(),
        shape_zyx=tuple(int(v) for v in metadata["shape_zyx"]),
        spacing_xyz_mm=tuple(float(v) for v in metadata["spacing_xyz_mm"]),
        verified=verified, evidence=evidence_record)
    if not allow_unverified:
        result.require_verified()
    return result
