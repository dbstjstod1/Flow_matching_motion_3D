"""Build full-support clinical operators from an explicit, report-bound setup."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F


def settings_from_report(report):
    settings = report.get("settings", report)
    for key in ("volume_bin", "detector_bin", "view_stride"):
        value = settings.get(key, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings.get("grid_policy", "native") not in ("native", "isotropic"):
        raise ValueError("grid_policy must be native or isotropic")
    return settings


def _native_grid(sample):
    shape = np.asarray(sample["metadata"]["crop"]["source_shape_zyx"])
    spacing = np.asarray(sample.get("spacing_xyz_mm", sample["metadata"].get("spacing_xyz_mm")),
                         dtype=np.float64)
    if (shape.shape != (3,) or not np.issubdtype(shape.dtype, np.integer)
            or np.any(shape < 1)):
        raise ValueError("Native full volume shape must contain three positive integers")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Native voxel spacing must contain three positive finite values")
    return shape.astype(np.int64), spacing


def computational_grid(sample, report):
    """Choose a centered grid without changing the source-backed camera transform.

    Calibrated, tilted LEAP modular cameras require isotropic voxels.  The isotropic
    policy preserves native x/y support and covers the full z cell extent with the
    smallest integer number of slices.  Its origin stays at the native full-volume
    center; padding is shared equally between the two ends of z.

    Missing policy retains the native grid for historical CPU diagnostics.
    """
    settings = settings_from_report(report)
    original_shape, native_spacing = _native_grid(sample)
    factor = settings.get("volume_bin", 1)
    policy = settings.get("grid_policy", "native")
    required_axes = original_shape if policy == "native" else original_shape[1:]
    if np.any(required_axes % factor):
        axes = "full native" if policy == "native" else "native x/y"
        raise ValueError(f"volume_bin must divide the {axes} reconstruction dimensions")
    shape = original_shape // factor
    spacing = native_spacing * factor
    if policy == "isotropic":
        if not np.isclose(native_spacing[0], native_spacing[1], rtol=0, atol=1e-8):
            raise ValueError("Isotropic grid policy requires equal native x/y voxel spacing")
        pitch = float(spacing[0])
        slices = float(original_shape[0] * native_spacing[2] / pitch)
        # Floating-point roundoff at an integral extent must not add a slice.
        shape[0] = int(np.ceil(slices - 1e-12 * max(1., abs(slices))))
        spacing = np.full(3, pitch)
    return {"volume_shape_zyx": tuple(int(n) for n in shape),
            "spacing_xyz_mm": tuple(float(s) for s in spacing), "grid_policy": policy}


def physical_support_report(sample, shape_zyx, spacing_xyz_mm):
    """Report centered voxel-cell support, including sub-voxel isotropic padding."""
    original_shape, native_spacing = _native_grid(sample)
    shape = np.asarray(shape_zyx)
    spacing = np.asarray(spacing_xyz_mm, dtype=np.float64)
    if (shape.shape != (3,) or not np.issubdtype(shape.dtype, np.integer)
            or np.any(shape < 1) or spacing.shape != (3,)
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError("Computational grid requires positive integer shape and finite spacing")
    native_extent = original_shape * native_spacing[::-1]
    extent = shape * spacing[::-1]
    padding = extent - native_extent
    tolerance = 1e-8 * np.maximum(1., native_extent)
    covered = bool(np.all(padding >= -tolerance))
    minimal_padding = bool(np.all(padding < spacing[::-1] + tolerance))
    return {"volume_shape_zyx": shape.astype(int).tolist(),
            "spacing_xyz_mm": spacing.tolist(),
            "native_volume_shape_zyx": original_shape.tolist(),
            "native_spacing_xyz_mm": native_spacing.tolist(),
            "native_extent_zyx_mm": native_extent.tolist(),
            "computational_extent_zyx_mm": extent.tolist(),
            "padding_zyx_mm": padding.tolist(),
            "center_xyz_mm": [0., 0., 0.],
            "native_support_covered": covered,
            "padding_less_than_one_voxel": minimal_padding,
            "full_support_preserved": covered and minimal_padding}


def geometry_inputs(sample, report):
    from clinical.geometry import build_geometry_adapter

    settings = settings_from_report(report)
    grid = computational_grid(sample, settings)
    meta = copy.deepcopy(sample["metadata"])
    original_shape = tuple(meta["crop"]["source_shape_zyx"])
    # A new computational grid occupies the full native reconstruction support.
    # The packaged 320-slice array is reference data, not a zero-padded truth volume.
    meta["shape_zyx"] = list(original_shape)
    meta["crop"]["shape_zyx"] = list(original_shape)
    meta["crop"]["source_saved_z_start"] = 0
    meta["crop"]["source_saved_z_stop_exclusive"] = original_shape[0]
    convention = settings.get("convention", {})
    adapter = build_geometry_adapter(
        meta, sample["projection_matrices"], sample["geometry"],
        detector_transform=convention.get("detector_transform"),
        rotation_sign=convention.get("rotation_sign", 1),
        evidence=convention.get("evidence"), allow_unverified=True,
        pixel_center_offset=convention.get("pixel_center_offset", 0.0))
    all_views, nv, nu = sample["projections"].shape
    indices = np.arange(0, all_views, settings.get("view_stride", 1))
    detector_bin = settings.get("detector_bin", 1)
    out_nv, out_nu = nv // detector_bin, nu // detector_bin
    if min(out_nv, out_nu) < 2:
        raise ValueError("Detector grid must have at least two pixels per axis")
    su, sv = out_nu / nu, out_nv / nv
    # align_corners=False resampling: i_out + .5 = scale * (i_native + .5).
    transform = np.array([[su, 0., .5 * su - .5],
                          [0., sv, .5 * sv - .5], [0., 0., 1.]])
    pixel_pmat = np.einsum("ij,vjk->vik", transform, np.asarray(adapter.pixel_pmat)[indices])
    pitch = sample["metadata"]["projection_geometry"]["detector_pixel_uv_mm"]
    return {"adapter": adapter, "pixel_pmat": pixel_pmat,
            "view_indices": indices, "projection_shape_vu": (out_nv, out_nu),
            **grid,
            "detector_pitch_uv_mm": (float(pitch[0]) / su, float(pitch[1]) / sv)}


def build_operator(sample, gate, device="cuda"):
    from clinical.operator import ClinicalOperator

    settings = settings_from_report(gate)
    geometry = geometry_inputs(sample, gate)
    meta = sample["metadata"]["projection_geometry"]
    fdk_mode = settings.get("fdk_mode", "source_native")
    if fdk_mode == "source_native" and (settings.get("detector_bin", 1) != 1
                                         or settings.get("view_stride", 1) != 1):
        raise ValueError("Source-native filtering requires every acquired detector pixel/view; "
                         "use explicit fdk_mode=legacy only for reduced comparison diagnostics")
    native = ({"native_fdk_metadata": sample["metadata"],
               "native_geometry_w": np.asarray(sample["geometry"])[:, 5],
               "native_geometry_adapter": geometry["adapter"]}
              if fdk_mode == "source_native" else {})
    op = ClinicalOperator(
        geometry["pixel_pmat"], geometry["projection_shape_vu"],
        geometry["volume_shape_zyx"], geometry["spacing_xyz_mm"],
        sod_mm=float(meta["sod_sdd_mm"][0]), sdd_mm=float(meta["sod_sdd_mm"][1]),
        angular_range_deg=float(meta["scan_angle_degrees"]), device=device,
        detector_pitch_uv_mm=geometry["detector_pitch_uv_mm"],
        backend=settings.get("backend", "leap"), fdk_mode=fdk_mode, **native)
    op.clinical_settings = settings
    op.computational_grid = physical_support_report(
        sample, geometry["volume_shape_zyx"], geometry["spacing_xyz_mm"])
    op.geometry_adapter = geometry["adapter"]
    return op


def load_inputs(sample, gate, device="cuda"):
    """Read actual negative-log measurements, without another log or HU conversion.

    Detector reduction is explicitly diagnostic interpolation, not pre-log BIN2.
    """
    settings = settings_from_report(gate)
    views = np.arange(0, sample["projections"].shape[0], settings.get("view_stride", 1))
    binning = settings.get("detector_bin", 1)
    nv, nu = sample["projections"].shape[1:]
    out_shape = (nv // binning, nu // binning)
    output = torch.empty((len(views), *out_shape), dtype=torch.float32, device=device)
    for start in range(0, len(views), 8):
        block = np.array(sample["projections"][views[start:start + 8]], copy=True)
        tensor = torch.from_numpy(block).to(device)
        if out_shape != (nv, nu):
            tensor = F.interpolate(tensor[:, None], size=out_shape,
                                   mode="bilinear", align_corners=False)[:, 0]
        output[start:start + len(tensor)] = tensor
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite measured projections")
    return {"projections": output, "mask": torch.ones_like(output, dtype=torch.bool)}


def reference_overlap(sample, reconstructed_full, report):
    """Sample the stored crop at the exact centers of the full computational grid."""
    from scipy.ndimage import map_coordinates

    grid_spec = computational_grid(sample, report)
    shape = tuple(reconstructed_full.shape)
    if shape != grid_spec["volume_shape_zyx"]:
        raise ValueError("Reconstructed shape does not match the report's computational grid")
    original_shape, native_spacing = _native_grid(sample)
    spacing_zyx = np.asarray(grid_spec["spacing_xyz_mm"])[::-1]
    coordinates = [((np.arange(n) - (n - 1) / 2) * spacing_zyx[axis]
                    / native_spacing[2 - axis] + (original_shape[axis] - 1) / 2)
                   for axis, n in enumerate(shape)]
    crop_start = int(sample["metadata"]["crop"]["source_saved_z_start"])
    coordinates[0] -= crop_start
    valid_z = (coordinates[0] >= 0) & (coordinates[0] <= sample["volume"].shape[0] - 1)
    z_indices = np.flatnonzero(valid_z)
    grid = np.meshgrid(coordinates[0][valid_z], coordinates[1], coordinates[2], indexing="ij")
    points = np.stack(grid)
    reference = map_coordinates(sample["volume"], points, order=1, mode="constant", cval=0,
                                prefilter=False)
    mask = map_coordinates(sample["fov_mask"], points, order=0, mode="constant", cval=0,
                           prefilter=False).astype(bool)
    result = reconstructed_full[z_indices]
    return result, reference, mask
