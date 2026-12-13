"""Source-transcribed scanner FDK diagnostic; NEVER a training/inference backend.

This isolates scanner geometry parity from algorithm differences in FM3D's FDK.
Only the delivered static bright4tft full-360 BIN2 path is implemented. Native
detector samples, opposite-view completion, filtering, and projective weights
are preserved. The generic FM3D torch backprojection reference supplies the
bilinear sum. LEAP production forward/backprojectors are not changed or certified.

Source: reconstruction_engine_delivery_20261019/source/FDK_Reconstruction.cpp
44-156, 4061-4067, 5194-5243, 5351-5425; cuFDK.cu 1889-2013,
2034-2173, 3015-3126; motion_bin2.cpp.inc 65-83; motion_bin2_sampling.h.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.fft import irfft, rfft
import torch


@dataclass(frozen=True)
class NativeFilterConfig:
    views: int
    nv: int
    nu: int
    old_nu: int
    old_ext: int
    ext: int
    nu_ext: int
    opposite_length: int
    seam_length: int
    fft_length: int
    center_u: float
    center_u_ext: float
    center_v: float
    opposition_shift: float
    du: float
    dv: float
    sod: float
    sdd: float
    cutoff: float
    smooth: float

    @property
    def iso_pitch(self):
        return self.du * self.sod / self.sdd


def native_filter_config(metadata):
    g, b, pars = metadata["projection_geometry"], metadata["projection_binning"], metadata["native_parameters"]
    if abs(float(g["scan_angle_degrees"]) - 360) > 1e-4 or int(g["dynamic_calibration"]) != 0:
        raise NotImplementedError("native source diagnostic only supports static full-360 bright4tft BIN2")
    if (g["rotation_dir"], g["ureverse"], g["vreverse"]) != (-1, -1, -1):
        raise NotImplementedError("native diagnostic requires delivered rotation/reversal convention")
    if b["factor_uv"] != [2, 2] or not g.get("volume_xy_transpose"):
        raise NotImplementedError("native diagnostic requires delivered bright4tft BIN2 orientation")
    views, nv, nu = map(int, metadata["projection_shape_view_v_u"])
    old_nu = int(b["before_shape_view_v_u"][2])
    extent = np.float32(b["detector_extent_before_uv"][0])
    ratio = np.float32(pars["proj_extrapolation_ulen"])
    # cpp4064 modifies the configured extension ratio before GeometryCoordDefine.
    adjusted = np.float32(np.float32(extent + np.float32(extent * ratio)) / np.float32(old_nu) - np.float32(1))
    old_ext = int(math.floor(float(np.float32(old_nu) * adjusted))) if int(pars["proj_extrapolation"]) > 0 else 0
    ext = (old_ext + 1) // 2
    nu_ext = nu + ext
    shift = float(b["array_shift_after_uv_pixels"][0])
    opposite = math.ceil(ext + 2 * shift)
    if opposite <= 0:
        raise NotImplementedError("native diagnostic requires the positive-offset half-fan path")
    seam = int(abs(shift) * 3 / 4)
    fft_size = min(4096, 2 ** math.ceil(math.log2(2 * (nu_ext + opposite) - 1)))
    if fft_size < nu_ext + opposite:
        raise ValueError("native FFT cap is too short for this acquisition")
    center_u, center_v = map(float, b["array_center_after_uv_pixels"])
    center_ext = float((np.float32(old_nu + old_ext) / 2 -
                        np.float32(b["array_shift_before_uv_pixels"][0])) / 2)
    opposition_shift = float(b["array_shift_before_uv_pixels"][0]) / 2 + (old_nu % 2) / 4
    return NativeFilterConfig(views, nv, nu, old_nu, old_ext, ext, nu_ext, opposite,
                              seam, fft_size, center_u, center_ext, center_v,
                              opposition_shift, *map(float, g["detector_pixel_uv_mm"]),
                              *map(float, g["sod_sdd_mm"]),
                              float(pars["CUTOFF_V"]), float(pars["SMOOTH_V"]))


def source_ramp_spectrum(length, pitch, cutoff, smooth):
    """cuFilter_Space_Step1/2/3 + cuShift; convolution includes pitch exactly once."""
    if length < 2 or length % 2 or pitch <= 0 or not 0 < cutoff <= .5 or not 0 <= smooth <= 1:
        raise ValueError("invalid native ramp parameters")
    x = np.arange(length, dtype=np.float64) - length / 2
    fm = cutoff / pitch
    def ramp_at(q):
        return fm**2 * (2 * np.sinc(2 * fm * pitch * q) - np.sinc(fm * pitch * q)**2)
    kernel = smooth * ramp_at(x) + (1 - smooth) * .5 * (ramp_at(x - .5 / cutoff) + ramp_at(x + .5 / cutoff))
    # Native CUFFT inverse is unnormalized, then cuComplex2float divides by N
    # and multiplies deltaS. scipy.irfft already supplies that 1/N.
    return rfft(np.fft.ifftshift(kernel).astype(np.float32)) * pitch


def _row_sampling(coordinates, cfg):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    clamped = coordinates.clip(0, cfg.nu - 1)
    low = np.floor(clamped).astype(np.int64)
    high = np.minimum(low + 1, cfg.nu - 1)
    fraction = (clamped - low).astype(np.float32)
    distance = np.maximum(np.maximum(-2 * coordinates - 1, 2 * coordinates - cfg.old_nu + 1), 0)
    taper = np.ones_like(distance)
    if cfg.old_ext:
        active = distance > 0
        taper[active] = np.cos(np.pi * distance[active] / (2 * cfg.old_ext))
        taper[distance >= cfg.old_ext] = 0
    else:
        taper[distance > 0] = 0
    return low, high, fraction, taper.astype(np.float32)


def _sample_columns(frame, coordinates, cfg):
    low, high, fraction, taper = _row_sampling(coordinates, cfg)
    return ((1 - fraction) * frame[:, low] + fraction * frame[:, high]) * taper


def native_filtered_view(projections, view, cfg, spectrum=None, workers=1):
    """One original-resolution post-filter/post-redundancy view [nv,nu_ext]."""
    if tuple(projections.shape) != (cfg.views, cfg.nv, cfg.nu):
        raise ValueError("native projections must retain every acquired view/row/column")
    spectrum = source_ramp_spectrum(cfg.fft_length, cfg.iso_pitch, cfg.cutoff, cfg.smooth) if spectrum is None else spectrum
    yy = np.arange(cfg.nv, dtype=np.float64)[:, None]
    def cone_weight(xx):
        u = (xx + .5 - cfg.center_u_ext) * cfg.du
        v = (yy + .5 - cfg.center_v) * cfg.dv
        return (cfg.sdd / np.sqrt(u*u + v*v + cfg.sdd**2)).astype(np.float32)
    buffer = np.zeros((cfg.nv, cfg.fft_length), dtype=np.float32)
    ii = np.arange(cfg.opposite_length, dtype=np.float64)
    # The source deliberately divides this pixel-index expression by D/2;
    # retain it literally instead of replacing it with a physical fan angle.
    beta = np.arctan(-(ii - cfg.nu * .5 - cfg.opposition_shift + .5) / (cfg.sdd * .5))
    angle_step = 2 * np.pi / cfg.views
    opposite_view = (view * angle_step + np.pi + 2 * beta) / angle_step
    v0 = np.floor(opposite_view).astype(np.int64)
    fraction_view = (opposite_view - v0).astype(np.float32)
    v1 = (v0 + 1) % cfg.views
    v0 %= cfg.views
    mirror = (cfg.old_nu + cfg.old_ext) * .5 - 1 - ii
    low, high, fraction_u, taper = _row_sampling(mirror, cfg)
    # Index columns from their own opposite views, keeping the native full
    # acquisition available even when only selected output views are requested.
    rows = np.arange(cfg.nv)[:, None]
    a = (1 - fraction_u) * projections[v0[None], rows, low[None]] + fraction_u * projections[v0[None], rows, high[None]]
    b = (1 - fraction_u) * projections[v1[None], rows, low[None]] + fraction_u * projections[v1[None], rows, high[None]]
    buffer[:, :cfg.opposite_length] = ((1 - fraction_view) * a + fraction_view * b) * taper * cone_weight(mirror)
    columns = np.arange(cfg.nu_ext, dtype=np.float64)
    normal = _sample_columns(np.asarray(projections[view]), columns, cfg) * cone_weight(columns)
    buffer[:, cfg.opposite_length:cfg.opposite_length + cfg.nu_ext] = normal
    if cfg.seam_length:
        seam_indices = np.arange(cfg.opposite_length - cfg.seam_length, cfg.opposite_length)
        delta = buffer[:, cfg.opposite_length] - buffer[:, cfg.opposite_length - 1]
        blend = np.sin(np.pi * (seam_indices + .5 - cfg.opposite_length + cfg.seam_length) / (2 * cfg.seam_length)).astype(np.float32)
        buffer[:, seam_indices] += delta[:, None] * blend
    filtered = irfft(rfft(buffer, axis=-1, workers=workers) * spectrum,
                      n=cfg.fft_length, axis=-1, workers=workers)
    # cuProj_Cut_Mul extracts at the same integer opposite length as insertion.
    filtered = filtered[:, cfg.opposite_length:cfg.opposite_length + cfg.nu_ext]
    weights = np.full(cfg.nu_ext, 2.0, dtype=np.float32)
    active = columns < 2 * cfg.center_u
    weights[active] = 2 * np.sin((columns[active] + .5) / (2 * cfg.center_u) * np.pi * .5)**2
    return np.ascontiguousarray(filtered * weights, dtype=np.float32)


def reconstruct_native_diagnostic(sample, adapter, *, volume_bin=8, view_stride=1,
                                  view_chunk=4, workers=4, progress=None,
                                  native_voxel_centers=False):
    """Full native detector filtering + generic native-P torch reference BP.

    ``adapter`` must address the FULL saved volume in centred mm. View stride is
    a diagnostic angular quadrature only; full projections feed opposite rays.
    This cannot grant permission to train or infer with the production operator.
    """
    from fm3d.projector_3d import _backproject_static_torch
    cfg = native_filter_config(sample["metadata"])
    original = tuple(sample["metadata"]["crop"]["source_shape_zyx"])
    if tuple(adapter.shape_zyx) != original or any(n % volume_bin for n in original):
        raise ValueError("native diagnostic adapter must cover the original full reconstruction")
    if not adapter.verified:
        raise ValueError("native diagnostic requires the source-verified geometry adapter")
    indices = np.arange(0, cfg.views, int(view_stride))
    if len(indices) < 2 or int(view_stride) < 1:
        raise ValueError("at least two sampled views and positive stride required")
    shape = tuple(n // volume_bin for n in original)
    spacing = tuple(float(s) * volume_bin for s in sample["spacing_xyz_mm"])
    # P's third row keeps the ORIGINAL projective scale. Multiplying filtered
    # data by geoW^2 gives native (geoW / Wtmp)^2 under the existing 1/Wtmp^2 BP.
    p = np.asarray(adapter.pixel_pmat)
    native_spacing = np.asarray(sample["spacing_xyz_mm"], dtype=np.float64)
    grid_shift_voxels = volume_bin // 2 - (volume_bin - 1) / 2 if native_voxel_centers else 0.
    if grid_shift_voxels:
        # Deterministic grid sampling, NOT fitted image alignment: ordinary
        # binned-cell centers have original indices (bin-1)/2 + bin*i. Choose
        # bin//2 + bin*i instead, to compare exact original reconstruction voxels
        # without first interpolating the stored native reconstruction.
        translation = np.eye(4)
        translation[:3, 3] = grid_shift_voxels * native_spacing
        p = p @ translation
    spectrum = source_ramp_spectrum(cfg.fft_length, cfg.iso_pitch, cfg.cutoff, cfg.smooth)
    reconstructed = torch.zeros((1, math.prod(shape)), dtype=torch.float32)
    for start in range(0, len(indices), view_chunk):
        views = indices[start:start + view_chunk]
        filtered = np.stack([native_filtered_view(sample["projections"], int(v), cfg, spectrum, workers)
                             for v in views])
        native_weight = np.asarray(sample["geometry"])[views, 5].astype(np.float64)**2 * (2 * np.pi / len(indices)) / 2
        filtered *= native_weight[:, None, None].astype(np.float32)
        with torch.no_grad():
            reconstructed += _backproject_static_torch(
                torch.from_numpy(filtered)[None], torch.from_numpy(p[views].astype(np.float32))[None],
                D=shape[0], H=shape[1], W=shape[2], dx=spacing[0], dy=spacing[1], dz=spacing[2],
                du=1., dv=1., u0=(cfg.nu_ext - 1) / 2, v_off=(cfg.nv - 1) / 2,
                half_u=cfg.nu_ext / 2, half_v=cfg.nv / 2, eps=1e-8,
                view_chunk=view_chunk, vox_chunk=262144)
        if progress is not None:
            progress(min(start + view_chunk, len(indices)), len(indices))
    return reconstructed.reshape(shape).numpy(), {
        "backend": "source_transcribed_native_filter_plus_fm3d_torch_reference_backprojection",
        "production_backend": False, "geometry_source_verified": True,
        "native_filter_config": asdict(cfg), "view_stride": int(view_stride),
        "selected_views": len(indices), "native_opposite_views_available": cfg.views,
        "native_detector_sampling_unchanged": True, "volume_bin": int(volume_bin),
        "voxel_sampling": "original_native_voxel_centers" if native_voxel_centers else "binned_cell_centers",
        "sampling_grid_shift_native_voxels_xyz": [float(grid_shift_voxels)] * 3,
        "first_original_voxel_index_xyz": ([volume_bin // 2] * 3 if native_voxel_centers else [(volume_bin - 1) / 2] * 3),
        "fitted_intensity_scale_applied": False,
        "limitations": ["CPU floating-point/FFT differs from vendor CUDA",
                        "generic torch border interpolation differs from native clamped boundary",
                        "this diagnostic does not validate production LEAP or scanner FDK equivalence"],
    }


def native_lattice_overlap(sample, reconstruction, volume_bin):
    """Directly select original saved-array voxels; no interpolation or registration."""
    indices = [np.arange(n) * volume_bin + volume_bin // 2 for n in reconstruction.shape]
    z = indices[0] - int(sample["metadata"]["crop"]["source_saved_z_start"])
    good = (z >= 0) & (z < sample["volume"].shape[0])
    selection = np.ix_(z[good], indices[1], indices[2])
    return reconstruction[good], np.asarray(sample["volume"][selection]), np.asarray(sample["fov_mask"][selection]).astype(bool)


def main(argv=None):
    """Reproducible read-only diagnostic entrypoint, with no training/inference gate."""
    import argparse
    import json
    from pathlib import Path
    import time
    from .data import ARRAY_KEYS, DEFAULT_PACKAGE, case_fingerprint, close_case, file_sha256, load_case, read_json, write_json_new
    from .runtime import geometry_inputs, reference_overlap
    from .gate import comparison, save_montage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--case", required=True)
    parser.add_argument("--convention", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--volume-bin", type=int, default=8)
    parser.add_argument("--view-stride", type=int, default=1)
    parser.add_argument("--native-voxel-centers", action="store_true",
                        help="Evaluate predetermined exact original voxel centers; compare without interpolating the stored volume")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if min(args.volume_bin, args.view_stride, args.threads) < 1:
        parser.error("volume bin, view stride and thread count must be positive")
    torch.set_num_threads(args.threads)
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    sample = load_case(args.package, args.case)
    root = Path(__file__).resolve().parents[1]
    files = [Path(__file__), root / "clinical/geometry.py", root / "clinical/runtime.py",
             root / "clinical/data.py", root / "clinical/gate.py",
             root / "clinical/source_convention.py", root / "fm3d/projector_3d.py"]
    convention = read_json(args.convention)
    evidence = convention.get("evidence", {})
    # The geometry verifier additionally checks the declared archived hashes.
    files += [Path(p) for p in evidence.get("source_paths", {}).values()]
    hashes = {str(p.resolve()): file_sha256(p) for p in files}
    fingerprint = case_fingerprint(sample)
    report = {"schema": "clinical_fm3d.native-source-diagnostic.v1", "case_id": args.case,
              "status": "diagnostic_only", "production_gate_passed": False,
              "permitted_purposes": [], "data_fingerprint": fingerprint,
              "source_sha256": hashes, "convention_file_sha256": file_sha256(args.convention),
              "settings": {"volume_bin": args.volume_bin, "detector_bin": 1,
                           "view_stride": 1, "convention": convention}}
    try:
        report["npy_sha256"] = {key: file_sha256(sample["_paths"][key]) for key in ARRAY_KEYS}
        if any(value != sample["metadata"]["arrays"][key]["npy_sha256"] for key, value in report["npy_sha256"].items()):
            raise ValueError("Clinical payload checksum mismatch")
        adapter = geometry_inputs(sample, report)["adapter"]
        def progress(done, total):
            if done % 120 == 0 or done == total:
                print(f"Native source diagnostic: {done}/{total} views, {time.monotonic()-started:.1f}s", flush=True)
        reconstruction, detail = reconstruct_native_diagnostic(
            sample, adapter, volume_bin=args.volume_bin, view_stride=args.view_stride,
            workers=args.threads, progress=progress, native_voxel_centers=args.native_voxel_centers)
        if args.native_voxel_centers:
            result, reference, mask = native_lattice_overlap(sample, reconstruction, args.volume_bin)
        else:
            result, reference, mask = reference_overlap(sample, reconstruction, report)
        report.update(detail)
        report["geometry_evidence"] = adapter.evidence
        report["native_reference_comparison"] = comparison(result, reference, mask)
        report["reference_interpolation_applied"] = not args.native_voxel_centers
        np.save(output / "full_reconstruction_mu.npy", reconstruction, allow_pickle=False)
        np.savez_compressed(output / "reference_overlap.npz", reconstruction=result, reference=reference, mask=mask)
        save_montage(output / "reference_comparison.png", result, reference, mask, report["native_reference_comparison"])
        if case_fingerprint(sample) != fingerprint or any(file_sha256(p) != digest for p, digest in hashes.items()):
            raise RuntimeError("Input data or implementation changed during native diagnostic")
        report["elapsed_seconds"] = time.monotonic() - started
        write_json_new(output / "native_reference.json", report)
        print(json.dumps(report["native_reference_comparison"], indent=2), flush=True)
        print(f"Diagnostic only; production gate unchanged: {output / 'native_reference.json'}", flush=True)
    finally:
        close_case(sample)


if __name__ == "__main__":
    main()
