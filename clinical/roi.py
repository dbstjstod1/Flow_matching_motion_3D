"""Shared physical-grid ROI for clinical bridge training and prior inference.

Physics remains on the full isotropic reconstruction grid. The network sees
L=C M S: fixed voxel-center interpolation to native saved coordinates, the
source-backed binary FOV, and the saved-z crop. Lifting a prior delta is reverse
physical interpolation with zero support outside the ROI, not an exact inverse
of L. No anatomy is cropped before forward projection or data consistency.

Optional network-domain low-pass (policy ``native_fov_saved_z_crop_lowpass``):
L' = M G C M S, a fixed separable Gaussian of ``lowpass_sigma_mm`` applied after
the FOV mask and re-masked. It is linear, so the bridge value and its analytic
tangent transform identically, and it is applied to the measured FDK input at
inference. Measured (2026-10-20, 8 normal seeds at 0.39 mm): the raw velocity
target is dominated by sub-voxel content (a 1 mm Gaussian removes 79-84% of its
power; the CQ500 1 mm prior keeps 32% under the same blur). sigma 0.6 mm keeps
~32% of the raw target power and leaves the 512 grid and its image texture
untouched (brain texture sd 95.8 -> 93.8 HU). The lift adds the network delta
to the full-resolution volume without deconvolution.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import torch
import torch.nn.functional as F


ROI_CACHE_FORMAT = "clinical_fm3d.bridge-cache.roi.v2"
PRIOR_DOMAIN_FORMAT = "clinical_fm3d.prior-domain.v1"
ROI_POLICY = "native_fov_saved_z_crop"
ROI_POLICY_LOWPASS = "native_fov_saved_z_crop_lowpass"
ROI_POLICY_GRID = "operator_grid_fov_saved_z_crop"
ROI_POLICY_GRID_EXT = "operator_grid_fov_slab_ext_zcentred"
GRID_CONTRACT = "network grid = operator reconstruction grid (no resampling); FOV and saved-z slab sampled at voxel centers"
GRID_EXT_CONTRACT = ("network grid = operator reconstruction grid (no resampling); saved-z slab + N inferior operator slices inside the "
                     "scanner FOV cylinder (radius from the saved mask), placed at a z offset inside the zero-padded network volume")
EXTRACT_CONTRACT = "fixed physical-center linear interpolation, then binary FOV and saved-z crop"
EXTRACT_CONTRACT_LOWPASS = (EXTRACT_CONTRACT + ", then separable zero-padded Gaussian low-pass "
                            "(sigma in mm on the native spacing, 4-sigma support) and binary FOV again")
LIFT_CONTRACT = "zero-padded reverse linear interpolation; nearest-cell FOV and half-open crop support"
LIFT_CONTRACT_LOWPASS = LIFT_CONTRACT + "; network-domain delta lifted without deconvolution"


def mask_payload_sha256(mask) -> str:
    array = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if array.ndim != 3 or not np.isin(array, (0, 1)).all() or not array.any():
        raise ValueError("ROI FOV must be a nonempty binary [D,H,W] mask")
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).hexdigest()


def validate_prior_domain(domain, mask, acquisition_domain=None) -> None:
    """Validate the stored network grid independently of the full physics grid."""
    if not isinstance(domain, dict) or domain.get("format") != PRIOR_DOMAIN_FORMAT:
        raise ValueError("ROI cache/checkpoint requires a versioned prior_domain")
    if domain.get("policy") not in (ROI_POLICY, ROI_POLICY_LOWPASS, ROI_POLICY_GRID, ROI_POLICY_GRID_EXT):
        raise ValueError("Unsupported clinical ROI policy")
    lowpass = domain.get("policy") == ROI_POLICY_LOWPASS
    if domain.get("policy") == ROI_POLICY_GRID and domain.get("grid") != GRID_CONTRACT:
        raise ValueError("Operator-grid ROI policy is missing its grid contract")
    if domain.get("policy") == ROI_POLICY_GRID_EXT and (domain.get("grid") != GRID_EXT_CONTRACT
            or type(domain.get("grid_extra_slices")) is not int or domain["grid_extra_slices"] < 0
            or type(domain.get("network_z_offset")) is not int or domain["network_z_offset"] < 0):
        raise ValueError("Extended operator-grid ROI policy is missing its grid contract")
    sigma = domain.get("lowpass_sigma_mm")
    if lowpass and (type(sigma) is not float or not math.isfinite(sigma) or sigma <= 0):
        raise ValueError("Low-pass ROI policy requires a positive finite lowpass_sigma_mm")
    if not lowpass and "lowpass_sigma_mm" in domain:
        raise ValueError("lowpass_sigma_mm is only defined for the low-pass ROI policy")
    shape = domain.get("volume_shape_zyx")
    native = domain.get("native_volume_shape_zyx")
    spacing = domain.get("spacing_xyz_mm")
    crop = domain.get("saved_z_half_open")
    if (not isinstance(shape, list) or len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape)
            or not isinstance(native, list) or len(native) != 3
            or any(type(n) is not int or n < 1 for n in native)
            or not isinstance(crop, list) or len(crop) != 2
            or any(type(n) is not int for n in crop)
            or not 0 <= crop[0] < crop[1] <= native[0]
            or shape != [crop[1] - crop[0], *native[1:]]):
        raise ValueError("Prior domain native shape/crop is inconsistent")
    if (not isinstance(spacing, list) or len(spacing) != 3
            or not np.isfinite(spacing).all() or min(spacing) <= 0):
        raise ValueError("Prior domain spacing must contain three positive finite values")
    if list(mask.shape) != shape or mask_payload_sha256(mask) != domain.get("mask_payload_sha256"):
        raise ValueError("Prior domain FOV mask shape/hash mismatch")
    if (domain.get("center_convention") != "native full-volume centered voxel cells"
            or domain.get("extract") != (EXTRACT_CONTRACT_LOWPASS if lowpass else EXTRACT_CONTRACT)
            or domain.get("lift") != (LIFT_CONTRACT_LOWPASS if lowpass else LIFT_CONTRACT)
            or domain.get("context") != "masked ROI; coordinates normalized within the cropped native ROI"
            or domain.get("intensity_outside_fov_mu") != 0.0):
        raise ValueError("Prior domain is missing the physical extraction/lift contract")
    if acquisition_domain is not None:
        shape_full = acquisition_domain.get("volume_shape_zyx", [])
        pitch_full = acquisition_domain.get("spacing_xyz_mm", [])
        if (len(shape_full) != 3 or len(pitch_full) != 3
                or not np.isfinite(shape_full).all() or min(shape_full) < 1
                or any(int(n) != n for n in shape_full)
                or not np.isfinite(pitch_full).all() or min(pitch_full) <= 0):
            raise ValueError("ROI contract requires the full operator acquisition domain")
        if domain.get("policy") in (ROI_POLICY_GRID, ROI_POLICY_GRID_EXT):
            origin = domain.get("operator_z_origin")
            if (list(shape_full[1:]) != list(native[1:]) or not np.allclose(pitch_full, spacing, rtol=0, atol=1e-9)
                    or type(origin) is not int or not 0 <= origin < int(shape_full[0])):
                raise ValueError("Operator-grid ROI must share the operator's in-plane grid, spacing and a valid z origin")
        elif np.any(np.asarray(shape_full) * np.asarray(pitch_full)[::-1]
                    < np.asarray(native) * np.asarray(spacing)[::-1] - 1e-7):
            raise ValueError("Operator grid does not cover the full native reconstruction support")


def _linear_axis(value, coordinates, axis):
    """Separable zero-padded linear interpolation without a dense 3D grid."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    rounded = np.rint(coordinates)
    coordinates = np.where(np.abs(coordinates - rounded) < 1e-10, rounded, coordinates)
    size = value.shape[axis]
    if len(coordinates) == size and np.array_equal(coordinates, np.arange(size)):
        return value
    low = np.floor(coordinates).astype(np.int64)
    high = low + 1
    fraction = coordinates - low
    shape = [1] * value.ndim
    shape[axis] = len(coordinates)
    lower_weight = torch.as_tensor((1 - fraction) * ((low >= 0) & (low < size)),
                                   dtype=value.dtype, device=value.device).reshape(shape)
    upper_weight = torch.as_tensor(fraction * ((high >= 0) & (high < size)),
                                   dtype=value.dtype, device=value.device).reshape(shape)
    lower_index = torch.as_tensor(np.clip(low, 0, size - 1), device=value.device)
    upper_index = torch.as_tensor(np.clip(high, 0, size - 1), device=value.device)
    return (value.index_select(axis, lower_index) * lower_weight
            + value.index_select(axis, upper_index) * upper_weight)


def gaussian_kernel_1d(sigma_voxels, *, dtype=torch.float64, device="cpu"):
    """Normalized Gaussian taps truncated at 4 sigma (odd length >= 3)."""
    if not math.isfinite(sigma_voxels) or sigma_voxels <= 0:
        raise ValueError("Gaussian sigma must be a positive finite number of voxels")
    radius = max(1, int(math.ceil(4 * sigma_voxels)))
    taps = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (taps / sigma_voxels) ** 2)
    return (kernel / kernel.sum()).to(dtype=dtype, device=device)


def _lowpass_axis(value, kernel, axis):
    """Zero-padded separable convolution of a [D,H,W] volume along one axis."""
    shape = [1, 1, 1, 1, 1]
    shape[2 + axis] = kernel.numel()
    padding = [0, 0, 0]
    padding[axis] = kernel.numel() // 2
    return F.conv3d(value[None, None], kernel.reshape(shape), padding=tuple(padding))[0, 0]


class ClinicalROI:
    def __init__(self, native_shape_zyx, native_spacing_xyz_mm, saved_z_half_open,
                 mask, operator_shape_zyx, operator_spacing_xyz_mm, lowpass_sigma_mm=0.0,
                 grid_domain=False, operator_z_origin=None, grid_extra_slices=0, network_z_offset=0):
        self.native_shape = tuple(int(n) for n in native_shape_zyx)
        self.native_spacing = tuple(float(n) for n in native_spacing_xyz_mm)
        self.crop = tuple(int(n) for n in saved_z_half_open)
        self.operator_shape = tuple(int(n) for n in operator_shape_zyx)
        self.operator_spacing = tuple(float(n) for n in operator_spacing_xyz_mm)
        if isinstance(lowpass_sigma_mm, bool) or not isinstance(lowpass_sigma_mm, (int, float)) \
                or not math.isfinite(lowpass_sigma_mm) or lowpass_sigma_mm < 0:
            raise ValueError("lowpass_sigma_mm must be a finite non-negative number (0 disables the low-pass)")
        self.lowpass_sigma_mm = float(lowpass_sigma_mm)
        # Own the mask before the source memory map is closed.
        digest = mask_payload_sha256(mask)
        self.mask = torch.as_tensor(np.array(mask, dtype=bool, copy=True))
        lowpass = self.lowpass_sigma_mm > 0
        if grid_domain and (lowpass or self.native_shape[1:] != self.operator_shape[1:]
                            or not np.allclose(self.native_spacing, self.operator_spacing, rtol=0, atol=1e-9)):
            raise ValueError("The operator-grid ROI is the unresampled reconstruction grid without a low-pass")
        if (operator_z_origin is not None) != bool(grid_domain):
            raise ValueError("operator_z_origin is required for, and only for, the operator-grid ROI")
        if grid_domain and (isinstance(operator_z_origin, bool) or not isinstance(operator_z_origin, (int, np.integer))
                            or operator_z_origin < 0 or operator_z_origin >= self.operator_shape[0]):
            raise ValueError("operator_z_origin must be an operator slice index")
        self.grid_domain = bool(grid_domain)
        self.operator_z_origin = int(operator_z_origin) if grid_domain else None
        for name, value in (("grid_extra_slices", grid_extra_slices), ("network_z_offset", network_z_offset)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0 or (value and not grid_domain):
                raise ValueError(f"{name} must be a non-negative integer and applies only to the operator-grid ROI")
        self.grid_extra_slices, self.network_z_offset = int(grid_extra_slices), int(network_z_offset)
        grid_ext = grid_domain and (self.grid_extra_slices > 0 or self.network_z_offset > 0)
        self.prior_domain = {
            "format": PRIOR_DOMAIN_FORMAT,
            "policy": (ROI_POLICY_GRID_EXT if grid_ext else ROI_POLICY_GRID) if grid_domain else (ROI_POLICY_LOWPASS if lowpass else ROI_POLICY),
            "volume_shape_zyx": list(self.mask.shape),
            "spacing_xyz_mm": list(self.native_spacing),
            "native_volume_shape_zyx": list(self.native_shape),
            "saved_z_half_open": list(self.crop), "mask_payload_sha256": digest,
            "center_convention": "native full-volume centered voxel cells",
            "extract": EXTRACT_CONTRACT_LOWPASS if lowpass else EXTRACT_CONTRACT,
            "lift": LIFT_CONTRACT_LOWPASS if lowpass else LIFT_CONTRACT,
            "context": "masked ROI; coordinates normalized within the cropped native ROI",
            "intensity_outside_fov_mu": 0.0,
        }
        if lowpass:
            self.prior_domain["lowpass_sigma_mm"] = self.lowpass_sigma_mm
        if grid_domain:
            self.prior_domain["grid"] = GRID_EXT_CONTRACT if grid_ext else GRID_CONTRACT
            self.prior_domain["operator_z_origin"] = self.operator_z_origin
            self.prior_domain["zero_padded_beyond_operator"] = bool(
                self.operator_z_origin + self.native_shape[0] - self.network_z_offset > self.operator_shape[0])
            if grid_ext:
                self.prior_domain["grid_extra_slices"] = self.grid_extra_slices
                self.prior_domain["network_z_offset"] = self.network_z_offset
        # Gaussian taps per axis in NATIVE voxels (zyx order), cached per device/dtype.
        self._lowpass_sigma_voxels = tuple(self.lowpass_sigma_mm / pitch
                                           for pitch in np.asarray(self.native_spacing)[::-1]) if lowpass else None
        self._kernels = {}
        validate_prior_domain(self.prior_domain, self.mask, {
            "volume_shape_zyx": list(self.operator_shape),
            "spacing_xyz_mm": list(self.operator_spacing)})
        native_pitch = np.asarray(self.native_spacing)[::-1]
        operator_pitch = np.asarray(self.operator_spacing)[::-1]
        self._extract_coordinates = []
        self._lift_coordinates = []
        for axis in range(3):
            offset = self.crop[0] if axis == 0 else 0
            if self.grid_domain:
                # Integer slice/voxel mapping: network index k <-> operator index k - zoff + origin (z) or k (y, x).
                # Indices beyond the operator extent are zero padding (zero weight in _linear_axis).
                origin = (self.operator_z_origin - self.network_z_offset) if axis == 0 else 0
                self._extract_coordinates.append(np.arange(self.mask.shape[axis], dtype=np.float64) + offset + origin)
                self._lift_coordinates.append(np.arange(self.operator_shape[axis], dtype=np.float64) - offset - origin)
                continue
            physical = (np.arange(self.mask.shape[axis]) + offset
                        - (self.native_shape[axis] - 1) / 2) * native_pitch[axis]
            self._extract_coordinates.append(physical / operator_pitch[axis]
                                             + (self.operator_shape[axis] - 1) / 2)
            physical_full = (np.arange(self.operator_shape[axis])
                             - (self.operator_shape[axis] - 1) / 2) * operator_pitch[axis]
            self._lift_coordinates.append(physical_full / native_pitch[axis]
                                          + (self.native_shape[axis] - 1) / 2 - offset)
        self._device_masks = {}
        self._device_support = {}

    @classmethod
    def from_sample(cls, sample, op, lowpass_sigma_mm=0.0):
        metadata = sample["metadata"]
        crop = metadata["crop"]
        native_shape = crop["source_shape_zyx"]
        bounds = (crop["source_saved_z_start"], crop["source_saved_z_stop_exclusive"])
        if list(native_shape) != [512, 512, 512] or bounds != (0, 320):
            raise ValueError("--roi-native-top320 requires native512^3 and saved z[0:320]")
        spacing = np.asarray(metadata["spacing_xyz_mm"], dtype=np.float64)
        slices = native_shape[0] * spacing[2] / spacing[0]
        expected = (int(np.ceil(slices - 1e-12 * max(1., abs(slices)))), 512, 512)
        if (tuple(op.volume_shape_zyx) != expected
                or not np.allclose(op.spacing_xyz_mm, spacing[0], rtol=0, atol=1e-8)):
            raise ValueError("Native-top320 prior requires the full-resolution isotropic physics grid; "
                             "reduced-grid upsampling is not this training contract")
        return cls(native_shape, metadata["spacing_xyz_mm"], bounds, sample["fov_mask"],
                   op.volume_shape_zyx, op.spacing_xyz_mm, lowpass_sigma_mm=lowpass_sigma_mm)

    @classmethod
    def from_sample_operator_grid(cls, sample, op, pad_z_to=None, extra_slices=0, center_z=False):
        """Network domain = the operator's (possibly binned) isotropic reconstruction grid.

        No resampling to native coordinates: the prior sees the reconstruction as the
        operator produces it. The FOV mask and the saved-z slab of the native volume are
        transferred by sampling at operator voxel centers (nearest native voxel); slices
        whose centre lies outside the saved slab are dropped from the network volume.
        Used for the 1 mm-class experiment (volume_bin 2 -> 0.78 mm, 256^2 in-plane).
        `pad_z_to` (e.g. 256) appends zero slices BELOW the saved slab (inferior side) so the
        network volume becomes pad_z_to x ny x nx, mimicking a 256^3 problem while the
        superior crop stays exactly as saved; the padded slices are outside the FOV mask.
        `extra_slices` (user 2026-10-24) keeps that many operator slices BELOW the saved slab as well,
        masked by the scanner FOV cylinder (radius read off the saved mask's last slice), and
        `center_z` places slab+extra at the centre of the padded volume instead of at its top.
        """
        metadata = sample["metadata"]
        crop = metadata["crop"]
        native_shape = np.asarray(crop["source_shape_zyx"], dtype=np.int64)
        saved = (int(crop["source_saved_z_start"]), int(crop["source_saved_z_stop_exclusive"]))
        native_pitch = np.asarray(metadata["spacing_xyz_mm"], dtype=np.float64)[::-1]      # zyx
        op_shape = np.asarray(op.volume_shape_zyx, dtype=np.int64)
        op_pitch = np.asarray(op.spacing_xyz_mm, dtype=np.float64)[::-1]
        native_mask = np.asarray(sample["fov_mask"], dtype=bool)
        if native_mask.shape != (saved[1] - saved[0], int(native_shape[1]), int(native_shape[2])):
            raise ValueError("Native FOV mask must cover the saved slab of the native volume")
        # Operator voxel centres -> nearest native voxel index per axis (both grids centred).
        index = []
        for axis in range(3):
            physical = (np.arange(op_shape[axis]) - (op_shape[axis] - 1) / 2) * op_pitch[axis]
            index.append(np.rint(physical / native_pitch[axis] + (native_shape[axis] - 1) / 2).astype(np.int64))
        inside_z = (index[0] >= saved[0]) & (index[0] < saved[1])
        if not inside_z.any():
            raise ValueError("No operator slice lies inside the saved native slab")
        z0, z1 = int(np.argmax(inside_z)), int(len(inside_z) - np.argmax(inside_z[::-1]))
        if not inside_z[z0:z1].all():
            raise ValueError("Saved-slab support must be one contiguous operator z range")
        iy = np.clip(index[1], 0, native_shape[1] - 1)
        ix = np.clip(index[2], 0, native_shape[2] - 1)
        mask = native_mask[np.ix_(index[0][z0:z1] - saved[0], iy, ix)]
        if isinstance(extra_slices, bool) or not isinstance(extra_slices, (int, np.integer)) or extra_slices < 0:
            raise ValueError("extra_slices must be a non-negative integer")
        extra = min(int(extra_slices), int(op_shape[0]) - z1)
        if extra > 0:
            area = float(mask[-1].mean())
            radius = math.sqrt(area * mask.shape[1] * mask.shape[2] / math.pi)
            yy, xx = np.meshgrid(np.arange(mask.shape[1]) - (mask.shape[1] - 1) / 2,
                                 np.arange(mask.shape[2]) - (mask.shape[2] - 1) / 2, indexing="ij")
            cylinder = (np.sqrt(yy ** 2 + xx ** 2) < radius)
            mask = np.concatenate([mask, np.repeat(cylinder[None], extra, axis=0)], axis=0)
        depth = z1 - z0 + extra
        zoff = 0
        if pad_z_to is not None:
            if isinstance(pad_z_to, bool) or not isinstance(pad_z_to, (int, np.integer)) or pad_z_to < depth:
                raise ValueError("pad_z_to must be an integer >= the saved-slab depth on the operator grid")
            zoff = (int(pad_z_to) - depth) // 2 if center_z else 0
            full = np.zeros((int(pad_z_to), *mask.shape[1:]), dtype=bool)
            full[zoff:zoff + depth] = mask
            mask, depth = full, int(pad_z_to)
        elif center_z:
            raise ValueError("center_z needs pad_z_to")
        network_shape = (depth, int(op_shape[1]), int(op_shape[2]))
        return cls(network_shape, tuple(float(p) for p in op_pitch[::-1]), (0, depth), mask,
                   op.volume_shape_zyx, op.spacing_xyz_mm, grid_domain=True, operator_z_origin=z0,
                   grid_extra_slices=extra, network_z_offset=zoff)

    @classmethod
    def from_sample_for_domain(cls, sample, op, domain, *, strict_z_offset=True):
        """Rebuild the ROI a checkpoint/monitor input was trained with (policy + sigma).

        `strict_z_offset=False` (inference on another acquisition, user 2026-10-29): the z-centred
        extended-grid policy is rebuilt from the case's own slab depth, so its network_z_offset may
        differ from the stored one; the patch prior does not depend on where the slab sits."""
        if not isinstance(domain, dict) or domain.get("policy") not in (ROI_POLICY, ROI_POLICY_LOWPASS, ROI_POLICY_GRID, ROI_POLICY_GRID_EXT):
            raise ValueError("Stored prior domain has no supported clinical ROI policy")
        if domain["policy"] == ROI_POLICY_GRID:
            return cls.from_sample_operator_grid(sample, op, pad_z_to=int(domain["volume_shape_zyx"][0]))
        if domain["policy"] == ROI_POLICY_GRID_EXT:
            roi = cls.from_sample_operator_grid(sample, op, pad_z_to=int(domain["volume_shape_zyx"][0]),
                                                extra_slices=int(domain["grid_extra_slices"]), center_z=int(domain["network_z_offset"]) > 0)
            if roi.prior_domain["network_z_offset"] != int(domain["network_z_offset"]):
                if strict_z_offset:
                    raise ValueError("Stored extended operator-grid domain cannot be rebuilt with the same z offset")
                print(json.dumps({"note": "extended-grid domain rebuilt with a case-specific z offset", "stored": int(domain["network_z_offset"]), "case": roi.prior_domain["network_z_offset"]}), flush=True)
            return roi
        sigma = domain.get("lowpass_sigma_mm", 0.0) if domain["policy"] == ROI_POLICY_LOWPASS else 0.0
        if domain["policy"] == ROI_POLICY_LOWPASS and (type(sigma) is not float or not sigma > 0):
            raise ValueError("Stored low-pass prior domain lacks a valid lowpass_sigma_mm")
        return cls.from_sample(sample, op, lowpass_sigma_mm=sigma)

    def _lowpass(self, value):
        if self._lowpass_sigma_voxels is None:
            return value
        key = (str(value.device), value.dtype)
        if key not in self._kernels:
            self._kernels[key] = tuple(gaussian_kernel_1d(s, dtype=value.dtype, device=value.device)
                                       for s in self._lowpass_sigma_voxels)
        for axis, kernel in enumerate(self._kernels[key]):
            value = _lowpass_axis(value, kernel, axis)
        return value

    def _mask_on(self, device):
        key = str(device)
        if key not in self._device_masks:
            self._device_masks[key] = self.mask.to(device)
        return self._device_masks[key]

    def full_support_mask(self, device="cpu"):
        """Hard support on full voxel centers; no prior update leaks outside ROI."""
        key = str(device)
        if key not in self._device_support:
            support = self._mask_on(device)
            for axis, coordinates in enumerate(self._lift_coordinates):
                size = support.shape[axis]
                nearest = np.floor(coordinates + .5).astype(np.int64)
                valid = (coordinates >= -.5) & (coordinates < size - .5)
                index = torch.as_tensor(np.clip(nearest, 0, size - 1), device=device)
                shape = [1, 1, 1]
                shape[axis] = len(coordinates)
                support = support.index_select(axis, index) & torch.as_tensor(valid, device=device).reshape(shape)
            self._device_support[key] = support
        return self._device_support[key]

    def extract(self, full_volume):
        if tuple(full_volume.shape) != self.operator_shape or not full_volume.is_floating_point():
            raise ValueError("ROI extraction needs the full floating-point operator volume")
        value = full_volume
        for axis, coordinates in enumerate(self._extract_coordinates):
            value = _linear_axis(value, coordinates, axis)
        mask = self._mask_on(value.device)
        value = value * mask
        if self._lowpass_sigma_voxels is not None:
            value = self._lowpass(value) * mask
        return value

    def lift_delta(self, roi_delta):
        if tuple(roi_delta.shape) != tuple(self.mask.shape) or not roi_delta.is_floating_point():
            raise ValueError("Prior delta must match the native ROI grid")
        value = roi_delta * self._mask_on(roi_delta.device)
        for axis, coordinates in enumerate(self._lift_coordinates):
            value = _linear_axis(value, coordinates, axis)
        return value * self.full_support_mask(value.device)

    def require_prior_domains(self, domains):
        if self.prior_domain not in domains:
            raise ValueError("Inference native ROI/FOV contract differs from checkpoint training; "
                             "a prior-domain shift cannot bypass the shared crop/mask contract")
