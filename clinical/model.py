"""Clinical-only checkpoint and intensity contract around the shared 3D patch U-Net.

No CQ500 intensity transform, dataset, checkpoint, or default path is imported.
The network predicts a tangent in explicitly scaled attenuation space. In
particular, ``x + (1-t)*v`` is not claimed to be a clean clinical target.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from fm3d.prior_patch import predict_x1_patched
from fm3d.unet_3d import UNet3D


CHECKPOINT_FORMAT = "clinical_fm3d.checkpoint.v1"
CACHE_FORMAT = "clinical_fm3d.bridge-cache.v1"
METHODS = {"data_tangent_analytic", "finite_difference_data_tangent", "measured_fdk_tangent_exact"}


def acquisition_domain(sample: dict, gate: dict, op) -> dict:
    """Physical grid and acquisition contract; case identity is deliberately separate."""
    settings = gate["settings"]
    geometry = sample["metadata"]["projection_geometry"]
    return {"format": "clinical_fm3d.acquisition-domain.v1",
            "spacing_xyz_mm": list(op.spacing_xyz_mm),
            "volume_shape_zyx": list(op.volume_shape_zyx),
            "projection_shape_vu": list(op.projection_shape_vu),
            "view_count": int(op.P_nom.shape[0]),
            "detector_pitch_uv_mm": list(op.rectification.pitch_uv_mm),
            "scan_angle_degrees": float(geometry["scan_angle_degrees"]),
            "backend": settings.get("backend", "leap"),
            "fdk_mode": settings.get("fdk_mode", "legacy"),
            "grid_policy": settings.get("grid_policy", "native"),
            "volume_bin": settings.get("volume_bin", 1),
            "detector_bin": settings.get("detector_bin", 1),
            "view_stride": settings.get("view_stride", 1),
            "projection_domain": geometry["projection_domain"],
            "mar_enabled": bool(geometry["mar_enabled"]),
            "bh_enabled": bool(geometry["bh_enabled"]),
            "volume_flip_xyz": geometry["volume_flip_xyz"],
            "volume_xy_transpose": bool(geometry["volume_xy_transpose"])}


def domain_differences(candidate: dict, trained: dict, *, tolerance: float = 0.01) -> dict:
    """Report field differences outside the 1% physical-calibration tolerance."""
    numeric = {"spacing_xyz_mm", "detector_pitch_uv_mm"}
    differences = {}
    for key in sorted(set(candidate) | set(trained)):
        a, b = candidate.get(key), trained.get(key)
        same = True
        if key not in candidate or key not in trained:
            same = False
        elif key in numeric:
            if len(a) != len(b) or not all(math.isclose(float(x), float(y), rel_tol=tolerance, abs_tol=1e-8)
                                          for x, y in zip(a, b)):
                same = False
        elif key == "scan_angle_degrees":
            if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-4):
                same = False
        elif a != b:
            same = False
        if not same:
            differences[key] = {"inference": a, "training": b}
    return differences


def domain_compatible(candidate: dict, trained: dict, *, tolerance: float = 0.01) -> bool:
    """Allow 1% numeric calibration rounding, never unvalidated resolution changes."""
    return bool(candidate and trained) and not domain_differences(candidate, trained, tolerance=tolerance)


def require_domain(candidate: dict, domains: list[dict]) -> None:
    if not any(domain_compatible(candidate, trained) for trained in domains):
        raise ValueError("Inference acquisition/voxel spacing is outside the checkpoint training domain; "
                         "use domain-specific training/validated resampling, or explicitly request "
                         "--allow-domain-shift for a reported research experiment after reconstruction validation")


def inference_domain_report(candidate: dict, domains: list[dict], *, allow_shift: bool = False) -> dict:
    """An explicit research override affects prior applicability, never operator gates."""
    shifted = not any(domain_compatible(candidate, trained) for trained in domains)
    if shifted and not allow_shift:
        require_domain(candidate, domains)
    return {"domain_shift": shifted, "domain_shift_override_requested": bool(allow_shift),
            "domain_comparisons": [{"training_domain_index": index,
                                    "differences": domain_differences(candidate, trained)}
                                   for index, trained in enumerate(domains)],
            "heldout_generalization_claim": "not established"}


@dataclass(frozen=True)
class ModelConfig:
    # Scale and offset MUST be specified in the training command/config.
    mu_scale: float
    mu_offset: float = 0.0
    patch: int = 32
    base: int = 32
    ch_mults: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    context: bool = True

    def __post_init__(self):
        object.__setattr__(self, "ch_mults", tuple(self.ch_mults))
        if not math.isfinite(self.mu_scale) or self.mu_scale <= 0:
            raise ValueError("mu_scale must be an explicitly calibrated positive number")
        if not math.isfinite(self.mu_offset):
            raise ValueError("mu_offset must be finite")
        if self.base < 8 or self.base % 8 or not self.ch_mults or min(self.ch_mults) < 1:
            raise ValueError("base must be a positive multiple of 8; ch_mults must be positive")
        factor = 2 ** (len(self.ch_mults) - 1)
        if self.patch < max(4, factor) or self.patch % factor or self.num_res_blocks < 1:
            raise ValueError("patch must fit the U-Net downsampling factor; blocks must be positive")

    def to_net(self, mu: torch.Tensor) -> torch.Tensor:
        return (mu - self.mu_offset) / self.mu_scale

    def from_net(self, net: torch.Tensor) -> torch.Tensor:
        return net * self.mu_scale + self.mu_offset

    def tangent_to_net(self, velocity_mu: torch.Tensor) -> torch.Tensor:
        return velocity_mu / self.mu_scale


def build_model(config: ModelConfig, device: str | torch.device = "cpu") -> UNet3D:
    return UNet3D(in_ch=5 if config.context else 1, out_ch=1, base=config.base,
                  ch_mults=config.ch_mults, num_res_blocks=config.num_res_blocks).to(device)


def validate_volume_shape(shape, config: ModelConfig) -> None:
    if len(shape) != 3 or any(int(n) < config.patch for n in shape):
        raise ValueError(f"Volume {tuple(shape)} must contain a full {config.patch}^3 training patch")


@torch.no_grad()
def prior_step(model, config: ModelConfig, volume_mu: torch.Tensor, t: float,
               dt: float, *, batch: int = 4) -> torch.Tensor:
    """Overlap/Hann blended Euler step, sharing exactly the training intensity map."""
    if not 0 <= t < 1 or not 0 < dt <= 1 - t + 1e-7 or batch < 1:
        raise ValueError("Invalid Euler time, step size, or patch batch")
    validate_volume_shape(volume_mu.shape, config)
    net = config.to_net(volume_mu)[None, None]
    extrapolation = predict_x1_patched(
        model, net, t, patch=config.patch, stride=max(1, config.patch // 2),
        batch=batch, context="global" if config.context else "none",
        n_offsets=1, blend="hann", amp=False, net_out="v")
    result = config.from_net(net + (dt / (1 - t)) * (extrapolation - net))[0, 0]
    if not torch.isfinite(result).all():
        raise FloatingPointError("The clinical prior produced non-finite attenuation values")
    return result


def save_checkpoint(path: str | Path, model, config: ModelConfig, *,
                    provenance: dict[str, Any], step: int, smoke_only: bool = False) -> None:
    """Create a new clinical artifact; never overwrite an existing run/checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": CHECKPOINT_FORMAT, "model_config": asdict(config),
               "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
               "step": int(step), "smoke_only": bool(smoke_only),
               "provenance": provenance}
    with path.open("xb") as stream:
        torch.save(payload, stream)


def load_checkpoint(path: str | Path, *, device="cpu", allow_smoke: bool = False):
    """Reject legacy weights and smoke weights before constructing a clinical model."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Expected a clinical_fm3d checkpoint; legacy/CQ500 weights are incompatible")
    if not isinstance(payload.get("smoke_only"), bool):
        raise ValueError("Checkpoint lacks its explicit smoke-only status")
    if payload["smoke_only"] and not allow_smoke:
        raise ValueError("A smoke-only checkpoint cannot be used for clinical inference")
    provenance = payload.get("provenance", {})
    if not payload["smoke_only"]:
        kind = provenance.get("bridge_source_kind", "offline_cache")
        if kind == "online_operator":
            source = provenance.get("online_source_provenance")
            try:
                encoded = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                source_valid = (isinstance(source, dict) and bool(source)
                                and hashlib.sha256(encoded).hexdigest() == provenance.get("online_source_sha256"))
            except (TypeError, ValueError):
                source_valid = False
        elif kind == "offline_cache":
            source_valid = bool(provenance.get("cache_sha256"))
        else:
            source_valid = False
        if (provenance.get("method") not in METHODS or not source_valid
                or not provenance.get("split_sha256") or not provenance.get("acquisition_domains")):
            raise ValueError("Clinical checkpoint is missing or has inconsistent bridge/split provenance")
    roi_metadata = any(isinstance(metadata, dict) and "prior_domain" in metadata
                       for metadata in provenance.get("cache_metadata", {}).values())
    if provenance.get("network_domain_kind") == "native_roi" or roi_metadata:
        from .data import file_sha256
        if provenance.get("roi_implementation_sha256") != file_sha256(Path(__file__).with_name("roi.py")):
            raise ValueError("ROI checkpoint preprocessing source differs from this inference implementation")
        domains = provenance.get("prior_domains")
        if (not isinstance(domains, list) or not domains
                or any(not isinstance(domain, dict)
                       or domain.get("format") != "clinical_fm3d.prior-domain.v1"
                       for domain in domains)):
            raise ValueError("ROI checkpoint is missing its separate native prior-domain contract")
        if any(metadata.get("prior_domain") not in domains
               for metadata in provenance.get("cache_metadata", {}).values()
               if isinstance(metadata, dict)):
            raise ValueError("ROI checkpoint cache metadata disagrees with its prior domains")
    config = ModelConfig(**payload["model_config"])
    model = build_model(config, device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, config, payload
