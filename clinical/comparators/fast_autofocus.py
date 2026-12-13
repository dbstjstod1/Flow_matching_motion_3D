"""Inference core of the clinical fine-tuned learned autofocus, accelerated (2026-12-01).

Method (unchanged from `clinical.comparators.autofocus.infer`): a frozen 3D U-Net predicts a
VIF* quality map from the source-native FDK on the 0.78 mm estimation grid; its spatial mean is
minimised by plain gradient descent over a 30-node Akima rigid-motion model, 100 iterations,
step 10 * 0.97^n. Only the plumbing differs: `FastNativeFDK` and `FastSplineMotion`.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.thies.qmnet import QualityMetricUNet3D, THIES_F_MAPS
from .fast_motion import FastSplineMotion
from .fast_native_fdk import FastNativeFDK

CHECKPOINT_SCHEMA = "clinical_comparators.autofocus.v1"
# Fixed, sample-independent intensity window of the quality network (bench/thies/recon.py):
# -1200 .. +1500 HU at mu_water = 0.02 / mm.
MU_WATER = 0.02
MU_LO = (-1200.0 / 1000.0 + 1.0) * MU_WATER
MU_HI = (1500.0 / 1000.0 + 1.0) * MU_WATER


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_network(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Quality checkpoint must contain model state")
    if checkpoint.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Expected the clinical fine-tuned autofocus checkpoint")
    net = QualityMetricUNet3D(checkpoint.get("f_maps") or THIES_F_MAPS,
                             norm=checkpoint.get("norm", "none")).to(device)
    net.load_state_dict(checkpoint["model"], strict=True)
    net.freeze()
    return net, checkpoint


def quality_input(volume_mu: torch.Tensor, *, size: int = 128) -> torch.Tensor:
    """Network-grid mu -> network input: area average to size^3, fixed affine window."""
    if volume_mu.ndim != 3 or any(n < size for n in volume_mu.shape):
        raise ValueError("Expected a 3D volume at least as large as the estimation grid")
    v = volume_mu[None, None].float()
    if tuple(v.shape[-3:]) != (size,) * 3:
        v = F.interpolate(v, size=(size,) * 3, mode="area")
    return (v - MU_LO) / (MU_HI - MU_LO)


def score_volume(net, checkpoint, network_volume) -> float:
    with torch.no_grad():
        size = checkpoint["configuration"]["est_size"]
        return float(net.score(quality_input(network_volume, size=size)).mean())


def estimate_motion(net, checkpoint, op, y, to_network, *, iterations=100, step_size=10.0,
                    decay=0.97, est_nodes=30, progress=None):
    """Returns (theta (views,6) mm/rad, trace, seconds, fdk). `fdk` stays open for reuse."""
    if iterations < 1 or step_size <= 0 or not 0 < decay <= 1 or est_nodes < 5:
        raise ValueError("Invalid autofocus inference schedule")
    size = checkpoint["configuration"]["est_size"]
    fdk = FastNativeFDK(op, y)
    motion = FastSplineMotion(op.n_views, n_nodes=est_nodes, device=op.device)
    trace = []
    torch.cuda.synchronize(op.device)
    started = time.monotonic()
    for step in range(iterations):
        volume = fdk(motion.Pmot(op.P_nom))
        score = net.score(quality_input(to_network(volume), size=size)).mean()
        if not torch.isfinite(score):
            raise FloatingPointError(f"Non-finite autofocus score at iteration {step}")
        score.backward()
        if motion.x.grad is None or not torch.isfinite(motion.x.grad).all():
            raise FloatingPointError(f"Missing/non-finite pose gradient at iteration {step}")
        before = motion.x.detach().clone()
        current = step_size * decay ** step
        gradient_norm = motion.gd_step(current)
        if not torch.isfinite(motion.x).all():
            raise FloatingPointError(f"Non-finite pose at iteration {step}")
        row = {"iteration": step, "objective_before_update": float(score.detach()),
               "step_size": current, "gradient_norm": gradient_norm,
               "max_node_update_mm_or_deg": float((motion.x.detach() - before).abs().max()),
               "elapsed_seconds": time.monotonic() - started}
        trace.append(row)
        if progress is not None:
            progress(row)
        del volume, score, before
    theta = motion.theta().detach()
    torch.cuda.synchronize(op.device)
    return theta, trace, time.monotonic() - started, fdk
