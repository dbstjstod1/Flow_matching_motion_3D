"""Fixed native-detector Wang redundancy weights for JRM data fidelity.

The acquired-column sin-squared taper is the one in NativeFilterEngine.
Here it weights squared *raw* projection residuals once; neither measured
projections nor predictions pass through the FDK filter. Mean normalization
over valid measured rays leaves the weighted-MSE scale comparable to uniform
MSE. Every objective still divides by its own masked sum of weights.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math

import numpy as np
import torch


def native_wang_columns(config, projection_shape, *, device="cpu", dtype=torch.float32):
    """Source-native positive-offset half-fan taper on acquired columns only."""
    shape = tuple(projection_shape)
    expected = (config.views, config.nv, config.nu)
    if len(shape) != 3 or shape != expected or any(int(n) != n or n <= 0 for n in shape):
        raise ValueError("Wang weighting requires the complete native acquired [views, rows, columns] grid")
    center = float(config.center_u)
    if not math.isfinite(center) or not 0 < 2 * center < config.nu:
        raise ValueError("Wang weighting requires the verified positive-offset native half-fan geometry")
    if not dtype.is_floating_point:
        raise ValueError("Projection weights require floating-point arithmetic")
    # Same float64 construction/float32 cast as NativeFilterEngine. Do not
    # include its extrapolated columns, cone weight, ramp filter, or BP weight.
    u = np.arange(config.nu, dtype=np.float64)
    weights = np.full(config.nu, 2.)
    active = u < 2 * center
    weights[active] = 2 * np.sin((u[active] + .5) / (2 * center) * np.pi / 2)**2
    return torch.as_tensor(weights, device=device, dtype=dtype)


def weighted_ray_sum(mask, column_weights=None):
    """Masked denominator without allocating a full weighted detector stack."""
    if mask.ndim != 3:
        raise ValueError("Projection mask must have [views, rows, columns] dimensions")
    if column_weights is None:
        result = mask.sum()
    else:
        if column_weights.ndim != 1 or column_weights.shape[0] != mask.shape[-1]:
            raise ValueError("Column weights must match the native acquired detector width")
        if column_weights.requires_grad or not torch.isfinite(column_weights).all() or (column_weights < 0).any():
            raise ValueError("Projection weights must be fixed, finite and nonnegative")
        if column_weights.device != mask.device:
            raise ValueError("Projection weights and mask must share a device")
        counts = mask.sum((0, 1), dtype=torch.float64)
        result = (counts * column_weights.double()).sum().to(column_weights.dtype)
    if not torch.isfinite(result) or result <= 0:
        raise ValueError("No positive weighted measured-ray support")
    return result


def _payload_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def make_data_weights(mask, mode="uniform", native_config=None):
    """Return fixed column weights (None for exact uniform compatibility) and metadata."""
    if mode not in ("uniform", "wang"):
        raise ValueError("Unknown JRM data weighting mode")
    valid_count = weighted_ray_sum(mask)
    if mode == "uniform":
        return None, dict(mode=mode, definition="sum(mask * residual^2) / sum(mask)",
                          measured_shape=list(mask.shape), valid_ray_count=float(valid_count))
    if native_config is None:
        raise ValueError("Wang weighting requires verified native filter geometry")
    dtype = mask.dtype if mask.is_floating_point() else torch.float32
    raw = native_wang_columns(native_config, mask.shape, device=mask.device, dtype=dtype)
    counts = mask.sum((0, 1), dtype=torch.float64)
    mean = (counts * raw.double()).sum() / counts.sum()
    if not torch.isfinite(mean) or mean <= 0:
        raise ValueError("No positive native redundancy weight on valid rays")
    columns = (raw / mean.to(dtype)).detach()
    weighted_count = weighted_ray_sum(mask, columns)
    details = dict(mode=mode, definition="sum(mask * w(u) * residual^2) / sum(mask * w(u))",
        source="clinical/native_filter.py: NativeFilterEngine.redundancy, acquired columns only",
        native_config=asdict(native_config), measured_shape=list(mask.shape),
        column_formula="2*sin^2((u+0.5)/(2*center_u)*pi/2) for u<2*center_u; 2 otherwise",
        normalization="Fixed mean over all valid measured rays; each objective uses its own masked weight sum",
        application="One factor on squared raw residuals; no target/prediction filtering; prior penalty unchanged",
        valid_ray_count=float(valid_count), raw_mean_valid=float(mean),
        normalized_mean_valid=float(weighted_count.double()/counts.sum()),
        raw_column_range=[float(raw.min()), float(raw.max())],
        normalized_column_range=[float(columns.min()), float(columns.max())],
        raw_columns_sha256=_payload_hash(raw), normalized_columns_sha256=_payload_hash(columns))
    return columns, details
