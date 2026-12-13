"""Torch implementation of the source-verified native linear detector filter.

This is preprocessing above the existing Joseph/VD operators, not another forward
or backprojector. Its independent NumPy oracle is ``clinical.native_reference``.
All input acquisition views remain available for the opposite-view completion.
"""
from __future__ import annotations

import numpy as np
import torch

from .native_reference import _row_sampling, source_ramp_spectrum


class NativeFilterEngine:
    def __init__(self, cfg, device="cpu", view_chunk=4):
        self.cfg = cfg
        self.device = torch.device(device)
        self.view_chunk = max(1, int(view_chunk))
        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(x, device=self.device, dtype=dtype)
        self.spectrum = tensor(source_ramp_spectrum(cfg.fft_length, cfg.iso_pitch,
                                                    cfg.cutoff, cfg.smooth), torch.complex64)
        rows = np.arange(cfg.nv, dtype=np.float64)[:, None]
        def cone_weight(columns):
            u = (columns + .5 - cfg.center_u_ext) * cfg.du
            v = (rows + .5 - cfg.center_v) * cfg.dv
            return cfg.sdd / np.sqrt(u*u + v*v + cfg.sdd**2)
        ii = np.arange(cfg.opposite_length, dtype=np.float64)
        mirror = (cfg.old_nu + cfg.old_ext) / 2 - 1 - ii
        columns = np.arange(cfg.nu_ext, dtype=np.float64)
        self.rows = torch.arange(cfg.nv, device=self.device)[None, :, None]
        def sampling(coordinates):
            low, high, fraction, taper = _row_sampling(coordinates, cfg)
            return (tensor(low, torch.long), tensor(high, torch.long),
                    tensor(fraction), tensor(taper * cone_weight(coordinates)))
        self.opposite_sampling = sampling(mirror)
        self.normal_sampling = sampling(columns)
        beta = np.arctan(-(ii - cfg.nu / 2 - cfg.opposition_shift + .5) / (cfg.sdd / 2))
        angles = (np.arange(cfg.views)[:, None] * (2*np.pi/cfg.views) + np.pi + 2*beta) / (2*np.pi/cfg.views)
        low = np.floor(angles).astype(np.int64)
        self.opposite_view_low = tensor(low % cfg.views, torch.long)
        self.opposite_view_high = tensor((low + 1) % cfg.views, torch.long)
        self.opposite_view_fraction = tensor(angles - low)
        if cfg.seam_length:
            seam = np.arange(cfg.opposite_length - cfg.seam_length, cfg.opposite_length)
            self.seam_indices = tensor(seam, torch.long)
            self.seam_blend = tensor(np.sin(np.pi * (seam + .5 - cfg.opposite_length + cfg.seam_length) / (2 * cfg.seam_length)))
        weights = np.full(cfg.nu_ext, 2.)
        active = columns < 2 * cfg.center_u
        weights[active] = 2 * np.sin((columns[active]+.5) / (2*cfg.center_u) * np.pi/2)**2
        self.redundancy = tensor(weights)

    def filter(self, projections):
        """[views,nv,nu] -> [views,nv,nu_ext], preserving linearity/autograd."""
        return torch.cat([block for _, _, block in self.iter_chunks(projections)], dim=0)

    def iter_chunks(self, projections):
        """Yield (start, stop, filtered views), retaining all opposite input views.

        The clinical FDK consumes these chunks immediately instead of allocating
        both a complete filtered stack and a complete rectified stack.
        """
        cfg = self.cfg
        if tuple(projections.shape) != (cfg.views, cfg.nv, cfg.nu):
            raise ValueError("source-native filtering requires the full acquired projection grid")
        y = projections.to(device=self.device, dtype=torch.float32)
        if not torch.isfinite(y).all():
            raise ValueError("nonfinite source-native projection input")
        ol, oh, of, ow = self.opposite_sampling
        nl, nh, nf, nw = self.normal_sampling
        for start in range(0, cfg.views, self.view_chunk):
            stop = min(start + self.view_chunk, cfg.views)
            va, vb = self.opposite_view_low[start:stop], self.opposite_view_high[start:stop]
            av = self.opposite_view_fraction[start:stop, None]
            a = (1-of) * y[va[:, None], self.rows, ol[None, None]] + of * y[va[:, None], self.rows, oh[None, None]]
            b = (1-of) * y[vb[:, None], self.rows, ol[None, None]] + of * y[vb[:, None], self.rows, oh[None, None]]
            opposite = ((1-av)*a + av*b) * ow
            normal = ((1-nf)*y[start:stop, :, nl] + nf*y[start:stop, :, nh]) * nw
            if cfg.seam_length:
                delta = normal[..., 0] - opposite[..., -1]
                # Out-of-place addition keeps the operation differentiable for
                # explicit data-gradient diagnostics as well as no_grad bridges.
                correction = torch.zeros_like(opposite)
                correction[..., self.seam_indices] = delta[..., None] * self.seam_blend
                opposite = opposite + correction
            buffer = torch.nn.functional.pad(torch.cat([opposite, normal], dim=-1),
                                               (0, cfg.fft_length - cfg.opposite_length - cfg.nu_ext))
            filtered = torch.fft.irfft(torch.fft.rfft(buffer, dim=-1) * self.spectrum,
                                       n=cfg.fft_length, dim=-1)
            block = filtered[..., cfg.opposite_length:cfg.opposite_length + cfg.nu_ext] * self.redundancy
            if not torch.isfinite(block).all():
                raise RuntimeError("nonfinite source-native filter output")
            yield start, stop, block
