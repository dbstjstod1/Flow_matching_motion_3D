"""Batched Akima motion model: the vendored interpolator's arithmetic for all 6 DoF at once.

`bench.thies.motion.ThiesSplineMotion` calls the vendored 1-D Akima six times per evaluation,
and each call re-derives the view->segment table with a Python loop over the nodes (~170 tiny
GPU ops forward, the same again backward). Here the table is built once and the six channels
share every tensor op. The formulas are the vendored `interpolate_akima_spline` line by line;
its in-place `b[id] = ...` becomes an elementwise `where` with a guarded denominator so that
the untaken branch cannot inject NaN gradients at the x = 0 start.
"""
from __future__ import annotations

import math

import torch

from fm3d.rigid_motion import params_to_Pmot


class FastSplineMotion:
    """Drop-in for `ThiesSplineMotion`: x (n_nodes, 6) = (mm, mm, mm, deg, deg, deg)."""

    def __init__(self, n_views: int, *, n_nodes: int = 30, device="cuda",
                 dtype: torch.dtype = torch.float32):
        if n_nodes < 5:
            raise ValueError("Akima needs >= 5 nodes")
        self.n_views, self.n_nodes = int(n_views), int(n_nodes)
        self.x = torch.zeros(self.n_nodes, 6, device=device, dtype=dtype, requires_grad=True)
        tn = torch.linspace(0.0, n_views - 1, n_nodes, device=device, dtype=dtype)
        pts = torch.arange(n_views, device=device)
        piece = torch.zeros_like(pts)
        for i in range(n_nodes - 1):
            piece[torch.where(pts >= tn[i])] = i
        self._dx = torch.diff(tn)[:, None]
        self._piece = piece
        self._t = (pts - tn[piece])[:, None]

    def theta(self) -> torch.Tensor:
        y, n = self.x, self.n_nodes
        dx = self._dx
        m = torch.diff(y, dim=0) / dx
        mm = 2 * m[0:1] - m[1:2]
        mmm = 2 * mm - m[0:1]
        mp = 2 * m[n - 2:n - 1] - m[n - 3:n - 2]
        mpp = 2 * mp - m[n - 2:n - 1]
        m1 = torch.cat((mmm, mm, m, mp, mpp))
        dm = torch.abs(torch.diff(m1, dim=0))
        f1, f2 = dm[2:n + 2], dm[0:n]
        f12 = f1 + f2
        use = f12 > 1e-8 * f12.amax(dim=0, keepdim=True)
        safe = torch.where(use, f12, torch.ones_like(f12))
        b = torch.where(use, (f1 * m1[1:n + 1] + f2 * m1[2:n + 2]) / safe, m1[1:n + 1])
        c = (3 * m - 2 * b[0:n - 1] - b[1:n]) / dx
        d = (b[0:n - 1] + b[1:n] - 2 * m) / torch.square(dx)
        p, t = self._piece, self._t
        th = y[p] + b[p] * t + c[p] * torch.pow(t, 2) + d[p] * torch.pow(t, 3)
        return torch.cat([th[:, :3], th[:, 3:] * (math.pi / 180.0)], dim=-1)

    def Pmot(self, P_nom: torch.Tensor) -> torch.Tensor:
        return params_to_Pmot(self.theta(), P_nom)

    @torch.no_grad()
    def gd_step(self, step_size: float) -> float:
        if self.x.grad is None:
            raise RuntimeError("no gradient on x -- did you call .backward()?")
        g = self.x.grad
        norm = float(g.norm())
        self.x -= step_size * g
        self.x.grad = None
        return norm
