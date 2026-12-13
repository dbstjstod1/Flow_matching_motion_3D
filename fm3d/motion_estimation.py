"""6-DoF rigid motion estimation by differentiating the cone-beam forward model.

    theta_hat = argmin_theta  L( A(x; P_nom @ T(theta)),  y_measured )

`x` is the current image estimate (which, inside the posterior loop, is itself still improving),
`y` is the measured cone-beam data, and the gradient flows analytically through the projector's
recovery of the rays from P. See `rigid_motion.py` for how theta enters P.

Estimators share ONE CONTRACT, so the posterior loop can swap them by name:

    est.refine_global(image, y_meas, iters, prox_anchor=None, prox_lam=0.0) -> float   # last loss
    est.current_params() -> (V, 6)
    est.render_sinogram(image) -> (V, nv, nu)

They differ only in how theta is parameterized, i.e. in what stops the fit from putting an
independent rigid pose on every view:

    direct   raw (V,6), Adam. No structure at all -- the baseline, and the thing the other two
             have to beat. Its parameters and Adam moments PERSIST across calls, which is what
             gives warm-start continuity down the posterior loop's ODE.
    direct_bounded
             independent (V,6) latent poses with the same output bounds as `net`, Adam,
             and no explicit smoothness penalty; the controlled view-sharing ablation.
    basis    theta = B @ c with B a cubic B-spline basis over the view axis. Band limit is
             explicit (n_ctrl control points) and the waveform is not assumed -- unlike a Fourier
             basis, which on a sinusoidal simulation is handed the answer and scores beautifully
             for the wrong reason.
    net      MotionNet6DoF, the AI_Geocal architecture, at the deployed FULLBAND settings
             (stock NGP 16/16/1.5, lr 3e-3; the 2D-era band-limited "hashbl" preset was removed
             2026-08-07 -- bandwidth and lr are ONE knob, see motion_net.py).

NOTE ON THE PROJECTOR. Motion estimation needs d(loss)/dP. The forward is LEAP's modular-beam
projector, PINNED to its Joseph kernel (`leap_projector._model` -> `set_forceJosephModular`;
no backend switch and no kernel switch), and the geometry gradient is the EXACT gradient of it
(`triton_leap_grad.leap_grad_P`). Because Joseph is bilinear in continuous coordinates the
exact gradient is also the loss TREND -- the pin removed the SF lattice ripple that used to
force a surrogate. Gated by `scripts/gate_leap_projector.py` (FD of the LEAP loss itself) and
`gate_geometry` G4a.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .filters import DEFAULT_RAMP_WINDOW, ramp_filter
from .motion_net import MotionNet6DoF, motion6_to_params
from .projector_3d import forward_project_3d_batched
from .rigid_motion import params_to_Pmot, zero_radial_gauge


# ======================================================================================
# projection-domain data terms
# ======================================================================================

def lncc_loss(pred: torch.Tensor, y: torch.Tensor, win: int = 9, eps: float = 1e-5):
    """1 - mean local NCC over a win x win window on each (nv, nu) projection. (V,nv,nu).

    This is AI_Geocal's objective (it uses MONAI's LocalNormalizedCrossCorrelationLoss with a
    31x31 rectangular kernel, 2D, on each projection). Reimplemented with avg_pool2d so there is
    no MONAI dependency and the window size is a plain argument.

    WHY IT IS THE RIGHT DATA TERM HERE and plain L2 is not: inside the posterior loop the image
    estimate `x` is still converging, so `A(x)` and `y` differ by an intensity/scale mismatch
    that has nothing to do with geometry. L2 charges that mismatch to the motion parameters. LNCC
    normalizes by a LOCAL mean and variance, so it is blind to any local affine intensity change
    and only sees misalignment -- which is exactly the quantity being estimated.

    `l2si` (below) is the cheap version of the same idea: invariant to a single GLOBAL scale.
    LNCC is invariant to a local one, which is stronger and costs a few pooled convolutions.
    """
    p, t = pred[:, None], y[:, None]                                  # (V,1,nv,nu)
    k, pad = win, win // 2
    mu_p = F.avg_pool2d(p, k, 1, pad, count_include_pad=False)
    mu_t = F.avg_pool2d(t, k, 1, pad, count_include_pad=False)
    pp = F.avg_pool2d(p * p, k, 1, pad, count_include_pad=False) - mu_p * mu_p
    tt = F.avg_pool2d(t * t, k, 1, pad, count_include_pad=False) - mu_t * mu_t
    pt = F.avg_pool2d(p * t, k, 1, pad, count_include_pad=False) - mu_p * mu_t
    ncc = pt / torch.sqrt(pp.clamp_min(0) * tt.clamp_min(0) + eps)
    return 1.0 - ncc.mean()


def sinogram_data_loss(pred: torch.Tensor, y: torch.Tensor, kind: str = "l2si", *,
                       lncc_win: int = 9, du: float = 1.0) -> torch.Tensor:
    """Data term between a rendered and a measured cone-beam sinogram, both (V, nv, nu).

    Plain MSE conflates GEOMETRIC MISALIGNMENT with the MASS/scale mismatch of an image estimate
    that is still evolving. Every other option here removes one class of that nuisance:

      l2si   scale-invariant L2: c = <p,y>/<p,p>, then ||c*p - y||^2. Invariant to one global
             multiplicative factor. THE 2D PROJECT'S WORKING DEFAULT, and the cheapest fix.
      lncc   local NCC (see above). AI_Geocal's choice. Invariant to a LOCAL affine.
      ncc    global NCC: invariant to a global affine a*p + b (broader than l2si, weaker
             than lncc).
      ramp   L2 after ramp-filtering along u: deletes the low-frequency band where brightness
             drift lives (measured in 2D: the drift is ~99% low-frequency).
      l1     robust to outlier rays.
      l2     plain MSE. Kept only as the baseline it is.
    """
    if kind in ("l2", "mse", "rmse"):
        return ((pred - y) ** 2).mean()
    if kind == "l2si":
        c = (pred * y).sum() / (pred * pred).sum().clamp_min(1e-12)
        return ((c * pred - y) ** 2).mean()
    if kind == "lncc":
        return lncc_loss(pred, y, win=lncc_win)
    if kind == "ncc":
        p = pred - pred.mean()
        t = y - y.mean()
        return 1.0 - (p * t).sum() / (p.norm() * t.norm()).clamp_min(1e-12)
    if kind == "ramp":
        V, nv, nu = pred.shape
        # same window the FDK uses (filters.DEFAULT_RAMP_WINDOW), so the band this loss weights
        # is the band the reconstruction actually keeps -- one source of truth, no drift.
        fp = ramp_filter(pred.reshape(V * nv, nu), du,
                         window=DEFAULT_RAMP_WINDOW).reshape(V, nv, nu)
        fy = ramp_filter(y.reshape(V * nv, nu), du,
                         window=DEFAULT_RAMP_WINDOW).reshape(V, nv, nu)
        return ((fp - fy) ** 2).mean()
    if kind == "l1":
        return (pred - y).abs().mean()
    raise ValueError(f"unknown sinogram loss '{kind}'")


def bspline_basis(V: int, n_ctrl: int, device, degree: int = 3) -> torch.Tensor:
    """(V, n_ctrl) uniform cubic B-spline design matrix over the view axis.

    theta = B @ c limits the trajectory's bandwidth to n_ctrl without assuming its SHAPE -- the
    guardrail against the Fourier basis, which reconstructs a sinusoidal simulation perfectly
    because the simulation is a sinusoid, and would not survive a cough.
    """
    s = torch.linspace(0, 1, V, device=device)
    t = torch.linspace(0, 1, n_ctrl - degree + 1, device=device)
    dt = t[1] - t[0]
    knots = torch.cat([t[:1] - dt * torch.arange(degree, 0, -1, device=device), t,
                       t[-1:] + dt * torch.arange(1, degree + 1, device=device)])

    def basis(i, k, x):
        if k == 0:
            return ((x >= knots[i]) & (x < knots[i + 1])).float()
        a = torch.zeros_like(x)
        if knots[i + k] > knots[i]:
            a = (x - knots[i]) / (knots[i + k] - knots[i]) * basis(i, k - 1, x)
        b = torch.zeros_like(x)
        if knots[i + k + 1] > knots[i + 1]:
            b = (knots[i + k + 1] - x) / (knots[i + k + 1] - knots[i + 1]) * basis(i + 1, k - 1, x)
        return a + b

    B = torch.stack([basis(i, degree, s) for i in range(n_ctrl)], dim=-1)
    B[-1] = B[-2]                                    # close the right end (x == 1 falls outside)
    return B / B.sum(-1, keepdim=True).clamp_min(1e-8)


# ======================================================================================
# estimators
# ======================================================================================

class _BaseEstimator:
    def __init__(self, cfg, P_nom, u_coords, v_coords, device, *, dx=1.0, dy=1.0, dz=1.0,
                 loss="l2si", lncc_win=9,
                 smooth_w=1e-2, views_per_iter: int | None = None, opt="adam",
                 decay: float = 1.0, decay_reset: str = "call", view_seed: int | None = 0,
                 epoch_sampler: bool = False, fused_l2: bool = False, cuda_graph: bool = False):
        self.cfg, self.P_nom = cfg, P_nom
        # 2026-12-11 (user: accelerate without changing accuracy). True = on the fused path, record
        # one iteration's forward + backward as a CUDA graph per estimator grid and replay it; the
        # view indices go through a fixed buffer and Adam still steps eagerly. Same kernels in the
        # same order -- it removes the ~300 kernel launches per iteration that left the GPU idle half
        # the time on the 1/2 grid. Gate: data/accel_state_guiding_20261211/gate_est_graph.py.
        self.cuda_graph = bool(cuda_graph)
        self._graphs = {}
        # 2026-12-11 (user: accelerate without changing results). True = the plain-L2 data term
        # and its geometry gradient come from ONE march of the pinned Joseph model
        # (`triton_leap_grad.JosephL2Loss`) on a volume layout staged once per refine_global
        # call, instead of LEAP's texture forward + a second march for d/dP. Same loss, same
        # gradient formula; the forward VALUE is the Triton transcription's (~1e-4 from the
        # texture unit). Gate: scripts/gate_fused_estimator_l2.py. False (default) = every
        # earlier run's path.
        self.fused_l2 = bool(fused_l2)
        self._det_cache = None
        # 2026-12-09 (user: unify CQ500 with the clinical loop). True = full-pass view sampler:
        # one random permutation of all views is consumed `views_per_iter` at a time, so every
        # view is visited once per pass; the tail of a pass is completed from the next
        # permutation. The pass position PERSISTS across refine_global calls. False (default) =
        # an independent random subset per iteration, as in every run before this date.
        self.epoch_sampler, self._pass_perm, self._pass_pos = bool(epoch_sampler), None, 0
        self.u, self.v = u_coords, v_coords
        self.device = device
        self.dx, self.dy, self.dz = dx, dy, dz
        self.loss_kind, self.lncc_win = loss, lncc_win
        self.smooth_w = smooth_w
        # Stochastic view subsampling. A cone-beam view is nv*nu rays -- ~200x a fan-beam view --
        # so unlike the 2D project we cannot afford every view on every inner iteration. None =
        # all views (correct, slow); an int = that many random views per iteration (an unbiased
        # estimate of the same gradient, and what makes PER~10 inner iters affordable).
        self.views_per_iter = views_per_iter
        self.V = cfg.n_views
        # (`n_samples` / `view_chunk` / `row_chunk` / `fp16_vol` / `backend` all lived here and
        # were all ray-march knobs. The operator is LEAP's now -- it has no ray samples, does
        # its own chunking, and there is nothing to select. Removed 2026-07-29. The forward
        # VALUE is LEAP's (Joseph, pinned); the d/dP this class optimizes through is that
        # kernel's exact gradient, wired in `leap_projector.LEAPProject`.)
        # OPTIMIZER. "adam" is ours; "gd" is Thies' (plain gradient descent, step size s0 with an
        # exponential decay t per iteration, TMI 2025 II-C). Subclasses build the optimizer, so
        # they read these.
        self.opt_kind, self.decay, self.decay_reset = opt, decay, decay_reset
        self._it = 0                       # iterations since the last decay reset
        # REPRODUCIBILITY. The random view subset used to be drawn from the global CUDA RNG, which
        # made two identically-configured runs diverge (measured: rot traces differing 15-20%
        # relative, e.g. 2.33/0.47/0.36/0.29 vs 2.47/0.55/0.42/0.34 at steps 0/5/10/15). That is
        # larger than several of the differences this project ranks configs by. A dedicated seeded
        # generator makes the view schedule identical across runs; what remains is the
        # atomic-add ordering in the gradient kernel's backward, which is far smaller.
        self._vgen = None
        if view_seed is not None:
            self._vgen = torch.Generator(device=device)
            self._vgen.manual_seed(int(view_seed))

    def _make_opt(self, params, lr):
        if self.opt_kind == "gd":
            return torch.optim.SGD(params, lr=lr)
        if self.opt_kind == "adam":
            return torch.optim.Adam(params, lr=lr)
        raise ValueError(f"unknown optimizer '{self.opt_kind}' (adam | gd)")

    # -- subclasses provide these ------------------------------------------------------
    def _theta(self) -> torch.Tensor:               # (V, 6), differentiable
        raise NotImplementedError

    def _opt(self) -> torch.optim.Optimizer:
        """The optimizer PERSISTS across refine_global calls, and that is deliberate: down the
        posterior loop's ODE each call warm-starts from the last one's theta AND its Adam moments,
        so the trajectory is continuous instead of being re-fitted from scratch 30 times."""
        return self._optim

    # -- shared ------------------------------------------------------------------------
    def _project(self, image, theta, views=None):
        P_nom = self.P_nom if views is None else self.P_nom[views]
        th = theta if views is None else theta[views]
        P = params_to_Pmot(th, P_nom)
        return forward_project_3d_batched(
            image[None, None], P[None], self.u, self.v,
            dx=self.dx, dy=self.dy, dz=self.dz)[0]

    def _next_views(self):
        n = self.views_per_iter
        if not self.epoch_sampler:
            return torch.randperm(self.V, device=self.device, generator=self._vgen)[:n]
        if self._pass_perm is None:
            self._pass_perm = torch.randperm(self.V, device=self.device, generator=self._vgen)
            self._pass_pos = 0
        v = self._pass_perm[self._pass_pos:self._pass_pos + n]
        self._pass_pos += n
        if len(v) < n:
            self._pass_perm = torch.randperm(self.V, device=self.device, generator=self._vgen)
            self._pass_pos = n - len(v)
            v = torch.cat([v, self._pass_perm[:self._pass_pos]])
        return v

    def _smooth(self, theta):
        """2nd-difference penalty on the trajectory. Zero for `basis`/`net`, whose smoothness is
        structural -- but harmless there, and it keeps one code path."""
        if self.smooth_w <= 0:
            return theta.new_zeros(())
        d2 = theta[2:] - 2 * theta[1:-1] + theta[:-2]
        return self.smooth_w * (d2 ** 2).mean()

    def _detector(self):
        """(du, dv, u0, v_off) of the CURRENT grid, read off the device once per grid (the
        coordinates are re-pointed by the loop's grid switch, so the cache is keyed on them)."""
        key = (self.u.data_ptr(), self.v.data_ptr())
        if self._det_cache is None or self._det_cache[0] != key:
            from .leap_projector import _detector_params
            self._det_cache = (key, _detector_params(self.u, self.v))
        return self._det_cache[1]

    def _refine_fused(self, image, y_meas, iters, prox_anchor, prox_lam):
        from .triton_leap_grad import JosephL2Loss, stack_transposed
        if self.loss_kind not in ("l2", "mse"):
            raise ValueError(f"fused_l2 implements the plain L2 data term only, got '{self.loss_kind}'")
        opt = self._opt()
        du, dv, u0, v_off = self._detector()
        D, H, W = image.shape
        sv = stack_transposed(image.detach().to(torch.float32).contiguous())   # once per call
        y32 = y_meas if y_meas.dtype == torch.float32 else y_meas.to(torch.float32)
        last = None
        if self.decay != 1.0 and self.decay_reset == "call":
            self._it = 0
        if (self.cuda_graph and self.views_per_iter is not None and self.views_per_iter < self.V
                and (prox_anchor is None or prox_lam <= 0)):
            return self._refine_fused_graph(sv, y32, iters, D, H, W, du, dv, u0, v_off)
        for _ in range(iters):
            if self.decay != 1.0:
                for g in opt.param_groups:
                    g["lr"] = self.lr0 * (self.decay ** self._it)
                self._it += 1
            opt.zero_grad(set_to_none=True)
            theta = self._theta()
            if self.views_per_iter is None or self.views_per_iter >= self.V:
                th, Pn, yv = theta, self.P_nom, y32
            else:
                views = self._next_views()
                th, Pn, yv = theta[views], self.P_nom[views], y32[views]
            P = params_to_Pmot(th, Pn).to(torch.float32)
            loss = JosephL2Loss.apply(P, sv, yv.contiguous(), D, H, W, float(self.dx),
                                      float(self.dz), du, dv, u0, v_off)
            loss = loss + self._smooth(theta)
            if prox_anchor is not None and prox_lam > 0:
                loss = loss + prox_lam * ((theta - prox_anchor) ** 2).mean()
            loss.backward()
            opt.step()
            last = loss.detach()
        return float(last) if last is not None else float("nan")

    def _decay_lr(self, opt):
        if self.decay != 1.0:
            for g in opt.param_groups:
                g["lr"] = self.lr0 * (self.decay ** self._it)
            self._it += 1

    def _fused_loss_of_theta(self, theta, sv, y32, views, D, H, W, du, dv, u0, v_off):
        """Everything of one fused-L2 iteration downstream of theta (V, 6)."""
        from .triton_leap_grad import JosephL2Loss
        th, Pn, yv = theta[views], self.P_nom[views], y32[views]
        P = params_to_Pmot(th, Pn).to(torch.float32)
        loss = JosephL2Loss.apply(P, sv, yv.contiguous(), D, H, W, float(self.dx),
                                  float(self.dz), du, dv, u0, v_off)
        return loss + self._smooth(theta)

    def _fused_fwd_bwd(self, sv, y32, views, D, H, W, du, dv, u0, v_off):
        """One fused-L2 forward + backward, exactly the body of `_refine_fused`'s loop."""
        loss = self._fused_loss_of_theta(self._theta(), sv, y32, views, D, H, W, du, dv, u0, v_off)
        loss.backward()
        return loss.detach()

    def _refine_fused_graph(self, sv, y32, iters, D, H, W, du, dv, u0, v_off):
        """`_refine_fused` with the part downstream of theta replayed from a CUDA graph.

        theta = net(view index) runs eagerly (its hash encoding is tiny-cuda-nn, which records its
        own stream events and cannot be captured). The graph holds theta -> P(theta) -> fused loss
        -> d loss / d theta on a fixed theta buffer; the result is pushed through the net with
        theta.backward(d loss / d theta). That is the chain rule split in two, with the same kernels
        as `_fused_fwd_bwd`. Per estimator grid (the key) the first call runs 3 ordinary iterations
        on a side stream (CUDA's warm-up rule; they ARE iterations of the run, sampler and Adam
        included) and then records once; every later iteration = eager theta, copy theta and the
        sampler's views into the buffers, replay, eager backward through the net, eager Adam."""
        opt = self._opt()
        key = (tuple(sv.shape), y32.data_ptr(), tuple(y32.shape), float(self.dx))
        G = self._graphs.get(key)
        last = None
        if G is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            n_warm = min(3, iters)
            with torch.cuda.stream(s):
                for _ in range(n_warm):
                    self._decay_lr(opt)
                    opt.zero_grad(set_to_none=True)
                    views = self._next_views()
                    last = self._fused_fwd_bwd(sv, y32, views, D, H, W, du, dv, u0, v_off)
                    opt.step()
                th0 = self._theta().detach()
            torch.cuda.current_stream().wait_stream(s)
            iters -= n_warm
            st = {"sv": sv.clone(),
                  "views": torch.empty(self.views_per_iter, dtype=torch.long, device=sv.device),
                  "th": th0.clone().requires_grad_(True)}
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                loss = self._fused_loss_of_theta(st["th"], st["sv"], y32, st["views"],
                                                 D, H, W, du, dv, u0, v_off)
                loss.backward()
                st["loss"] = loss.detach()
            st["gth"] = st["th"].grad
            G = self._graphs[key] = (graph, st)
        else:
            G[1]["sv"].copy_(sv)
        graph, st = G
        for _ in range(iters):
            self._decay_lr(opt)
            opt.zero_grad(set_to_none=True)
            views = self._next_views()
            theta = self._theta()
            with torch.no_grad():
                st["th"].copy_(theta)
                st["views"].copy_(views)
            graph.replay()
            theta.backward(st["gth"])
            opt.step()
            last = st["loss"]
        return float(last) if last is not None else float("nan")

    def refine_global(self, image, y_meas, iters=30, *, prox_anchor=None, prox_lam=0.0) -> float:
        if self.fused_l2:
            return self._refine_fused(image, y_meas, iters, prox_anchor, prox_lam)
        opt = self._opt()
        last = None
        # Thies restarts his optimization (and therefore his step-size decay) from scratch; ours
        # warm-starts down the ODE. `decay_reset="call"` reproduces his within each refine_global,
        # "global" lets the step size keep shrinking across the whole run.
        if self.decay != 1.0 and self.decay_reset == "call":
            self._it = 0
        for _ in range(iters):
            if self.decay != 1.0:
                for g in opt.param_groups:
                    g["lr"] = self.lr0 * (self.decay ** self._it)
                self._it += 1
            opt.zero_grad(set_to_none=True)
            theta = self._theta()
            if self.views_per_iter is None or self.views_per_iter >= self.V:
                views = None
                pred, tgt = self._project(image, theta), y_meas
            else:
                views = self._next_views()
                pred, tgt = self._project(image, theta, views), y_meas[views]
            loss = sinogram_data_loss(pred, tgt, self.loss_kind,
                                      lncc_win=self.lncc_win, du=self.cfg.du)
            loss = loss + self._smooth(theta)
            if prox_anchor is not None and prox_lam > 0:
                loss = loss + prox_lam * ((theta - prox_anchor) ** 2).mean()
            loss.backward()
            opt.step()
            # keep the scalar ON DEVICE: float() here forces a host sync EVERY iteration
            # (~1 ms x PER=400 x 50 steps); only the final value is ever read.
            last = loss.detach()
        return float(last) if last is not None else float("nan")

    @torch.no_grad()
    def current_params(self) -> torch.Tensor:
        return self._theta().detach()

    @torch.no_grad()
    def render_sinogram(self, image) -> torch.Tensor:
        return self._project(image, self._theta())


class DirectMotionEstimator(_BaseEstimator):
    """Free per-view (V,6). No structure; the baseline the others must beat."""

    def __init__(self, *a, lr=0.3, **kw):
        super().__init__(*a, **kw)
        self.params = torch.zeros(self.V, 6, device=self.device, requires_grad=True)
        self.lr0 = lr
        self._optim = self._make_opt([self.params], lr)

    def _theta(self):
        return self.params


class BoundedDirectMotionEstimator(_BaseEstimator):
    """Six independent latent parameters per view, with the same output map as the net.

    This removes view sharing while retaining the hash MLP's zero initialization,
    translation/rotation bounds, Adam optimizer, and persistent optimization state.
    No explicit trajectory penalty is added. The legacy `direct` estimator retains
    its original physical-coordinate parameterization and defaults.
    """

    def __init__(self, *a, lr=3e-3, trans_max_mm=15.0, rot_max_deg=8.0,
                 smooth_w=0.0, **kw):
        if smooth_w != 0:
            raise ValueError("direct_bounded ablation requires smooth_w=0")
        super().__init__(*a, smooth_w=0.0, **kw)
        self.raw = torch.zeros(self.V, 6, device=self.device, requires_grad=True)
        self.trans_max_mm, self.rot_max_deg = trans_max_mm, rot_max_deg
        self.lr0 = lr
        self._optim = self._make_opt([self.raw], lr)

    def _theta(self):
        return motion6_to_params(self.raw, trans_max_mm=self.trans_max_mm,
                                 rot_max_deg=self.rot_max_deg)


class BasisMotionEstimator(_BaseEstimator):
    """theta = B @ c, cubic B-spline over the view axis. Explicit band limit, no assumed shape."""

    def __init__(self, *a, n_ctrl=20, lr=0.3, **kw):
        super().__init__(*a, **kw)
        self.B = bspline_basis(self.V, n_ctrl, self.device)          # (V, n_ctrl)
        self.c = torch.zeros(n_ctrl, 6, device=self.device, requires_grad=True)
        self.lr0 = lr
        self._optim = self._make_opt([self.c], lr)
        self.smooth_w = 0.0            # the basis IS the smoothness prior; do not charge twice

    def _theta(self):
        return self.B @ self.c


class NetMotionEstimator(_BaseEstimator):
    """MotionNet6DoF (AI_Geocal's architecture, band-limited settings). Deployed default in 2D."""

    def __init__(self, *a, lr=3e-3, enc="hash", n_levels=16, base_resolution=16,
                 per_level_scale=1.5, fourier_m=8, trans_max_mm=15.0, rot_max_deg=8.0,
                 zero_radial=False, **kw):
        super().__init__(*a, **kw)
        # Optional: keep every trajectory on the zero-mean-radial slice of the cone-beam scale
        # gauge (rigid_motion.zero_radial_gauge). Off by default -- the 50-step loop is unchanged.
        self._centres = None
        if zero_radial:
            from .geometry_3d import source_positions
            self._centres = source_positions(self.P_nom.double()).to(self.P_nom.dtype)
        self.net = MotionNet6DoF(
            self.V, enc=enc, n_levels=n_levels, base_resolution=base_resolution,
            per_level_scale=per_level_scale, fourier_m=fourier_m,
            trans_max_mm=trans_max_mm, rot_max_deg=rot_max_deg).to(self.device)
        self.lr0 = lr
        self._optim = self._make_opt(self.net.parameters(), lr)
        self.smooth_w = 0.0            # bandwidth is structural; see motion_net.py

    def _theta(self):
        theta = self.net.all_params(device=self.device)
        return theta if self._centres is None else zero_radial_gauge(theta, self._centres)


def make_estimator(name: str, cfg, P_nom, u, v, device, **kw) -> _BaseEstimator:
    n = name.lower()
    if n == "direct":
        return DirectMotionEstimator(cfg, P_nom, u, v, device, **kw)
    if n == "direct_bounded":
        return BoundedDirectMotionEstimator(cfg, P_nom, u, v, device, **kw)
    if n == "basis":
        return BasisMotionEstimator(cfg, P_nom, u, v, device, **kw)
    if n in ("net", "mlp"):
        return NetMotionEstimator(cfg, P_nom, u, v, device, **kw)
    raise ValueError(f"unknown estimator '{name}' (direct|direct_bounded|basis|net)")
