"""Gate + timing for the fused estimator L2 path (2026-12-11, motion_estimation._refine_fused).

On the confirmed CQ500 case p00 (test split, seed 1000, 10 mm / 10 deg p2p Akima) and a real loop
state (x_t and theta of a stored snapshot), for both estimator grids (1/2 and 1/1), on one fixed
40-view subset:

  G1  forward VALUE: Triton transcription vs LEAP texture, relative to the projection and to the
      residual (this is the only numerical change of the fused path)
  G2  loss and d loss / d theta, fused vs the deployed path (LEAP value + MODE-2 gradient)
  G3  the same with the deployed gradient fed the TRITON value: isolates the formula (rounding only)
  G4  deployed path vs itself (MODE-2 fp64 atomics): the gradient noise floor that already exists
  T   time per estimator iteration (refine_global, identical estimator init), deployed vs fused, and
      the theta difference after the same iterations

Run:  CUDA_VISIBLE_DEVICES=1 python scripts/gate_fused_estimator_l2.py \
        --snap data/accel_state_guiding_20261211/prof_p00/snaps/step025.pt --out <json>
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from run_posterior3d import build_world  # noqa: E402
from fm3d.geometry_3d import ConeBeam3DConfig, detector_coords_3d  # noqa: E402
from fm3d.leap_projector import _detector_params  # noqa: E402
from fm3d.motion_estimation import make_estimator  # noqa: E402
from fm3d.projector_3d import forward_project_3d_batched  # noqa: E402
from fm3d.rigid_motion import params_to_Pmot  # noqa: E402
from fm3d.triton_leap_grad import (JosephL2Loss, leap_forward_model, leap_grad_P,  # noqa: E402
                                   modular_arrays_torch, stack_transposed)


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def grad_deployed(img, th0, Pn, yv, u, v, vox):
    th = th0.clone().requires_grad_(True)
    P = params_to_Pmot(th, Pn)
    pred = forward_project_3d_batched(img[None, None], P[None], u, v, dx=vox, dy=vox, dz=vox)[0]
    loss = ((pred - yv) ** 2).mean()
    loss.backward()
    return float(loss), th.grad.detach().clone(), pred.detach()


def grad_fused(img, th0, Pn, yv, u, v, vox):
    du, dv, u0, v_off = _detector_params(u, v)
    D, H, W = img.shape
    sv = stack_transposed(img.to(torch.float32).contiguous())
    th = th0.clone().requires_grad_(True)
    P = params_to_Pmot(th, Pn).to(torch.float32)
    loss = JosephL2Loss.apply(P, sv, yv.contiguous(), D, H, W, vox, vox, du, dv, u0, v_off)
    loss.backward()
    return float(loss), th.grad.detach().clone()


def grad_mode2_triton_value(img, th0, Pn, yv, u, v, vox):
    """The deployed gradient formula (MODE 2) with the residual of the TRITON value."""
    du, dv, u0, v_off = _detector_params(u, v)
    th = th0.clone().requires_grad_(True)
    P = params_to_Pmot(th, Pn).to(torch.float32)
    with torch.no_grad():
        pred = leap_forward_model(img[None].to(torch.float32), P[None].detach(), nv=yv.shape[1],
                                  nu=yv.shape[2], dx=vox, dy=vox, dz=vox, du=du, dv=dv,
                                  u0=u0, v_off=v_off)[0]
        gout = 2.0 * (pred - yv) / yv.numel()
        gP = leap_grad_P(img[None].to(torch.float32), gout[None], P[None].detach(), dx=vox,
                         dy=vox, dz=vox, du=du, dv=dv, u0=u0, v_off=v_off)[0]
    P.backward(gP)
    return float(((pred - yv) ** 2).mean()), th.grad.detach().clone(), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/fm3d_databridge/ckpt_iter500000.pth")
    ap.add_argument("--snap", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", type=int, default=0, help="1 = also run the G5 perturbation control")
    args = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(1000)
    world = build_world(ckpt=args.ckpt, dev=dev, split="test", run=0, seed=1000,
                        trans_mm=10.0, rot_deg=10.0)
    cfg, gen, y = world["cfg"], world["gen"], world["y"]
    snap = torch.load(args.snap, map_location=dev)
    x = snap["x_t"].to(torch.float32)
    theta = snap["theta"].to(dev)
    report = {"snap": args.snap, "step": snap["step"]}
    views = torch.randperm(cfg.n_views, generator=torch.Generator().manual_seed(7))[:40].to(dev)

    for n in (2, 1):
        if n == 1:
            gcfg, u, v, yg, vox, img = cfg, gen.u_coords, gen.v_coords, y[0], gen.dx, x
        else:
            gcfg = ConeBeam3DConfig.thies(n_views=cfg.n_views, det_bin=cfg.det_bin * n)
            u, v = detector_coords_3d(gcfg, device=dev)
            yg = F.avg_pool2d(y[0][None], n)[0]
            vox = gen.dx * n
            img = F.avg_pool3d(x[None, None], n)[0, 0]
        Pn, yv, th0 = gen.P_nom[views], yg[views].contiguous(), theta[views]
        r = {}
        l_dep, g_dep, pred_leap = grad_deployed(img, th0, Pn, yv, u, v, vox)
        l_dep2, g_dep2, _ = grad_deployed(img, th0, Pn, yv, u, v, vox)
        l_fus, g_fus = grad_fused(img, th0, Pn, yv, u, v, vox)
        l_m2t, g_m2t, pred_tri = grad_mode2_triton_value(img, th0, Pn, yv, u, v, vox)
        res = pred_leap - yv
        r["G1_value_rel_to_projection"] = rel(pred_tri, pred_leap)
        r["G1_value_diff_rel_to_residual"] = float((pred_tri - pred_leap).norm() / res.norm())
        r["G2_loss_deployed"], r["G2_loss_fused"] = l_dep, l_fus
        r["G2_loss_rel"] = abs(l_fus - l_dep) / l_dep
        r["G2_grad_cos"], r["G2_grad_rel"] = cos(g_fus, g_dep), rel(g_fus, g_dep)
        r["G3_formula_grad_cos"], r["G3_formula_grad_rel"] = cos(g_fus, g_m2t), rel(g_fus, g_m2t)
        r["G3_formula_loss_rel"] = abs(l_fus - l_m2t) / l_m2t
        r["G4_deployed_rerun_grad_rel"] = rel(g_dep2, g_dep)
        r["G4_deployed_rerun_loss_rel"] = abs(l_dep2 - l_dep) / l_dep

        # T: identical estimators, same image, same y, same iterations
        est_kw = dict(dx=vox, dy=vox, dz=vox, loss="l2", views_per_iter=40, lr=3e-3,
                      n_levels=8, epoch_sampler=True)
        torch.manual_seed(1000)
        e_dep = make_estimator("net", gcfg, gen.P_nom, u, v, dev, **est_kw)
        e_fus = copy.deepcopy(e_dep)
        e_fus.fused_l2 = True
        times = {}
        for name, e in (("deployed", e_dep), ("fused", e_fus)):
            e.refine_global(img, yg, iters=5)                 # warm-up (Triton JIT, LEAP alloc)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            e.refine_global(img, yg, iters=args.iters)
            torch.cuda.synchronize()
            times[name] = (time.perf_counter() - t0) / args.iters
        # G5 (control): the DEPLOYED path against itself with the measurement perturbed by 1e-5
        # relative -- a change of the loss of the same order as G2's. If its theta diverges as
        # much as fused-vs-deployed, that divergence is the cold-start sensitivity of Adam, not a
        # systematic difference of the fused path.
        if args.control:
            torch.manual_seed(1000)
            e_a = make_estimator("net", gcfg, gen.P_nom, u, v, dev, **est_kw)
            e_b = copy.deepcopy(e_a)
            e_a.refine_global(img, yg, iters=5 + args.iters)
            e_b.refine_global(img, yg * (1.0 + 1e-5), iters=5 + args.iters)
            dc = (e_a.current_params() - e_b.current_params()).abs()
            r["G5_control_theta_rel"] = rel(e_b.current_params(), e_a.current_params())
            r["G5_control_theta_maxdiff_mm"] = float(dc[:, :3].max())
            r["G5_control_theta_maxdiff_deg"] = float(dc[:, 3:].max())
        th_dep, th_fus = e_dep.current_params(), e_fus.current_params()
        r["T_ms_per_iter_deployed"] = 1e3 * times["deployed"]
        r["T_ms_per_iter_fused"] = 1e3 * times["fused"]
        r["T_speedup"] = times["deployed"] / times["fused"]
        r["T_theta_after_rel"] = rel(th_fus, th_dep)
        d = (th_fus - th_dep).abs()
        r["T_theta_after_maxdiff_mm"] = float(d[:, :3].max())
        r["T_theta_after_maxdiff_deg"] = float(d[:, 3:].max())
        report[f"grid_1/{n}"] = r
        print(f"grid 1/{n}: " + json.dumps({k: (round(v, 8) if isinstance(v, float) else v)
                                           for k, v in r.items()}), flush=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
