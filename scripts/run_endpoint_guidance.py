"""Evaluate the five-step rigid endpoint reconstruction on one simulated CQ500 scan."""

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fm3d.endpoint_guidance import reconstruct_rigid_endpoints
from fm3d.geometry_3d import source_positions
from fm3d.reg_metric import aligned_metrics
from fm3d.rigid_motion import params_to_Pmot, reprojection_error, zero_centre_gauge, zero_radial_gauge
from scripts.run_posterior3d import build_world


def plot_comparison(path, gt, panels, patient):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    z, y = gt.shape[0] // 2, gt.shape[1] // 2
    for col, (label, volume, scores) in enumerate([("Ground truth", gt, None), *panels]):
        title = label
        if scores:
            title += f"\n{scores['psnr_aligned']:.2f} dB  /  SSIM {scores['ssim_aligned']:.3f}"
        axes[0, col].set_title(title, fontsize=10)
        for ax, plane in zip(axes[:, col], [volume[z], volume[:, y]]):
            ax.imshow(plane.detach().cpu(), cmap="gray", vmin=0., vmax=.05)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Axial")
    axes[1, 0].set_ylabel("Coronal")
    fig.suptitle(f"CQ500 patient {patient}  |  Five-step rigid endpoint guidance\n"
                 "Reconstructions rigidly aligned to ground truth for display and scoring")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "logs/fm3d_linbridge/ckpt_iter500000.pth")
    parser.add_argument("--root", type=Path, default=ROOT / "data/CQ500")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--run", type=int, default=0, help="Zero-based patient index within the split")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--estimator", choices=("hash16", "akima"), default="hash16",
                        help="Motion fit (default: the 50-step Euler 16-level Hash-INR)")
    parser.add_argument("--image-update", choices=("os-admm", "cg-tv"), default="os-admm")
    parser.add_argument("--motion-iters", type=int, default=200, help="Motion iterations per FM step")
    parser.add_argument("--refinement-rounds", type=int, default=0,
                        help="Additional full-grid image/motion rounds after the fifth FM step")
    parser.add_argument("--refinement-iters", type=int, default=200,
                        help="Motion iterations per additional round, or 0 to hold the pose fixed")
    parser.add_argument("--endpoint-refinement-rounds", type=int, nargs=4, default=(0, 0, 0, 0),
                        metavar=("N1", "N2", "N3", "N4"),
                        help="Full-resolution motion and image updates at the first four FM endpoints, before transport")
    parser.add_argument("--refinement-lr-halflife", type=float,
                        help="Halve the Hash-INR Adam learning rate over this many post-FM rounds after round five")
    parser.add_argument("--refinement-fit", choices=("projection", "quadratic"), default="projection",
                        help="Fit the extra rounds directly to projections or to their damped local quadratic")
    parser.add_argument("--no-prior", action="store_true",
                        help="Control: the same motion and image updates without the FM prior")
    parser.add_argument("--no-zero-radial", action="store_true",
                        help="Do not keep the Hash-INR trajectory on the zero-mean-radial scale-gauge slice")
    parser.add_argument("--fm-fit", choices=("projection", "quadratic", "hybrid"), default="projection",
                        help="Motion fit at the five FM endpoints: stochastic projection fit, all-view "
                             "Gauss-Newton, or hybrid (stochastic on the coarse grid, Gauss-Newton on the full grid)")
    parser.add_argument("--fm-fit-rounds", type=int, default=4,
                        help="Gauss-Newton fits per FM endpoint (quadratic/hybrid)")
    parser.add_argument("--fm-fit-iters", type=int, default=100,
                        help="Adam updates per Gauss-Newton fit at an FM endpoint")
    parser.add_argument("--image-passes", type=int, default=3,
                        help="OS-ADMM passes per image update at the five FM endpoints")
    parser.add_argument("--refinement-image-passes", type=int,
                        help="OS-ADMM passes per image update in the post-FM rounds (default: --image-passes)")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    if args.run < 0:
        parser.error("--run must be nonnegative")
    if args.motion_iters <= 0 or args.refinement_rounds < 0 or args.refinement_iters < 0:
        parser.error("--motion-iters must be positive and refinement budgets must be nonnegative")
    if min(args.endpoint_refinement_rounds) < 0:
        parser.error("--endpoint-refinement-rounds requires four nonnegative integers")
    if (args.fm_fit_rounds < 1 or args.fm_fit_iters < 1 or args.image_passes < 1
            or (args.refinement_image_passes or 1) < 1):
        parser.error("--fm-fit-rounds, --fm-fit-iters and the image pass counts must be positive")
    zero_radial = args.estimator == "hash16" and not args.no_zero_radial
    if args.refinement_lr_halflife is not None and (not math.isfinite(args.refinement_lr_halflife)
            or args.refinement_lr_halflife <= 0 or args.estimator != "hash16"):
        parser.error("--refinement-lr-halflife requires hash16 and a finite positive number")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the CQ500 projector")

    torch.manual_seed(args.seed)
    start = perf_counter()
    world = build_world(ckpt=args.ckpt, root=str(args.root), split=args.split, run=args.run,
                        motion_kind="akima", seed=args.seed, trans_mm=10., rot_deg=10.)
    gen = world["gen"]
    if args.run >= len(gen.records):
        parser.error(f"--run must be less than the {args.split} split size ({len(gen.records)})")
    patient = gen.records[args.run]["patient"]
    y = world["y"]
    torch.cuda.synchronize()
    ready = perf_counter()
    reconstruction = reconstruct_rigid_endpoints(gen, y[0], world["ck"], seed=args.seed,
                                                 estimator=args.estimator, image_update=args.image_update,
                                                 motion_iters=args.motion_iters, refinement_rounds=args.refinement_rounds,
                                                 refinement_iters=args.refinement_iters,
                                                 refinement_lr_halflife=args.refinement_lr_halflife,
                                                 endpoint_refinement_rounds=args.endpoint_refinement_rounds,
                                                 refinement_fit=args.refinement_fit,
                                                 prior=not args.no_prior, zero_radial=zero_radial,
                                                 fm_fit=args.fm_fit, fm_fit_rounds=args.fm_fit_rounds,
                                                 fm_fit_iters=args.fm_fit_iters,
                                                 image_passes=args.image_passes,
                                                 refinement_image_passes=args.refinement_image_passes)
    image, theta = reconstruction["x_t"], reconstruction["theta"]
    torch.cuda.synchronize()
    reconstructed = perf_counter()

    # All truth-dependent calculations below are evaluation only.
    history = reconstruction["theta_hist"]
    refined_history = reconstruction["refinement_theta_hist"]
    gt, truth = world["gt3"], world["theta_true"]
    with torch.no_grad():
        x_fdk = gen.fdk(y, params_to_Pmot(theta, gen.P_nom)[None])[0]
    metrics, panels = {}, []
    for key, label, volume in (
        ("cold", "Cold FDK", reconstruction["x0"]),
        ("guided", "Guided endpoint", image),
        ("fdk", "FDK with estimated motion", x_fdk),
    ):
        # Rigid alignment quotients the SE(3) gauge; the *_similarity scores also quotient the
        # cone-beam scale gauge (one isotropic scale), which no projection data determines.
        scores, aligned = aligned_metrics(volume, gt, world["spacing"], mask=world["meas"],
                                          iters=300, return_aligned=True, similarity=True)
        metrics[key] = scores
        panels.append((label, aligned, scores))
    if args.refinement_rounds:
        metrics["before_refinement"] = aligned_metrics(
            reconstruction["before_refinement"], gt, world["spacing"], mask=world["meas"], iters=300,
            similarity=True)
    # Use the same 300 physical sphere points and zero-mean gauge as the CQ500 cohort.
    truth64, nominal64 = truth.double(), gen.P_nom.double()
    trajectory = [torch.zeros_like(theta), *history.unbind(), *refined_history.unbind()]
    rpe = [reprojection_error(zero_centre_gauge(p.double()), truth64, nominal64,
                              gauge_iters=0)["rpe_mm"] for p in trajectory]
    metrics["rpe_zero_centred_mm"] = {"cold": rpe[0], "after_each_step": rpe[1:6],
                                      "after_refinement_round": rpe[6:], "final": rpe[-1]}
    # The same error with estimate and truth both on the zero-mean-radial slice of the scale gauge.
    centres = source_positions(nominal64)
    truth_radial = zero_radial_gauge(zero_centre_gauge(truth64), centres)
    metrics["rpe_scale_gauge_mm"] = {"final": reprojection_error(
        zero_radial_gauge(zero_centre_gauge(theta.double()), centres), truth_radial, nominal64,
        gauge_iters=0)["rpe_mm"]}
    metrics["fit_losses"] = [float(loss) for loss in reconstruction["fit_losses"]]
    metrics["endpoint_refinement_fit_losses"] = reconstruction["endpoint_refinement_fit_losses"]
    metrics["refinement_fit_losses"] = reconstruction["refinement_fit_losses"]
    metrics["config"] = dict(
        checkpoint=str(args.ckpt.resolve()), checkpoint_iteration=int(world["ck"]["iter"]),
        dataset="cq500", root=str(args.root.resolve()), split=args.split, run=args.run,
        patient_id=patient, seed=args.seed, motion_kind="akima", translation_p2p_mm=10.,
        rotation_p2p_deg=10., estimator=args.estimator, image_update=args.image_update,
        motion_iters=args.motion_iters, refinement_rounds=args.refinement_rounds,
        refinement_iters=args.refinement_iters, refinement_lr_halflife=args.refinement_lr_halflife,
        endpoint_refinement_rounds=list(args.endpoint_refinement_rounds),
        refinement_fit=args.refinement_fit, prior=not args.no_prior, zero_radial=zero_radial,
        fm_fit=args.fm_fit, fm_fit_rounds=args.fm_fit_rounds, fm_fit_iters=args.fm_fit_iters,
        image_passes=args.image_passes,
        refinement_image_passes=args.refinement_image_passes or args.image_passes,
        bridge=world["ca"]["bridge"],
        steps=5, times=[k / 5 for k in range(5)], n_views=gen.cfg.n_views,
        shape_dhw=list(gen.shape), spacing_dhw_mm=list(world["spacing"]),
        pose_units="translations in mm, axis-angle in radians",
    )
    torch.cuda.synchronize()
    metrics["timing_seconds"] = dict(simulation_and_load=ready-start,
                                    reconstruction=reconstructed-ready,
                                    evaluation=perf_counter()-reconstructed)
    payload = dict(theta=theta.cpu(), theta_hist=history.cpu(), theta_true=truth.cpu(),
                   endpoint_refinement_theta_hist=reconstruction["endpoint_refinement_theta_hist"].cpu(),
                   refinement_theta_hist=refined_history.cpu(),
                   x_t=image.half().cpu(), x_final=x_fdk.half().cpu(),
                   final_xt=metrics["guided"], final=metrics["fdk"])
    # Reserve the new directory only after all three artifacts are ready to publish.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.out.name}-", dir=args.out.parent) as staging:
        stage = Path(staging)
        torch.save(payload, stage / "result.pt")
        plot_comparison(stage / "final.png", gt, panels, patient)
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        args.out.mkdir()
        for name in ("result.pt", "final.png", "metrics.json"):
            (stage / name).replace(args.out / name)
    print(f"CQ500 {patient} | cold {metrics['cold']['psnr_aligned']:.2f} dB"
          f" -> guided {metrics['guided']['psnr_aligned']:.2f} dB"
          f" | zero-centred RPE {rpe[0]:.3f} -> {metrics['rpe_zero_centred_mm']['final']:.3f} mm | {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
