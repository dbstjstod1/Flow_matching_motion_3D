"""Endpoint-guided inference on a motion-corrupted to static image-linear bridge (five steps by default)."""

import math
from dataclasses import replace

import torch
import torch.nn.functional as F

from .geometry_3d import detector_coords_3d, measured_region_mask
from .motion_estimation import make_estimator
from .prior_patch import predict_x1_patched
from .rigid_endpoint_admm import RigidEndpointADMM
from .tv import sidky_dtv_denoise_3d
from .unet_3d import UNet3D


def run_endpoint_guidance(x0, predict_endpoint, fit_motion, correct_endpoint, *, prior_mask=None,
                          endpoint_refinement_rounds=None, refine_endpoint_motion=None, n_steps=5,
                          on_step=None):
    """Fit each pose on the endpoint and transport the bridge toward its data correction.

    All images are in attenuation units. predict_endpoint(x, t) returns the *full*
    endpoint. If the prior has limited support, the last physical reconstruction
    supplies its exterior for both the pose fit and the data solve. Each of the
    first n_steps - 1 endpoints may receive extra motion/image updates before transport.
    refine_endpoint_motion(corrected_image, previous_pose) fits each extra pose.
    n_steps uniform Euler steps, t = k / n_steps (default 5, the published chain).
    on_step(k, t, predicted_endpoint, corrected_endpoint, pose), if given, is called once per
    step after the last correction and before transport (observation only).
    """
    if type(n_steps) is not int or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    if endpoint_refinement_rounds is None:
        endpoint_refinement_rounds = (0,) * (n_steps - 1)
    if (len(endpoint_refinement_rounds) != n_steps - 1 or
            any(type(n) is not int or n < 0 for n in endpoint_refinement_rounds)):
        raise ValueError(f"Provide {n_steps - 1} nonnegative integer endpoint refinement counts")
    if any(endpoint_refinement_rounds) and refine_endpoint_motion is None:
        raise ValueError("Extra endpoint rounds require a motion refinement callback")
    x = physical = x0.detach()
    theta_history = []
    for k, extra_rounds in enumerate((*endpoint_refinement_rounds, 0)):
        t = k / n_steps
        with torch.no_grad():
            endpoint = predict_endpoint(x, t)
            if prior_mask is not None:
                endpoint = torch.where(prior_mask, endpoint, physical)
            if not torch.isfinite(endpoint).all():
                raise FloatingPointError(f"Nonfinite predicted endpoint at t={t}")
            predicted = endpoint
        for j in range(extra_rounds + 1):
            with torch.enable_grad():
                pose = (fit_motion(endpoint.detach(), t) if j == 0 else
                        refine_endpoint_motion(endpoint.detach(), theta))
                theta = pose.detach().clone()
            with torch.no_grad():
                endpoint = correct_endpoint(endpoint, theta)
                if not torch.isfinite(endpoint).all():
                    raise FloatingPointError(f"Nonfinite corrected endpoint at t={t}")
        with torch.no_grad():
            if on_step is not None:
                on_step(k, t, predicted, endpoint, theta)
            physical = endpoint
            # dt/(1-t) = 1/(n_steps-k). At the last step the corrected endpoint is the output.
            x = physical if k == n_steps - 1 else torch.lerp(x, physical, 1 / (n_steps - k))
        theta_history.append(theta)
    return x, theta_history


def reconstruct_rigid_endpoints(gen, y, checkpoint, *, seed=1000, estimator="hash16",
                                image_update="os-admm", motion_iters=200, refinement_rounds=0,
                                refinement_iters=200, refinement_lr_halflife=None,
                                on_refinement=None, endpoint_refinement_rounds=None, n_steps=5, on_step=None,
                                refinement_fit="projection", prior=True, zero_radial=None,
                                fm_fit="projection", fm_fit_rounds=4, fm_fit_iters=100, image_passes=3,
                                refinement_image_passes=None, coarse_below=.5, quadratic_from=.5):
    """Reconstruct a scan on the CQ500/Thies grid from its projections and a frozen EMA prior.

    gen provides the physical operators and the training normalization. y has shape
    (views, detector rows, detector columns). The fitted trajectory persists across
    all n_steps endpoints (default five). It is expressed in mm and axis-angle radians. The default
    motion fit uses the same Hash-INR and Adam settings as the 50-step Euler run.
    endpoint_refinement_rounds supplies the number of full-grid fits and image
    updates after each of the first four endpoints, before advancing the bridge.
    These use refinement_iters iterations per fit. theta_hist records the pose
    actually used for transport; endpoint_refinement_theta_hist records extra
    poses in chronological order.
    Each optional post-FM round fits the latest corrected image on the full grid
    and updates that image with the fitted pose. Zero refinement_iters freezes
    the pose for an image-only control. Neither operation calls the FM prior.
    With refinement_fit="quadratic", extra fits minimize the damped all-view
    projection linearization through the same Hash-INR. on_refinement receives
    (completed_post_rounds, image, five_endpoint_poses, post_poses) after the
    fifth endpoint and each post-FM correction.

    prior=False replaces the FM endpoint by the current image: the same five motion and
    image updates and the same refinement without the learned prior, as the control.
    zero_radial keeps the Hash-INR trajectory on the zero-mean-radial slice of the cone-beam
    scale gauge (rigid_motion.zero_radial_gauge), so object size cannot drift against a
    gantry-synchronous translation. It defaults to on for the Hash-INR and off for Akima.
    fm_fit="quadratic" replaces the stochastic fit at each FM endpoint by fm_fit_rounds
    all-view Gauss-Newton fits of fm_fit_iters Adam updates each; "hybrid" keeps the
    stochastic fit on the coarse grid (t < 0.5) and uses Gauss-Newton on the full grid.
    Measured on p00/p03: hybrid is faster and as accurate; quadratic from the zero pose is
    not (the fits leave the trust region) and is kept for comparison only.
    coarse_below: endpoints with t below it are fitted on the 2x-binned grid (default 0.5).
    quadratic_from: with fm_fit="hybrid", endpoints with t at or above it use Gauss-Newton
    (default 0.5). The defaults reproduce the 2026-12-02 runs.
    image_passes and refinement_image_passes set the OS-ADMM passes per image update during
    the five endpoints and during the post-FM rounds (default: the same).
    """
    args = checkpoint["args"]
    if args.get("dataset") != "cq500" or args.get("bridge") != "linear":
        raise ValueError("Rigid endpoint inference requires a CQ500 image-linear bridge checkpoint")
    if tuple(y.shape) != (gen.cfg.n_views, gen.cfg.nv, gen.cfg.nu):
        raise ValueError("Projection dimensions must match the acquisition geometry")
    if tuple(gen.shape) != tuple(args["shape"]) or gen.cfg.n_views != args["views"]:
        raise ValueError("Grid and view count must match this checkpoint's CQ500 configuration")
    target = args.get("target", "v")  # The 500k linear velocity checkpoint predates this field.
    if target not in ("v", "x1") or image_update not in ("os-admm", "cg-tv"):
        raise ValueError(f"Unsupported checkpoint target {target!r} or image update {image_update!r}")
    if estimator not in ("hash16", "akima"):
        raise ValueError(f"Unsupported motion estimator {estimator!r}")
    if refinement_fit not in ("projection", "quadratic") or (refinement_fit == "quadratic" and estimator != "hash16"):
        raise ValueError("Extra-round fit must be projection, or quadratic with the Hash-INR estimator")
    if fm_fit not in ("projection", "quadratic", "hybrid") or (fm_fit != "projection" and estimator != "hash16"):
        raise ValueError("Endpoint fit must be projection, or quadratic/hybrid with the Hash-INR estimator")
    if zero_radial is None:
        zero_radial = estimator == "hash16"
    if zero_radial and estimator != "hash16":
        raise ValueError("The zero-radial gauge is implemented for the Hash-INR estimator")
    if type(fm_fit_rounds) is not int or fm_fit_rounds < 1:
        raise ValueError("fm_fit_rounds must be a positive integer")
    if refinement_image_passes is None:
        refinement_image_passes = image_passes
    if motion_iters <= 0 or refinement_rounds < 0 or refinement_iters < 0:
        raise ValueError("motion_iters must be positive and refinement budgets must be nonnegative")
    if refinement_lr_halflife is not None and (not math.isfinite(refinement_lr_halflife)
                                               or refinement_lr_halflife <= 0 or estimator != "hash16"):
        raise ValueError("LR decay requires Hash-INR and a finite positive half-life in rounds")

    weights = checkpoint["ema"]
    channels = weights["in_conv.weight"].shape[1]
    if channels not in (1, 5):
        raise ValueError(f"Unsupported prior input channel count {channels}")
    device = gen.P_nom.device
    model = UNet3D(in_ch=channels, base=args["base"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(weights)
    tiling = torch.Generator(device=device).manual_seed(seed)
    mask = measured_region_mask(gen.shape, (gen.dx, gen.dy, gen.dz), gen.cfg, device=device)

    def predict(x, t):
        if not prior:
            return x
        endpoint = predict_x1_patched(
            model, gen.to_net(x)[None, None], t, patch=args["patch"], batch=64,
            context="global" if channels == 5 else "none", blend="uniform", n_offsets=2,
            generator=tiling, amp=device.type == "cuda", net_out=target)
        return gen.from_net(endpoint[0, 0])

    coarse_cfg = replace(gen.cfg, det_bin=2 * gen.cfg.det_bin)
    coarse_u, coarse_v = detector_coords_3d(coarse_cfg, device=device)
    coarse_y = F.avg_pool2d(y[None], 2)[0]
    geometry = (coarse_cfg, gen.P_nom, coarse_u, coarse_v, device)
    options = dict(dx=2 * gen.dx, dy=2 * gen.dy, dz=2 * gen.dz, loss="l2", views_per_iter=24)
    if estimator == "hash16":
        est = make_estimator("net", *geometry, lr=3e-3, zero_radial=zero_radial, **options)
    else:
        from scripts.motion_scheme_estimators import SplineSchemeEstimator
        est = SplineSchemeEstimator(*geometry, scheme="akima_gd", lr=1000., **options)
    losses = []
    inner_losses, inner_poses = [], []

    def fit(endpoint, t, iters=motion_iters, *, record=losses):
        if t < coarse_below:
            scale = 2
            est.cfg, est.u, est.v = coarse_cfg, coarse_u, coarse_v
            reference, observations = F.avg_pool3d(endpoint[None, None], 2)[0, 0], coarse_y
        else:
            scale = 1
            est.cfg, est.u, est.v = gen.cfg, gen.u_coords, gen.v_coords
            reference, observations = endpoint, y
        est.dx, est.dy, est.dz = gen.dx * scale, gen.dy * scale, gen.dz * scale
        kind = refinement_fit if t == 1. else fm_fit
        if kind == "hybrid":
            kind = "projection" if t < quadratic_from else "quadratic"
        if kind == "quadratic":
            from .rigid_pose_quadratic import refine_hash_quadratic
            for _ in range(1 if t == 1. else fm_fit_rounds):
                loss = refine_hash_quadratic(est, reference, observations,
                                             iters=iters if t == 1. else fm_fit_iters)
        else:
            loss = est.refine_global(reference, observations, iters=iters)
        record.append(loss)
        print(f"t={t:.1f}  {estimator} {kind} fit ({iters} iterations) MSE={loss:.6g}", flush=True)
        return est.current_params()

    if image_update == "os-admm":
        correct = RigidEndpointADMM(gen, y, passes=image_passes)
    else:
        from scripts.run_posterior3d import cg_dc_step

        def correct(endpoint, theta):
            z = cg_dc_step(endpoint, theta, y, gen, iters=5)
            tv = sidky_dtv_denoise_3d(z[None, None], iters=5, step=.015)[0, 0]
            return z + .3 * (tv - z)

    with torch.no_grad():
        x0 = gen.fdk(y[None], gen.P_nom[None])[0]

    def refine_inner(physical, theta):
        if refinement_iters:
            theta = fit(physical, 1., refinement_iters, record=inner_losses).detach()
        inner_poses.append(theta.clone())
        return theta

    image, poses = run_endpoint_guidance(x0, predict, fit, correct, prior_mask=mask,
                                         endpoint_refinement_rounds=endpoint_refinement_rounds,
                                         refine_endpoint_motion=refine_inner, n_steps=n_steps, on_step=on_step)
    before_refinement = image
    theta = poses[-1]
    refined_poses = []
    if on_refinement is not None:
        on_refinement(0, image, poses, refined_poses)
    if image_update == "os-admm":
        correct.passes = refinement_image_passes
    for index in range(refinement_rounds):
        if refinement_iters:
            if refinement_lr_halflife is not None:
                # Preserve Adam's moments; keep the established five-round fit before annealing.
                lr = 3e-3 * 0.5 ** (max(0, index - 4) / refinement_lr_halflife)
                for group in est._opt().param_groups:
                    group["lr"] = lr
            with torch.enable_grad():
                theta = fit(image.detach(), 1., refinement_iters).detach().clone()
        with torch.no_grad():
            image = correct(image, theta)
            if not torch.isfinite(image).all():
                raise FloatingPointError("Nonfinite post-FM image correction")
        refined_poses.append(theta)
        if on_refinement is not None:
            on_refinement(index + 1, image, poses, refined_poses)
    return dict(x0=x0, x_t=image, theta=theta, theta_hist=torch.stack(poses),
                fit_losses=losses[:n_steps], before_refinement=before_refinement,
                endpoint_refinement_fit_losses=inner_losses,
                endpoint_refinement_theta_hist=(torch.stack(inner_poses) if inner_poses else
                                                theta.new_empty((0, *theta.shape))),
                refinement_theta_hist=(torch.stack(refined_poses) if refined_poses else
                                       theta.new_empty((0, *theta.shape))),
                refinement_fit_losses=losses[n_steps:])
