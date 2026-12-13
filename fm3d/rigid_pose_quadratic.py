"""Fit the existing rigid pose network using a local linearization of the CT projections."""

from copy import deepcopy

import torch

from .projector_3d import forward_project_3d_tangent
from .rigid_motion import params_to_Pmot


@torch.no_grad()
def _linearize(est, image, observations, anchor, scales, chunk_views, damping):
    """REFERENCE: each view's 6x6 Gauss-Newton matrix and residual gradient, six tangent passes.

    Kept as the definition the fused kernel is checked against (scripts/gate_pose_gauss_newton.py)
    and as the path for estimators without a GPU projector. Returns the damped curvature, the
    residual gradient (both per pixel) and each view's summed squared residual.
    """
    curvatures, gradients, squared_error = [], [], []
    volume = image[None, None].detach()
    for first in range(0, len(anchor), chunk_views):
        views = torch.arange(first, min(first + chunk_views, len(anchor)), device=anchor.device)
        pose = anchor[views].double()
        nominal = est.P_nom[views].double()
        residual = (est._project(image, anchor, views) - observations[views]).flatten(1)
        squared_error.append(residual.square().sum(dim=1))
        columns = []
        for axis in range(6):
            direction = torch.zeros_like(pose)
            direction[:, axis] = scales[axis]
            matrices_at_pose, tangent = torch.autograd.functional.jvp(
                lambda p: params_to_Pmot(p, nominal), pose, direction)
            _, derivative = forward_project_3d_tangent(
                volume, matrices_at_pose.float()[None], tangent.float()[None], est.u, est.v,
                dx=est.dx, dy=est.dy, dz=est.dz)
            columns.append(derivative[0].flatten(1))
        # Coordinates are mm translations and 0.01 rad rotations. Each column
        # corresponds to about one mm of displacement at a radius of 100 mm.
        jac = torch.stack(columns, dim=1)
        n_pixels = residual.shape[1]
        curvature = torch.bmm(jac, jac.transpose(1, 2)) / n_pixels
        linear = torch.bmm(jac, residual.unsqueeze(2)).squeeze(2) / n_pixels
        curvatures.append(curvature)
        gradients.append(linear)
    return _damp(torch.cat(curvatures), damping), torch.cat(gradients), torch.cat(squared_error)


def _damp(curvature, damping):
    largest_diagonal = curvature.diagonal(dim1=1, dim2=2).amax(dim=1)
    curvature.diagonal(dim1=1, dim2=2).add_(damping * largest_diagonal[:, None])
    return curvature


def _detector(est):
    u, v = est.u, est.v
    return dict(du=float(u[1] - u[0]), dv=float(v[1] - v[0]),
                u0=float(u[0] + u[-1]) * 0.5, v_off=float(v[0] + v[-1]) * 0.5)


def pose_geometry_tangents(pose, nominal, scales, u0, v_off):
    """(V,6) poses -> (V,6,12): d(src, mod, rowv, colv)/d(pose_k / scales_k), fp32.

    Forward mode through the pose map and the modular decomposition in fp64, the six
    coordinates batched in one pass.
    """
    from .triton_leap_grad import modular_arrays_torch

    pose64, nominal64 = pose.detach().double(), nominal.detach().double()

    def geometry(p):
        return torch.cat(modular_arrays_torch(params_to_Pmot(p, nominal64), u0, v_off), dim=-1)

    directions = torch.zeros((6, *pose64.shape), dtype=torch.float64, device=pose.device)
    for axis in range(6):
        directions[axis, :, axis] = scales[axis]
    try:
        tangents = torch.func.vmap(lambda d: torch.func.jvp(geometry, (pose64,), (d,))[1])(directions)
    except RuntimeError:                                         # an op without a batching rule
        tangents = torch.stack([torch.autograd.functional.jvp(geometry, pose64, d)[1]
                                for d in directions])
    return tangents.permute(1, 0, 2).float().contiguous()


@torch.no_grad()
def _linearize_fused(est, image, observations, anchor, scales, damping):
    """The same three quantities as `_linearize`, from ONE pass of the Gauss-Newton kernel.

    The residual is the kernel's own value (the transcription of the pinned Joseph forward,
    ~1e-4 from the vendored texture path), so `_subset_sse` scores candidates with that
    same transcription.
    """
    from .triton_leap_grad import leap_gauss_newton

    det = _detector(est)
    with torch.enable_grad():
        tangents = pose_geometry_tangents(anchor, est.P_nom, scales, det["u0"], det["v_off"])
    hessian, linear, squared_error = leap_gauss_newton(
        image, observations, params_to_Pmot(anchor, est.P_nom), tangents,
        dx=est.dx, dy=est.dy, dz=est.dz, **det)
    n_pixels = observations[0].numel()
    return (_damp((hessian / n_pixels).to(anchor.dtype), damping),
            (linear / n_pixels).to(anchor.dtype), squared_error)


@torch.no_grad()
def _subset_sse(est, image, observations, pose, views, fused):
    """Summed squared projection residual of each listed view."""
    if fused:
        from .triton_leap_grad import leap_forward_model

        predicted = leap_forward_model(
            image[None], params_to_Pmot(pose[views], est.P_nom[views])[None],
            nv=observations.shape[1], nu=observations.shape[2],
            dx=est.dx, dy=est.dy, dz=est.dz, **_detector(est))[0]
        return (predicted - observations[views]).flatten(1).square().sum(dim=1).double()
    total = []
    for first in range(0, len(views), 24):
        chunk = views[first:first + 24]
        residual = est._project(image, pose, chunk) - observations[chunk]
        total.append(residual.flatten(1).square().sum(dim=1))
    return torch.cat(total).double()


def refine_hash_quadratic(est, image, observations, *, iters=100, damping=0.02, chunk_views=24,
                          check_stride=4, fused=None, lr_scales=(1., .25, .0625)):
    """Fit a local projection-MSE model on all views, preserving the Hash-INR and its Adam.

    Six analytic projection tangents per view give a damped quadratic model of the all-view
    projection MSE. It is minimized through the existing network, so its shared weights
    still determine all poses. On a GPU projector the model comes from one pass of the fused
    Gauss-Newton kernel (`fused`, default when the image is on CUDA); otherwise from six
    tangent projections per view.

    The candidate after all iterations is checked first, then the ones after a half and an
    eighth: the first that stays within 2 mm translation and 0.02 rad rotation of the
    linearization in every view AND lowers the measured projection MSE is kept. The
    measurement uses every `check_stride`-th view, the same views before and after. If none
    passes, weights and Adam moments are restored and the SAME linearization is refitted at
    the next smaller learning rate in `lr_scales`: a fit that only failed because Adam's own
    step exceeded the trust region (the zero-initialized head, a stale second moment) would
    otherwise fail identically on every later call. The caller's learning rate is restored.

    Returns the projection MSE of the accepted parameters: the all-view value at the
    linearization point times the measured ratio on the checked views.
    """
    if iters < 1 or chunk_views < 1 or check_stride < 1 or not 0 < damping <= 1:
        raise ValueError("Expected positive iteration, chunk and stride counts and damping in (0, 1]")
    anchor = est.current_params().detach().clone()
    if anchor.shape != (len(observations), 6) or observations.ndim != 3:
        raise ValueError("Expected six rigid parameters per measured detector image")
    if fused is None:
        fused = observations.is_cuda and hasattr(est, "cfg")
    scales = anchor.new_tensor([1., 1., 1., 0.01, 0.01, 0.01])
    if fused:
        hessian, linear, view_sse = _linearize_fused(est, image, observations, anchor, scales, damping)
    else:
        hessian, linear, view_sse = _linearize(est, image, observations, anchor, scales,
                                               chunk_views, damping)
    if not (torch.isfinite(hessian).all() and torch.isfinite(linear).all()
            and torch.isfinite(view_sse).all()):
        raise FloatingPointError("Nonfinite rigid projection linearization")
    start_mse = float(view_sse.sum() / observations.numel())
    views = torch.arange(0, len(anchor), check_stride, device=anchor.device)
    reference = float(view_sse.double()[views].sum())

    optimizer = est._opt()
    checks = sorted({max(1, iters // 8), max(1, iters // 2), iters})
    start = (deepcopy(est.net.state_dict()), deepcopy(optimizer.state_dict()))
    rates = [group["lr"] for group in optimizer.param_groups]
    try:
        for shrink in lr_scales:
            for group, rate in zip(optimizer.param_groups, rates):
                group["lr"] = rate * shrink
            snapshots = []
            with torch.enable_grad():
                for step in range(1, iters + 1):
                    optimizer.zero_grad(set_to_none=True)
                    displacement = (est._theta() - anchor) / scales
                    h_times_d = torch.bmm(hessian, displacement.unsqueeze(2)).squeeze(2)
                    loss = (displacement * (h_times_d + 2 * linear)).sum(dim=1).mean()
                    loss.backward()
                    optimizer.step()
                    if step in checks[:-1]:
                        snapshots.append((deepcopy(est.net.state_dict()),
                                          deepcopy(optimizer.state_dict())))
            optimizer.zero_grad(set_to_none=True)
            # Latest candidate first; an earlier one is only measured after a later one failed.
            for index in range(len(snapshots), -1, -1):
                if index < len(snapshots):
                    est.net.load_state_dict(snapshots[index][0])
                    optimizer.load_state_dict(deepcopy(snapshots[index][1]))
                candidate = est.current_params().detach()
                step = candidate - anchor
                inside = bool((step[:, :3].norm(dim=1) <= 2.).all()
                              & (step[:, 3:].norm(dim=1) <= .02).all())
                if inside:
                    measured = float(_subset_sse(est, image, observations, candidate, views, fused).sum())
                    if measured < reference:
                        return start_mse * measured / reference
            est.net.load_state_dict(start[0])
            # load_state_dict keeps the tensors it is given: a snapshot loaded twice must be copied.
            optimizer.load_state_dict(deepcopy(start[1]))
        return start_mse
    finally:
        # A restored optimizer state carries the learning rate it was saved with.
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate
