"""Clinical adapter for the existing JRM-ADM comparator.

The released wavelet x0 network, DDIM transition and alternating RMSprop
schedule are retained. Scanner-calibrated projectors replace the circular
simulation projector. Raw photon counts are unavailable: data consistency is
uniform or explicitly selected Wang half-beam weighted least squares over
measured valid rays, with a separately declared clinical gamma. Training uses
only the manifest's normal-case FDK volumes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from .jrm_weighting import make_data_weights, weighted_ray_sum


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "refs/jrm-adm"
MU_MAX = .0193 * 3.0
SCHEMA = "clinical-comparator.jrm.v2"


def _upstream():
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


def _pure_python_dependency(name, override=None):
    """Load a specific existing package without adding foreign site-packages."""
    spec = importlib.util.find_spec(name)
    if spec is not None and (override is None or Path(spec.origin).parent.resolve() == Path(override).resolve()):
        return Path(spec.origin).parent
    if override is not None and name in sys.modules:
        raise RuntimeError(f"{name} is already loaded from a different source than its frozen override")
    fallback = Path(override or str(Path(sys.prefix).parent / "jrm_adm" / "lib" /
        f"python{sys.version_info.major}.{sys.version_info.minor}" /
        "site-packages" / name))
    if not (fallback / "__init__.py").exists():
        raise ImportError(f"JRM requires the pure-Python dependency {name}; expected {fallback}")
    spec = importlib.util.spec_from_file_location(name, fallback / "__init__.py",
                                                submodule_search_locations=[str(fallback)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return fallback


def _spline_package():
    _pure_python_dependency("einops", os.environ.get("JRM_EINOPS_PACKAGE_DIR"))
    return _pure_python_dependency("torch_cubic_spline_grids", os.environ.get("JRM_SPLINE_PACKAGE_DIR"))


def wavelet(device="cuda"):
    _upstream()
    from src.physics.physics import Wavelet
    result = Wavelet()
    result.dwt.device = torch.device(device).type
    result.idwt.device = torch.device(device).type
    return result


def create_model(device, checkpointing=False):
    _upstream()
    from src.models.w3dm import UNetModel
    model = UNetModel(
        image_size=192, in_channels=8, model_channels=64, out_channels=8,
        num_res_blocks=2, attention_resolutions=[], dropout=0,
        channel_mult=(1, 2, 2, 4, 4), num_classes=None,
        use_checkpoint=checkpointing, use_fp16=False, num_heads=1,
        num_head_channels=-1, num_heads_upsample=-1, use_scale_shift_norm=False,
        resblock_updown=True, use_new_attention_order=False, dims=3,
        num_groups=32, bottleneck_attention=False, additive_skips=True,
        resample_2d=False)
    # The upstream override intentionally returns None.
    model.to(device)
    return model


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    paths = [Path(__file__), UPSTREAM / "src/models/w3dm.py",
             UPSTREAM / "src/models/rigid_motion_theta.py",
             UPSTREAM / "src/physics/physics.py",
             UPSTREAM / "src/physics/utils/wavelet.py",
             Path(__file__).with_name("common.py"), Path(__file__).with_name("operators.py"),
             Path(__file__).with_name("jrm_geometry.py"),
             Path(__file__).with_name("jrm_weighting.py"), ROOT / "clinical/native_filter.py"]
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in paths if p.exists()}
    hashes.update({"dependency/torch_cubic_spline_grids/"+p.name: file_hash(p)
                   for p in _spline_package().glob("*.py")})
    hashes.update({"dependency/einops/"+p.name: file_hash(p)
                   for p in _pure_python_dependency("einops").glob("*.py")})
    return hashes


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_torch(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def atomic_numpy(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.save(stream, value.detach().float().cpu().numpy())
    temp.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def device_guard(device):
    device = torch.device(device)
    if device.type == "cuda":
        allowed = ("1", "GPU-3792a26b-8db0-3767-894a-2247211fb76e")
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in allowed or device.index not in (None, 0):
            raise ValueError("Run with CUDA_VISIBLE_DEVICES=1 and --device cuda:0 (physical GPU 1 only)")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible CUDA device")
    return device


def read_manifest(path):
    return json.loads(Path(path).read_text())


def normal_ids(manifest):
    for key in ("normal_ids", "normal_case_ids", "training_case_ids", "train_case_ids"):
        if key in manifest:
            ids = list(manifest[key])
            break
    else:
        raise ValueError("Manifest must explicitly identify normal_case_ids")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicated normal training cases")
    if set(ids).intersection(manifest.get("motion_ids", manifest.get("motion_case_ids", []))):
        raise ValueError("Normal training and motion evaluation IDs overlap")
    return ids


def mu_to_prior(mu, zflip=True):
    value = (mu.clamp(0, MU_MAX) * (2 / MU_MAX) - 1)[None, None]
    return value.flip(-3) if zflip else value


def prior_to_mu(value, mask=None, zflip=True):
    value = value[0, 0]
    if zflip:
        value = value.flip(-3)
    mu = (value + 1) * (MU_MAX / 2)
    return mu if mask is None else mu * mask


def clip_wavelet(value, wt):
    return wt.transform(wt.transposed_transform(value).clamp(-1, 1))


def image_subproblem_state(x0_wavelet, prior_wavelet, wt):
    """Match released ADM prox_step: optimize normalized IMAGE values.

    The wavelet transform divides its lowpass band by three. It is therefore
    not an isometry: coefficient-space MSE and RMSprop do not implement the
    published image subproblem. Keep wavelets only for the learned model/DDIM.
    """
    image = wt.transposed_transform(x0_wavelet).detach().clone().requires_grad_(True)
    target = wt.transposed_transform(prior_wavelet).detach()
    return image, target


def enforce_network_support(image, mask, zflip=False):
    """Known network padding is clean air (-1), as in fine-tuning.

    This acts on a CLEAN normalized image, never directly on a noisy DDIM
    state. Physical anatomy outside this network ROI is handled by the
    projector context rather than confused with network padding.
    """
    support = mask.flip(-3) if zflip else mask
    return torch.where(support[None, None].bool(), image, image.new_full((), -1))


def sampling_affine(pattern):
    """Upstream Euler sampling map, translations expressed in physical mm."""
    psi, theta, phi = torch.deg2rad(pattern[:, 3:]).unbind(-1)
    cp, sp = psi.cos(), psi.sin()
    ct, st = theta.cos(), theta.sin()
    cf, sf = phi.cos(), phi.sin()
    rotation = torch.stack((cp*ct, sf*sp*ct-cf*st, cf*sp*ct+sf*st,
                            cp*st, sf*sp*st+cf*ct, cf*sp*st-sf*ct,
                            -sp, sf*cp, cf*cp), -1).reshape(-1, 3, 3)
    return torch.cat((rotation, pattern[:, :3, None]), -1)


def motion_matrix(pattern):
    """Inverse sampling map = patient motion, avoiding log(R) at identity."""
    affine = sampling_affine(pattern)
    rotation = affine[:, :, :3].transpose(-1, -2)
    translation = -(rotation @ affine[:, :, 3:])
    bottom = pattern.new_zeros((pattern.shape[0], 1, 4))
    bottom[:, :, 3] = 1
    return torch.cat((torch.cat((rotation, translation), -1), bottom), -2)


def ddim_schedule(steps, device="cpu"):
    if steps < 1 or 1000 % steps or steps >= 1000:
        raise ValueError("DDIM steps must be a proper positive divisor of 1000")
    ts = torch.arange(0, 1000, 1000 // steps, device=device) + 1
    previous = torch.cat((ts.new_zeros(1), ts[:-1]))
    abar = torch.cumprod(1 - torch.linspace(1e-4, .02, 1000, device=device), 0)
    return ts, previous, abar


def ddim_step(xt, x0, prior, a, a_previous):
    epsilon = (xt - a.sqrt() * prior) / (1-a).sqrt()
    return a_previous.sqrt() * x0 + (1-a_previous).sqrt() * epsilon


def update_schedule(index, gamma):
    # Released implementation, including its one-step high learning rates.
    image_lr = .5 if index == 0 else (.001 if index < 50 else .0005)
    motion_lr = .1 if index == 0 else (.01 if index < 50 else .001)
    return (15 if index < 10 else 10, 10 if index < 10 else 5,
            0.0 if index < 10 else gamma, image_lr, motion_lr)


def augment_volume(x, spacing_xyz):
    """GPU affine with released ranges, applied in physical coordinates.

    Uses trilinear sampling and air padding. Unlike tensor-only TorchIO input,
    the clinical voxel spacing is explicit for the ±10 mm translations.
    """
    if torch.rand((), device=x.device) >= .75:
        return x
    angles = torch.empty((1, 6), device=x.device).uniform_(-15, 15)
    angles[:, :3] = 0
    rotation = sampling_affine(angles)[0, :, :3]
    scales = torch.empty(3, device=x.device).uniform_(.9, 1.1)
    half_fov = x.new_tensor(list(reversed(x.shape[-3:]))) * x.new_tensor(spacing_xyz) / 2
    matrix = (rotation / scales[None, :]) * half_fov[None, :] / half_fov[:, None]
    translation = torch.empty(3, device=x.device).uniform_(-10, 10) / half_fov
    affine = torch.cat((matrix, translation[:, None]), -1)[None]
    grid = F.affine_grid(affine, x.shape, align_corners=False)
    return F.grid_sample(x + 1, grid, mode="bilinear", padding_mode="zeros", align_corners=False) - 1


def _normal_cache(ids, manifest, device, output):
    from .common import load_case_context
    cache, metadata = [], []
    cache_root = output / "normal_fdk_cache"
    cache_root.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    for cid in ids:
        path = cache_root / f"{cid}.pt"
        if path.exists():
            entry = torch.load(path, map_location="cpu", weights_only=False)
            if entry["manifest_sha256"] != fingerprint:
                raise ValueError(f"Stale normal cache: {cid}")
        else:
            ctx = load_case_context(cid, manifest, device)
            try:
                entry = dict(case_id=cid, mu=ctx.initial_net_mu.detach().float().cpu(),
                             mask=ctx.network_mask.detach().float().cpu(),
                             spacing_xyz=list(ctx.op.spacing_xyz_mm), manifest_sha256=fingerprint)
                if tuple(entry["mu"].shape) != (256, 256, 256):
                    raise ValueError(f"JRM requires the preregistered 256³ context: {cid}")
                if not torch.isfinite(entry["mu"]).all():
                    raise ValueError(f"Nonfinite FDK training target: {cid}")
                atomic_torch(path, entry)
            finally:
                ctx.close()
        cache.append(entry)
        metadata.append(dict(case_id=cid, path=str(path), sha256=file_hash(path),
                             shape=list(entry["mu"].shape), spacing_xyz=entry["spacing_xyz"]))
        print(json.dumps(dict(event="normal_cache_ready", case_id=cid)), flush=True)
    return cache, metadata


def _configuration(args):
    return {k: v for k, v in vars(args).items() if k not in ("resume", "func")}


def train(args):
    device = device_guard(args.device)
    seed_everything(args.seed)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint_last.pt"
    if not args.resume and (checkpoint.exists() or (out / "model_state_dict.pth").exists()):
        raise FileExistsError("Choose a new training output or explicitly --resume")
    manifest = read_manifest(args.manifest)
    config = _configuration(args)
    provenance = dict(manifest_sha256=file_hash(args.manifest), source_sha256=source_hashes(),
                      init_weights_sha256=file_hash(args.init_weights), config=config)
    previous = torch.load(checkpoint, map_location="cpu", weights_only=False) if args.resume and checkpoint.exists() else None
    if previous is not None and previous["provenance"] != provenance:
        raise ValueError("Training resume configuration/source/manifest/initial weights changed")
    report = dict(schema=SCHEMA, status="running", stage="train", step=0,
                  provenance=provenance, training_case_ids=normal_ids(manifest),
                  target="normal FDK (pseudo-clean, not paired ground truth)",
                  objective="image Gaussian noise, 1000 linear-beta steps, wavelet x0 MSE",
                  physical_gpu=1, mu_max=MU_MAX, batch_size=1,
                  checkpoint_selection="fixed final iteration; no motion-case selection",
                  orientation="prior superior-first via z flip" if args.prior_zflip else "unchanged",
                  augmentation="p=.75; per-axis scale .9–1.1, Euler ±15 deg, translation ±10 mm; trilinear air fill")
    atomic_json(out / "training_report.json", report)
    started = time.time()
    try:
        cases, report["cache"] = _normal_cache(normal_ids(manifest), manifest, device, out)
        model = create_model(device, args.gradient_checkpointing)
        ema = create_model(device).eval()
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
        if previous is None:
            state = torch.load(args.init_weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            ema.load_state_dict(state, strict=True)
            step, losses, skipped, draws = 0, [], 0, {cid: 0 for cid in normal_ids(manifest)}
            del state
        else:
            model.load_state_dict(previous["model"], strict=True)
            ema.load_state_dict(previous["ema"], strict=True)
            opt.load_state_dict(previous["optimizer"])
            scaler.load_state_dict(previous["scaler"])
            step, losses, skipped, draws = (previous[k] for k in ("step", "losses", "skipped", "draws"))
            restore_rng(previous["rng"])
            del previous
        ema.requires_grad_(False)
        wt = wavelet(device)
        abar = torch.cumprod(1-torch.linspace(1e-4, .02, 1000, device=device), 0)
        start_step = step
        while step < args.steps:
            entry = cases[random.randrange(len(cases))]
            clean = mu_to_prior(entry["mu"].to(device), args.prior_zflip)
            if args.augment:
                clean = augment_volume(clean, entry["spacing_xyz"])
            t = torch.randint(0, 1000, (1,), device=device)
            a = abar[t].reshape(1, 1, 1, 1, 1)
            noisy = wt.transform(a.sqrt()*clean + (1-a).sqrt()*torch.randn_like(clean))
            target = wt.transform(clean)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                loss = F.mse_loss(model(noisy, t), target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss after {step} updates")
            before_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before_scale:
                skipped += 1
                if skipped > max(100, args.steps // 100):
                    raise RuntimeError("Too many nonfinite AMP gradient updates")
                continue
            step += 1
            draws[entry["case_id"]] += 1
            with torch.no_grad():
                decay = min(args.ema, (1+step)/(10+step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1-decay)
            losses.append([step, float(loss.detach())])
            if step == start_step + 1 or step % args.log_every == 0:
                print(json.dumps(dict(step=step, loss=losses[-1][1],
                                      mean100=float(np.mean([x[1] for x in losses[-100:]])),
                                      elapsed_s=time.time()-started, skipped_amp_updates=skipped)), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                atomic_torch(checkpoint, dict(schema=SCHEMA, model=model.state_dict(),
                    ema=ema.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                    step=step, losses=losses, skipped=skipped, draws=draws, rng=rng_state(), provenance=provenance))
                atomic_torch(out / "model_state_dict.pth", ema.state_dict())
                report.update(step=step, draws=draws, skipped_amp_updates=skipped,
                              elapsed_s=time.time()-started, last_loss=losses[-1][1])
                atomic_json(out / "training_report.json", report)
        # A crash may occur after checkpoint_last.pt is committed but before its
        # bare EMA export. Always repair that export, including final-step resume.
        atomic_torch(out / "model_state_dict.pth", ema.state_dict())
        report.update(status="completed", step=step, draws=draws, skipped_amp_updates=skipped,
                      weights_sha256=file_hash(out / "model_state_dict.pth"))
        atomic_json(out / "training_report.json", report)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_s=time.time()-started)
        atomic_json(out / "training_report.json", report)
        raise


def _mask(ctx):
    mask = ctx.projection_mask.to(device=ctx.y.device, dtype=ctx.y.dtype)
    return torch.broadcast_to(mask, ctx.y.shape)


def _chunks(ctx, size):
    for start in range(0, len(ctx.P_nom), size):
        yield torch.arange(start, min(start+size, len(ctx.P_nom)), device=ctx.P_nom.device)


def _data_backward(ctx, mu, make_P, mask, denominator, view_batch, *, full_image=False,
                   column_weights=None):
    """Accumulate all rays, freeing each projection graph immediately."""
    value = 0.0
    for indices in _chunks(ctx, view_batch):
        prediction = (ctx.project_full_views(mu, make_P(), indices) if full_image
                      else ctx.project_views(mu, make_P(), indices))
        residual = prediction - ctx.y[indices]
        squared_error = residual.square() * mask[indices]
        if column_weights is not None:
            squared_error = squared_error * column_weights
        loss = squared_error.sum() / denominator
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite measured-projection data consistency")
        value += float(loss.detach())
        loss.backward()
    return value


@torch.no_grad()
def data_mse(ctx, mu, P, view_batch, *, full_image=False, mask=None, column_weights=None):
    mask = _mask(ctx) if mask is None else mask.to(mu.dtype)
    total = torch.zeros((), device=mu.device)
    for indices in _chunks(ctx, view_batch):
        prediction = (ctx.project_full_views(mu, P, indices) if full_image
                      else ctx.project_views(mu, P, indices))
        residual = prediction-ctx.y[indices]
        squared_error = residual.square()*mask[indices]
        if column_weights is not None:
            squared_error = squared_error * column_weights
        total += squared_error.sum()
    denominator = mask.sum().clamp_min(1) if column_weights is None else weighted_ray_sum(mask, column_weights)
    return float(total/denominator)


def network_image_from_full(image, ctx, zflip=False):
    """Extract the clinical prior image with the fine-tuning air convention."""
    mu = (image[0, 0]+1)*(MU_MAX/2)
    value = (ctx.to_network(mu)*(2/MU_MAX)-1)[None, None]
    return value.flip(-3) if zflip else value


def _motion_model(views, nodes, device):
    _upstream()
    _spline_package()
    from src.models.rigid_motion_theta import RigidMotionTheta
    model = RigidMotionTheta(n_control_points=nodes, device=str(device), n_base_angles=views, n_angles=views)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return model


def _motion_opt(model, lr):
    translation = [p for spline in (model.tx_splines, model.ty_splines, model.tz_splines) for p in spline.parameters()]
    rotation = [p for spline in (model.rx_splines, model.ry_splines, model.rz_splines) for p in spline.parameters()]
    return torch.optim.RMSprop([dict(params=translation, lr=lr), dict(params=rotation, lr=lr)])


def infer(args):
    from .common import load_case_context
    from fm3d.rigid_motion import so3_log
    device = device_guard(args.device)
    seed_everything(args.seed)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    snapshot_path = out / "inference_last.pt"
    report_path = out / "report.json"
    if not args.resume and (snapshot_path.exists() or report_path.exists()):
        raise FileExistsError("Choose a new inference output or explicitly --resume")
    config = _configuration(args)
    provenance = dict(manifest_sha256=file_hash(args.manifest), source_sha256=source_hashes(),
                      checkpoint_sha256=file_hash(args.checkpoint), config=config)
    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=False) if args.resume and snapshot_path.exists() else None
    if snapshot is not None and snapshot["provenance"] != provenance:
        raise ValueError("Inference resume configuration/source/manifest/checkpoint changed")
    if snapshot is not None and report_path.exists() and read_manifest(report_path).get("status") == "completed":
        for artifact in read_manifest(report_path)["outputs"].values():
            if file_hash(out / artifact["file"]) != artifact["sha256"]:
                raise ValueError("Completed output hash mismatch")
        print("Inference already completed with matching provenance", flush=True)
        return
    report = dict(schema=SCHEMA, status="running", stage="infer", case_id=args.case_id,
                  provenance=provenance, physical_gpu=1, gamma=args.gamma,
                  data_weighting=args.data_weighting,
                  data_fidelity=("Wang half-beam weighted masked measured-ray MSE; raw photon counts unavailable"
                                 if args.data_weighting == "wang" else
                                 "uniform masked measured-ray MSE; raw photon counts unavailable"),
                  gamma_selection="fixed clinical adaptation hyperparameter, not selected on motion cases",
                  schedule="released: first10 image15/motion10, then image10/motion5; 100-step DDIM default",
                  nodes=args.nodes, spline_translation_unit="mm", spline_rotation_unit="Euler degrees",
                  intensity_mapping=dict(mu_water=.0193, mu_max=MU_MAX, network_min=-1, network_max=1),
                  output="last clipped prior prediction, as released JRM-ADM; final DC iterate saved separately",
                  exterior="initial full FDK background outside the common network ROI",
                  image_subproblem="normalized image-domain RMSprop and image-domain prior MSE",
                  network_support="clean network padding fixed to normalized air -1; noisy DDIM support evolves by its noise schedule")
    atomic_json(report_path, report)
    ctx = None
    started = time.time()
    try:
        ctx = load_case_context(args.case_id, read_manifest(args.manifest), device)
        extended = args.physics_domain == "extended"
        if extended:
            from .jrm_geometry import ExtendedJRMContext
            ctx = ExtendedJRMContext(ctx, ext_z=args.ext_z, ext_xy=args.ext_xy,
                                     view_batch=args.view_batch,
                                     grid_cache_bytes=int(args.grid_cache_gb*1024**3))
            report["physics_domain"] = ctx.geometry_report
            report["exterior"] = "Jointly optimized nuisance image outside the learned network ROI"
            report["pose_data_fidelity"] = ("Wang half-beam weighted measured log-ray MSE on a fixed nominal-geometry ROI row band"
                                            if args.data_weighting == "wang" else
                                            "Uniform measured log-ray MSE on a fixed nominal-geometry ROI row band")
        else:
            report["physics_domain"] = "Native reconstruction support with fixed nominal-FDK exterior"
        report["initial_image"] = args.initial_image
        report["initial_image_lr"] = args.initial_image_lr
        report["initial_motion_lr"] = args.initial_motion_lr
        report["initial_dc_steps"] = args.initial_dc_steps
        report["prior_domain"] = ctx.roi.prior_domain
        if tuple(ctx.initial_net_mu.shape) != (256, 256, 256):
            raise ValueError("JRM inference must match the 256³ fine-tuning context")
        model = create_model(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
        model.eval().requires_grad_(False)
        wt = wavelet(device)
        motion = _motion_model(len(ctx.P_nom), args.nodes, device)
        ts, prev_ts, abar = ddim_schedule(args.steps, device)
        mask = _mask(ctx)
        column_weights, weighting_details = make_data_weights(
            mask, args.data_weighting, getattr(ctx.op, "native_fdk_config", None))
        denominator = weighted_ray_sum(mask, column_weights)
        pose_mask = ctx.pose_mask.to(mask.dtype) if extended else mask
        pose_denominator = weighted_ray_sum(pose_mask, column_weights)
        weighting_details.update(image_weight_sum=float(denominator), pose_weight_sum=float(pose_denominator),
                                 pose_valid_ray_count=float(pose_mask.sum()),
                                 applied_to=["nominal_image_initialization", "joint_image", "joint_motion"],
                                 fixed_with_respect_to_motion=True)
        report["data_weighting_details"] = weighting_details
        atomic_json(report_path, report)
        make_P = lambda: ctx.P_nom @ motion_matrix(motion(None, sub_sample=True))
        if snapshot is None:
            xt = wt.transform(torch.randn((1, 1, *ctx.initial_net_mu.shape), device=device))
            initial_image = (mu_to_prior(ctx.initial_net_mu, args.prior_zflip)
                             if args.initial_image == "fdk" else
                             torch.zeros((1, 1, *ctx.initial_net_mu.shape), device=device))
            x0 = wt.transform(enforce_network_support(initial_image, ctx.network_mask, args.prior_zflip))
            exterior_mu = ctx.initial_full_mu.detach() if extended else None
            start, history = 0, []
            report["initial_nominal_fdk_mse"] = data_mse(
                ctx, ctx.initial_full_mu if extended else ctx.initial_net_mu,
                ctx.P_nom, args.view_batch, full_image=extended)
            report["initial_nominal_fdk_weighted_mse"] = (
                data_mse(ctx, ctx.initial_full_mu if extended else ctx.initial_net_mu,
                         ctx.P_nom, args.view_batch, full_image=extended, column_weights=column_weights)
                if column_weights is not None else report["initial_nominal_fdk_mse"])
            if args.initial_dc_steps:
                if not extended or args.initial_image != "fdk":
                    raise ValueError("Nominal-geometry initialization requires extended support and FDK initialization")
                # Resolve the scanner/FDK residual before allowing it to drive
                # a trajectory. No learned prior or proposed-method image is used.
                initial_full = ctx.compose_image(prior_to_mu(initial_image, ctx.network_mask, args.prior_zflip), exterior_mu)
                initial_state = (initial_full*(2/MU_MAX)-1).clamp(-1,1).detach().requires_grad_(True)
                del initial_full
                initial_opt = torch.optim.RMSprop([initial_state], lr=.001)
                initialization_history = []
                for inner in range(args.initial_dc_steps):
                    initial_opt.zero_grad(set_to_none=True)
                    mu = (initial_state+1)*(MU_MAX/2)
                    mu_leaf = mu.detach().requires_grad_(True)
                    loss = _data_backward(ctx, mu_leaf, lambda: ctx.P_nom, mask, denominator,
                                          args.view_batch, full_image=True, column_weights=column_weights)
                    mu.backward(mu_leaf.grad)
                    initial_opt.step()
                    with torch.no_grad():
                        initial_state.clamp_(-1,1)
                    initialization_history.append(loss)
                    if inner == 0 or (inner+1) % 10 == 0:
                        print(json.dumps(dict(phase="nominal_image_initialization", step=inner+1,
                                              loss_before_update=loss, elapsed_s=time.time()-started)), flush=True)
                with torch.no_grad():
                    exterior_mu = (initial_state.detach()+1)*(MU_MAX/2)
                    initialized_network = network_image_from_full(initial_state.detach()[None,None], ctx, args.prior_zflip)
                    x0 = wt.transform(enforce_network_support(initialized_network, ctx.network_mask, args.prior_zflip))
                report["nominal_image_initialization"] = dict(steps=args.initial_dc_steps, lr=.001,
                    physical_bounds_mu=[0,MU_MAX], prior_used=False, data_weighting=args.data_weighting,
                    losses_before_update=initialization_history)
                atomic_json(report_path, report)
                del initial_state, initial_opt, mu, mu_leaf, initialized_network
        else:
            xt, x0, last_prior = (snapshot[k].to(device) for k in ("xt", "x0", "last_prior"))
            motion.load_state_dict(snapshot["motion"])
            start, history = snapshot["outer_step"], snapshot["history"]
            report["initial_nominal_fdk_mse"] = snapshot["initial_nominal_fdk_mse"]
            report["initial_nominal_fdk_weighted_mse"] = snapshot["initial_nominal_fdk_weighted_mse"]
            exterior_mu = snapshot["exterior_mu"].to(device) if extended else None
            if "nominal_image_initialization" in snapshot:
                report["nominal_image_initialization"] = snapshot["nominal_image_initialization"]
            restore_rng(snapshot["rng"])
            del snapshot
        stop = min(args.steps, args.stop_after_outer) if args.stop_after_outer else args.steps
        if stop < start:
            raise ValueError("Requested stop is earlier than the resumed iteration")
        for index in range(start, stop):
            slot = args.steps - 1 - index
            t = ts[slot:slot+1]
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                prediction = model(xt, t).float()
            with torch.no_grad():
                last_prior = wt.transform(enforce_network_support(
                    wt.transposed_transform(prediction).clamp(-1, 1),
                    ctx.network_mask, args.prior_zflip))
                if not torch.isfinite(last_prior).all():
                    raise RuntimeError("Nonfinite prior prediction")
                P_fixed = make_P().detach()
            image_iters, motion_iters, gamma, image_lr, motion_lr = update_schedule(index, args.gamma)
            if index == 0 and args.initial_image_lr is not None:
                image_lr = args.initial_image_lr
            if index == 0 and args.initial_motion_lr is not None:
                motion_lr = args.initial_motion_lr
            x, prior_image = image_subproblem_state(x0, last_prior, wt)
            if extended:
                net_mu = prior_to_mu(x.detach(), ctx.network_mask, args.prior_zflip)
                full_mu = ctx.compose_image(net_mu, exterior_mu)
                x = (full_mu*(2/MU_MAX)-1)[None,None].detach().clone().requires_grad_(True)
                del net_mu, full_mu
            image_opt = torch.optim.RMSprop([x], lr=image_lr)
            image_loss = 0.0
            image_losses = []
            for inner in range(image_iters):
                image_opt.zero_grad(set_to_none=True)
                mapped = ((x[0,0]+1)*(MU_MAX/2) if extended else
                          prior_to_mu(x, ctx.network_mask, args.prior_zflip))
                # Separate the normalization graph from each streamed projection graph.
                mu_leaf = mapped.detach().requires_grad_(True)
                image_loss = _data_backward(ctx, mu_leaf, lambda: P_fixed, mask, denominator,
                                            args.view_batch, full_image=extended, column_weights=column_weights)
                mapped.backward(mu_leaf.grad)
                if gamma:
                    current_prior_image = network_image_from_full(x, ctx, args.prior_zflip) if extended else x
                    penalty = gamma * F.mse_loss(current_prior_image, prior_image)
                    penalty.backward()
                    image_loss += float(penalty.detach())
                if not torch.isfinite(x.grad).all():
                    raise RuntimeError("Nonfinite image gradient")
                image_opt.step()
                image_losses.append(image_loss)
                if args.log_inner:
                    print(json.dumps(dict(outer_step=index+1, phase="image", inner_step=inner+1,
                                          loss_before_update=image_loss)), flush=True)
            with torch.no_grad():
                mu_fixed = ((x[0,0]+1)*(MU_MAX/2) if extended else
                            prior_to_mu(x, ctx.network_mask, args.prior_zflip))
            motion_opt = _motion_opt(motion, motion_lr)
            motion_loss = 0.0
            motion_losses = []
            for inner in range(0 if args.fixed_motion else motion_iters):
                motion_opt.zero_grad(set_to_none=True)
                motion_loss = _data_backward(ctx, mu_fixed, make_P, pose_mask, pose_denominator,
                                             args.view_batch, full_image=extended, column_weights=column_weights)
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in motion.parameters()):
                    raise RuntimeError("Missing/nonfinite B-spline motion gradient")
                motion_opt.step()
                motion_losses.append(motion_loss)
                if args.log_inner:
                    print(json.dumps(dict(outer_step=index+1, phase="motion", inner_step=inner+1,
                                          loss_before_update=motion_loss)), flush=True)
            with torch.no_grad():
                if extended:
                    exterior_mu = (x[0,0].detach().clamp(-1,1)+1)*(MU_MAX/2)
                    clean_network = network_image_from_full(x.detach().clamp(-1,1), ctx, args.prior_zflip)
                else:
                    clean_network = x.detach().clamp(-1,1)
                x0 = wt.transform(enforce_network_support(
                    clean_network, ctx.network_mask, args.prior_zflip))
                xt = ddim_step(xt, x0, last_prior, abar[t], abar[prev_ts[slot]])
            history.append(dict(outer_step=index+1, diffusion_t=int(t), image_loss=image_loss,
                                motion_loss=motion_loss, data_weighting=args.data_weighting,
                                gamma=gamma, image_lr=image_lr,
                                motion_lr=motion_lr, image_losses_before_update=image_losses,
                                motion_losses_before_update=motion_losses, elapsed_s=time.time()-started))
            print(json.dumps(history[-1]), flush=True)
            if (index+1) % args.save_every == 0 or index+1 == stop:
                atomic_torch(snapshot_path, dict(provenance=provenance, outer_step=index+1,
                    xt=xt, x0=x0, last_prior=last_prior, motion=motion.state_dict(), rng=rng_state(),
                    history=history, initial_nominal_fdk_mse=report["initial_nominal_fdk_mse"],
                    initial_nominal_fdk_weighted_mse=report["initial_nominal_fdk_weighted_mse"],
                    exterior_mu=exterior_mu,
                    nominal_image_initialization=report.get("nominal_image_initialization")))
                report.update(outer_step=index+1, history=history, elapsed_s=time.time()-started)
                atomic_json(report_path, report)
            del x, prior_image, image_opt, mu_leaf, mapped, mu_fixed, motion_opt, prediction
        with torch.no_grad():
            net = prior_to_mu(wt.transposed_transform(last_prior), ctx.network_mask, args.prior_zflip)
            dc_net = prior_to_mu(wt.transposed_transform(x0), ctx.network_mask, args.prior_zflip)
            transform = motion_matrix(motion(None, sub_sample=True))
            P = ctx.P_nom @ transform
            theta = torch.cat((transform[:, :3, 3], so3_log(transform[:, :3, :3])), -1)
            fdk = ctx.op.fdk(ctx.y, P)
            full_net = ctx.compose_image(net, exterior_mu) if extended else ctx.lift_network(net)
            full_dc_net = ctx.compose_image(dc_net, exterior_mu) if extended else ctx.lift_network(dc_net)
            outputs = dict(volume_mu=net, full_volume_mu=full_net,
                           dc_volume_mu=dc_net, full_dc_volume_mu=full_dc_net,
                           estimated_pose_fdk_mu=ctx.to_network(fdk), full_estimated_pose_fdk_mu=fdk,
                           theta_hat_mm_rad=theta, projection_matrices=P,
                           spline_control_points_mm_deg=motion.get_control_points())
            if any(not torch.isfinite(value).all() for value in outputs.values()):
                raise RuntimeError("Nonfinite final reconstruction or motion")
            for name, value in outputs.items():
                atomic_numpy(out / (name + ".npy"), value)
            report.update(status="completed" if stop == args.steps else "diagnostic_completed",
                outer_step=stop, elapsed_s=time.time()-started,
                final_prior_mse=data_mse(ctx, full_net if extended else net, P, args.view_batch, full_image=extended),
                final_dc_mse=data_mse(ctx, full_dc_net if extended else dc_net, P, args.view_batch, full_image=extended),
                network_shape=list(net.shape), volume_shape=list(outputs["volume_mu"].shape),
                outputs={name: dict(file=name+".npy", sha256=file_hash(out/(name+".npy"))) for name in outputs},
                max_abs_translation_mm=float(theta[:, :3].abs().max()),
                max_rotation_deg=float(torch.rad2deg(torch.linalg.vector_norm(theta[:, 3:], dim=-1)).max()))
            report["final_prior_weighted_mse"] = (
                data_mse(ctx, full_net if extended else net, P, args.view_batch, full_image=extended,
                         column_weights=column_weights) if column_weights is not None else report["final_prior_mse"])
            report["final_dc_weighted_mse"] = (
                data_mse(ctx, full_dc_net if extended else dc_net, P, args.view_batch, full_image=extended,
                         column_weights=column_weights) if column_weights is not None else report["final_dc_mse"])
            report["final_pose_dc_weighted_mse"] = data_mse(
                ctx, full_dc_net if extended else dc_net, P, args.view_batch, full_image=extended,
                mask=pose_mask, column_weights=column_weights)
            atomic_json(report_path, report)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_s=time.time()-started)
        atomic_json(report_path, report)
        raise
    finally:
        if ctx is not None:
            ctx.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, fn in (("train", train), ("infer", infer)):
        sub = commands.add_parser(name)
        sub.add_argument("--manifest", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--resume", action="store_true")
        sub.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
        sub.add_argument("--prior-zflip", action=argparse.BooleanOptionalAction, default=False)
        sub.set_defaults(func=fn)
        if name == "train":
            sub.add_argument("--init-weights", default=str(UPSTREAM / "weights_retrain/model_state_dict.pth"))
            sub.add_argument("--steps", type=int, default=10000)
            sub.add_argument("--lr", type=float, default=1e-5)
            sub.add_argument("--ema", type=float, default=.9999)
            sub.add_argument("--save-every", type=int, default=500)
            sub.add_argument("--log-every", type=int, default=20)
            sub.add_argument("--gradient-checkpointing", action="store_true")
            sub.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
        else:
            sub.add_argument("--case-id", required=True)
            sub.add_argument("--checkpoint", required=True)
            sub.add_argument("--steps", type=int, default=100)
            sub.add_argument("--gamma", type=float, default=.03)
            sub.add_argument("--data-weighting", choices=["uniform", "wang"], default="uniform",
                             help="Fixed native-column Wang weights on squared raw projection residuals")
            sub.add_argument("--nodes", type=int, default=30)
            sub.add_argument("--view-batch", type=int, default=16)
            sub.add_argument("--physics-domain", choices=["native","extended"], default="native")
            sub.add_argument("--initial-image", choices=["zero","fdk"], default="zero")
            sub.add_argument("--initial-image-lr", type=float, default=None,
                             help="Explicit clinical first-outer image LR; released default is 0.5")
            sub.add_argument("--initial-motion-lr", type=float, default=None,
                             help="Explicit clinical first-outer motion LR; released default is 0.1")
            sub.add_argument("--initial-dc-steps", type=int, default=0,
                             help="Constrained image-only initialization at nominal geometry, without a learned prior")
            sub.add_argument("--ext-z", type=int, default=92)
            sub.add_argument("--ext-xy", type=int, default=32)
            sub.add_argument("--grid-cache-gb", type=float, default=6)
            sub.add_argument("--fixed-motion", action="store_true", help="Normal-case diagnostic at nominal geometry")
            sub.add_argument("--save-every", type=int, default=1)
            sub.add_argument("--stop-after-outer", type=int, default=0,
                             help="Diagnostic early stop preserving the declared DDIM timestep schedule")
            sub.add_argument("--log-inner", action="store_true",
                             help="Print each image/motion inner-iteration objective before its update")
    return p


def main():
    p = parser()
    args = p.parse_args()
    for name in ("steps", "save_every", "log_every", "nodes", "view_batch", "lr"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            p.error(f"{name} must be positive")
    if hasattr(args, "gamma") and (not math.isfinite(args.gamma) or args.gamma < 0):
        p.error("gamma must be finite and nonnegative")
    if getattr(args, "initial_image_lr", None) is not None and (not math.isfinite(args.initial_image_lr) or args.initial_image_lr <= 0):
        p.error("initial-image-lr must be finite and positive")
    if getattr(args, "initial_motion_lr", None) is not None and (not math.isfinite(args.initial_motion_lr) or args.initial_motion_lr <= 0):
        p.error("initial-motion-lr must be finite and positive")
    if getattr(args, "initial_dc_steps", 0) < 0:
        p.error("initial-dc-steps must be nonnegative")
    if hasattr(args, "ema") and not 0 <= args.ema < 1:
        p.error("ema must be in [0,1)")
    if hasattr(args, "stop_after_outer") and args.stop_after_outer < 0:
        p.error("stop_after_outer must be nonnegative")
    args.func(args)


if __name__ == "__main__":
    main()
