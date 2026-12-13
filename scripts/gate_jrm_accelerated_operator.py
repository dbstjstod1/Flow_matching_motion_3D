"""Check paired JRM physics against the unchanged released operator on CUDA.

Run in the jrm_adm environment. The default gate covers 32^3 and 48^3 volumes,
4 and 6 views, shared expanded and distinct per-view images, attenuation
conversion, arbitrary image/affine cotangents, spline gradients, and one fresh
RMSprop step. It checks numerical parity, not final reconstruction quality or
runtime. Competing GPU jobs are refused unless --allow-shared is explicit.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
JRM = ROOT / "refs/jrm-adm"


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_hashes(paths):
    result = {}
    for path in sorted(set(Path(p).resolve() for p in paths)):
        if path.is_file():
            key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            result[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def competing_pids(gpu):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True,
    )
    return sorted({int(line.strip()) for line in output.splitlines()
                   if line.strip().isdigit()} - {os.getpid()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1, help="Physical GPU index")
    parser.add_argument("--allow-shared", action="store_true",
                        help="Allow numerical checks alongside other compute jobs; no timing claims")
    parser.add_argument("--volumes", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--batches", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--detector", type=int, nargs=2, default=[40, 48], metavar=("V", "U"))
    parser.add_argument("--microbatch", type=int, default=3)
    parser.add_argument("--warper", choices=["native", "fast", "both"], default="native")
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--forward-rtol", type=float, default=1e-5)
    parser.add_argument("--gradient-rtol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite an existing report: {args.out}")

    relevant_paths = [
        Path(__file__), ROOT / "scripts/jrm_paired_operator.py",
        ROOT / "scripts/jrm_fast_warp.py", JRM / "src/physics/physics.py",
        JRM / "src/physics/composed_physics.py", JRM / "src/utils/creator_utils.py",
        JRM / "src/models/rigid_motion_theta.py", JRM / "src/optim/data_fidelity_grad.py",
        JRM / "src/optim/rmsprop_motion_estimation.py",
    ]
    report = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "complete": False,
        "status": "starting", "pid": os.getpid(), "physical_gpu": args.gpu,
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "source_sha256": source_hashes(relevant_paths), "results": [],
        "scope": (
            "FP32 reduced synthetic forward and first-order gradient parity with unchanged "
            "released ExtractorRadonRigidWarper. A fixed random cotangent tests image and "
            "affine VJPs. Motion checks use the released cubic B-spline generator and "
            "translation/rotation RMSprop parameter groups. All optimizers start from "
            "identical empty state; the image RMSprop step is an optimizer sensitivity "
            "probe, not a claim to run the released image solver. No DDIM, prior network, "
            "wavelet, full-size runtime, or final reconstruction quality is assessed."
        ),
    }
    save(args.out, report)
    try:
        if min(args.volumes) < 2 or min(args.batches) < 2 or min(args.detector) < 1:
            raise ValueError("Volumes and batches must be >= 2; detector dimensions must be positive")
        if args.microbatch < 1 or min(args.forward_rtol, args.gradient_rtol) <= 0:
            raise ValueError("Microbatch and tolerances must be positive")
        # Do this before importing torch or anything that could initialize CUDA.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        occupied = competing_pids(args.gpu)
        report["competing_pids_before"] = occupied
        save(args.out, report)
        if occupied and not args.allow_shared:
            raise RuntimeError(f"GPU {args.gpu} is occupied by {occupied}; gate not launched")

        sys.path.insert(0, str(JRM))
        sys.path.insert(0, str(ROOT / "scripts"))
        import torch
        from src.models.rigid_motion_theta import RigidMotionTheta
        from src.physics.composed_physics import ExtractorRadonRigidWarper
        from src.physics.physics import Extractor, RigidWarper
        from src.utils.creator_utils import (
            create_cone_beam_projector, create_volume, motion_pattern_to_theta,
        )
        from jrm_paired_operator import PairedExtractorRadonRigidWarper

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        torch.set_num_threads(4)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda:0")
        report.update(
            torch_version=torch.__version__, cuda_version=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(device), status="running",
            dtype="torch.float32", tf32=False,
            gradient_tolerance_note="Relative L2; maximum absolute error is recorded separately.",
            timing_validity="Numerical checks only; elapsed wall time is not a performance benchmark.",
        )
        relevant_paths.extend(
            module.__file__ for name, module in list(sys.modules.items())
            if name.startswith(("torch_radon", "torch_cubic_spline_grids"))
            and getattr(module, "__file__", None)
        )
        report["source_sha256"] = source_hashes(relevant_paths)
        warpers = {"native": RigidWarper}
        if args.warper in ("fast", "both"):
            from jrm_fast_warp import FastRigidWarper
            warpers["fast"] = FastRigidWarper
        if args.warper == "fast":
            del warpers["native"]
        save(args.out, report)

        def check_occupancy():
            others = competing_pids(args.gpu)
            if others and not args.allow_shared:
                report["competing_pids_at_stop"] = others
                raise RuntimeError(f"GPU {args.gpu} became occupied by {others}; gate stopped")

        def compare(value, reference, tolerance):
            a, b = value.detach().double(), reference.detach().double()
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            if not finite:
                return {"finite": False, "relative_l2": None, "max_abs": None,
                        "tolerance": tolerance, "passed": False}
            relative = float((a - b).norm() / b.norm().clamp_min(1e-30))
            return {"finite": True, "relative_l2": relative,
                    "max_abs": float((a - b).abs().max()),
                    "reference_l2": float(b.norm()), "tolerance": tolerance,
                    "passed": relative <= tolerance}

        def record(row):
            row["passed"] = all(check["passed"] for check in row["checks"].values())
            report["results"].append(row)
            save(args.out, report)
            print(json.dumps(row, allow_nan=False), flush=True)

        def parameters_vector(model, gradient=False):
            values = [parameter.grad if gradient else parameter
                      for parameter in model.parameters()]
            if any(value is None for value in values):
                raise AssertionError("A spline parameter is missing its gradient")
            return torch.cat([value.detach().flatten() for value in values]).clone()

        def spline_model(batch, control_points):
            model = RigidMotionTheta(n_control_points=control_points.shape[-1],
                                     device=str(device), n_base_angles=batch, n_angles=batch)
            model.set_control_points(control_points.clone())
            return model

        for size in args.volumes:
            for batch in args.batches:
                check_occupancy()
                angles = torch.linspace(0, 2 * torch.pi, batch + 1, device=device)[:-1] + .173
                def make_radon():
                    return create_cone_beam_projector(
                        angles=angles.clone(), volume=create_volume(size=[size] * 3),
                        det_count_u=args.detector[1], det_count_v=args.detector[0],
                        det_spacing_u=1.25, det_spacing_v=1.1,
                        src_dist=120., det_dist=60.,
                    )

                native = ExtractorRadonRigidWarper(Extractor(), make_radon(), RigidWarper())
                candidates = {
                    name: PairedExtractorRadonRigidWarper(
                        Extractor(), make_radon(), warper(), microbatch=args.microbatch,
                    ) for name, warper in warpers.items()
                }
                # Random texture, a smooth object, and noninteger translations make
                # the check sensitive to view pairing and interpolation derivatives.
                axis = torch.linspace(-1, 1, size, device=device)
                zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
                phantom = (.8 * torch.exp(-4 * (xx**2 + 1.3 * yy**2 + .7 * zz**2))
                           + .1 * torch.sin(8 * xx + 3 * yy) - .7)[None, None]
                shared = (phantom + .06 * torch.rand_like(phantom)).detach()
                distinct = (shared.expand(batch, -1, -1, -1, -1).clone()
                            + .08 * torch.randn(batch, 1, size, size, size, device=device))
                phase = torch.linspace(.23, 2.7, batch, device=device)
                pattern = torch.stack([
                    .6 * phase.sin(), .45 * phase.cos(), .35 * (1.7 * phase).sin(),
                    2.1 * phase.cos(), -1.6 * phase.sin(), 1.3 * (1.5 * phase).cos(),
                ], dim=1)
                theta = motion_pattern_to_theta(pattern).detach()
                cotangent = torch.randn(1, 1, batch, *args.detector, device=device)

                def vjp(physics, initial, layout, unnormalize):
                    image = initial.clone().detach().requires_grad_(True)
                    affine = theta.clone().detach().requires_grad_(True)
                    expanded = image.expand(batch, -1, -1, -1, -1) if layout == "shared" else image
                    # Cover the optional angles fallback as well as explicit angles.
                    angles_arg = None if layout == "distinct" and not unnormalize else angles
                    prediction = physics.transform(expanded, affine, angles_arg, unnormalize)
                    if tuple(prediction.shape) != tuple(cotangent.shape):
                        raise AssertionError(f"Unexpected projection shape {tuple(prediction.shape)}")
                    image_grad, affine_grad = torch.autograd.grad(
                        (prediction * cotangent).sum(), (image, affine),
                    )
                    return tuple(t.detach().clone() for t in (prediction, image_grad, affine_grad))

                for layout, initial in (("shared", shared), ("distinct", distinct)):
                    for unnormalize in (False, True):
                        reference = vjp(native, initial, layout, unnormalize)
                        for name, accelerated in candidates.items():
                            check_occupancy()
                            actual = vjp(accelerated, initial, layout, unnormalize)
                            record({
                                "test": "arbitrary_cotangent", "volume": [size] * 3,
                                "batch": batch, "layout": layout, "unnormalize": unnormalize,
                                "warper": name, "microbatch": args.microbatch,
                                "angles_argument": "default" if layout == "distinct" and not unnormalize else "explicit",
                                "checks": {
                                    key: compare(a, b, args.forward_rtol if key == "forward" else args.gradient_rtol)
                                    for key, a, b in zip(("forward", "image_gradient", "affine_gradient"), actual, reference)
                                },
                            })

                with torch.no_grad():
                    initial_prediction = native.transform(
                        shared.expand(batch, -1, -1, -1, -1), theta, angles, True,
                    )
                    target = initial_prediction + .03 * torch.randn_like(initial_prediction)
                    weight = .5 + torch.rand_like(target)
                    x_star = shared + .01 * torch.randn_like(shared)
                    cp_phase = torch.linspace(.1, 3., 8, device=device)
                    control_points = torch.stack([
                        .55 * (cp_phase + .2 * k).sin() if k < 3
                        else 1.7 * (cp_phase + .2 * k).cos() for k in range(6)
                    ])

                def optimizer_step(physics, mode):
                    image = shared.clone().detach().requires_grad_(mode == "image")
                    if mode == "motion":
                        model = spline_model(batch, control_points)
                        names = ("tx_splines", "ty_splines", "tz_splines",
                                 "rx_splines", "ry_splines", "rz_splines")
                        groups = [
                            {"params": [p for name in names[:3] for p in getattr(model, name).parameters()], "lr": .001},
                            {"params": [p for name in names[3:] for p in getattr(model, name).parameters()], "lr": .0005},
                        ]
                        optimizer = torch.optim.RMSprop(groups)
                        before = parameters_vector(model)
                        affine = motion_pattern_to_theta(model(None, sub_sample=True))
                    else:
                        optimizer = torch.optim.RMSprop([image], lr=.001)
                        before = image.detach().flatten().clone()
                        affine = theta
                    assert len(optimizer.state) == 0
                    optimizer.zero_grad()
                    prediction = physics.transform(
                        image.expand(batch, -1, -1, -1, -1), affine, angles, True,
                    )
                    loss = ((prediction - target).square() * weight).mean()
                    if mode == "image":
                        loss = loss + (x_star - image).square().mean()
                    loss.backward()
                    gradient = parameters_vector(model, gradient=True) if mode == "motion" else image.grad.detach().flatten().clone()
                    optimizer.step()
                    after = parameters_vector(model) if mode == "motion" else image.detach().flatten().clone()
                    state = torch.cat([optimizer.state[p]["square_avg"].flatten()
                                       for group in optimizer.param_groups for p in group["params"]]).detach().clone()
                    return {
                        "forward": prediction.detach().clone(), "loss": loss.detach().clone(),
                        "gradient": gradient, "parameter_after_step": after,
                        "update": after - before, "rmsprop_square_avg": state,
                    }

                for mode in ("image", "motion"):
                    reference = optimizer_step(native, mode)
                    for name, accelerated in candidates.items():
                        check_occupancy()
                        actual = optimizer_step(accelerated, mode)
                        record({
                            "test": "fresh_rmsprop_step", "mode": mode,
                            "volume": [size] * 3, "batch": batch, "warper": name,
                            "microbatch": args.microbatch, "initial_optimizer_state": "empty",
                            "gradient_parameters": "cubic_bspline_control_points" if mode == "motion" else "shared_image",
                            "checks": {
                                key: compare(value, reference[key], args.forward_rtol
                                             if key in ("forward", "loss") else args.gradient_rtol)
                                for key, value in actual.items()
                            },
                        })
                del native, candidates
                torch.cuda.synchronize()

        check_occupancy()
        report["competing_pids_after"] = competing_pids(args.gpu)
        report["complete"] = True
        report["passed"] = all(row["passed"] for row in report["results"])
        report["status"] = "passed" if report["passed"] else "failed"
        report["checks_run"] = sum(len(row["checks"]) for row in report["results"])
        report["checks_failed"] = sum(not check["passed"] for row in report["results"]
                                      for check in row["checks"].values())
        report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        save(args.out, report)
        print(json.dumps({key: report[key] for key in ("status", "checks_run", "checks_failed")}), flush=True)
        return 0 if report["passed"] else 1
    except Exception as exc:
        report.update(status="error", passed=False, error_type=type(exc).__name__,
                      error=str(exc), traceback=traceback.format_exc(),
                      finished=time.strftime("%Y-%m-%d %H:%M:%S %z"))
        save(args.out, report)
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
