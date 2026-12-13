"""Measure full-size JRM spline-gradient/RMSprop parity at saved p00 control points.

Uses the first 36 of 360 views, the saved 224^3 image, and one fresh motion
RMSprop step. Numerical failures are recorded without stopping other variants.
"""
import argparse
import os
from pathlib import Path
import sys
import traceback
from gate_jrm_accelerated_operator import ROOT, JRM, competing_pids, save, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--allow-shared", action="store_true")
    parser.add_argument("--include-paired-native", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    paths = [Path(__file__), ROOT / "scripts/gate_jrm_accelerated_operator.py",
             ROOT / "scripts/jrm_paired_operator.py", ROOT / "scripts/jrm_fast_warp.py"]
    paths += [JRM / "src" / name for name in (
        "physics/physics.py", "physics/composed_physics.py", "utils/creator_utils.py",
        "models/rigid_motion_theta.py", "optim/rmsprop_motion_estimation.py")]
    report = dict(complete=False, passed=False, physical_gpu=args.gpu, results=[],
                  source_sha256=source_hashes(paths), allow_shared=args.allow_shared,
                  scope="One fresh RMSprop step at saved p00 state; first 36 views, 30 CP, 360 spline evaluation points; no final inference or timing claim.")
    save(args.out, report)
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

        def occupancy():
            others = competing_pids(args.gpu)
            report["competing_pids"] = others
            if others and not args.allow_shared:
                raise RuntimeError(f"GPU {args.gpu} is occupied by {others}")

        occupancy()
        sys.path.insert(0, str(JRM))
        import torch
        from src.physics.composed_physics import ExtractorRadonRigidWarper
        from src.physics.physics import Extractor, RigidWarper
        from src.utils.creator_utils import create_volume, create_cone_beam_projector, motion_pattern_to_theta
        from src.models.rigid_motion_theta import RigidMotionTheta
        from src.optim.rmsprop_motion_estimation import RMSpropMotionEstimator
        from jrm_paired_operator import PairedExtractorRadonRigidWarper
        from jrm_fast_warp import FastRigidWarper
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        case_path, recon_path = JRM / "data/ours_cohort/p00.pt", JRM / "data/recon_ours_v2/p00_result.pt"
        case = torch.load(case_path, map_location="cpu", weights_only=False, mmap=True)
        recon = torch.load(recon_path, map_location="cpu", weights_only=False, mmap=True)
        assert tuple(recon["cps_est"].shape) == (6, 30)
        x = (recon["x_est"].cuda() / (0.0193 * 3) * 2 - 1).detach()
        cp = recon["cps_est"].cuda().detach()
        angles = case["angles"][:36].cuda()
        target, weight = (case[key][:, :, :36].cuda() for key in ("b", "yi"))
        det = case["det"]
        paths += [module.__file__ for name, module in list(sys.modules.items())
                  if name.startswith(("torch_radon", "torch_cubic_spline_grids")) and getattr(module, "__file__", None)]
        report.update(source_sha256=source_hashes(paths), torch_version=torch.__version__,
                      cuda_version=torch.version.cuda, gpu_name=torch.cuda.get_device_name(),
                      volume=list(x.shape[2:]), cp_shape=list(cp.shape), detector=det,
                      views=36, lr=[.001, .001], rmsprop_initial_state="empty", tf32=False,
                      case=str(case_path), reconstruction=str(recon_path), rtol=1e-4)

        def run(name):
            model = RigidMotionTheta(30, device="cuda", n_base_angles=360, n_angles=360)
            model.set_control_points(cp.clone())
            radon = create_cone_beam_projector(
                angles=angles.clone(), volume=create_volume(size=list(x.shape[2:])),
                det_count_u=det["nu"], det_count_v=det["nv"], det_spacing_u=det["du"],
                det_spacing_v=det["dv"], src_dist=det["src_dist"], det_dist=det["det_dist"])
            operator = (ExtractorRadonRigidWarper(Extractor(), radon, RigidWarper()) if name == "native"
                        else PairedExtractorRadonRigidWarper(Extractor(), radon,
                             FastRigidWarper() if name == "paired_fast" else RigidWarper(),
                             microbatch=6 if name == "paired_fast" else 36))
            estimator = RMSpropMotionEstimator(operator, model, (.001, .001), weight, angles, angle_batch_size=36)
            optimizer = estimator.optimizer
            assert not optimizer.state
            optimizer.zero_grad()
            theta = motion_pattern_to_theta(model(None, sub_sample=True))[:36]
            theta.retain_grad()
            prediction = operator.transform(x.expand(36, -1, -1, -1, -1), theta, angles, True)
            loss = ((prediction - target).square() * weight).mean()
            loss.backward()
            gradient = torch.cat([parameter.grad.detach().reshape(1, -1) for parameter in model.parameters()])
            optimizer.step()
            after = model.get_control_points().detach()
            result = {"forward": prediction, "cps_gradient": gradient, "affine_gradient": theta.grad,
                      "cps_after_step": after, "cps_update": after - cp,
                      "square_avg": torch.cat([optimizer.state[p]["square_avg"].reshape(1, -1)
                                     for group in optimizer.param_groups for p in group["params"]])}
            return float(loss.detach()), {key: value.detach().cpu().clone() for key, value in result.items()}

        def compare(a, b):
            a, b = a.double(), b.double()
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            if not finite:
                return dict(finite=False, passed=False)
            relative = float((a - b).norm() / b.norm().clamp_min(1e-30))
            return dict(finite=True, relative_l2=relative, max_abs=float((a - b).abs().max()),
                        reference_l2=float(b.norm()), sign_flip_count=int(((a * b) < 0).sum()),
                        sign_disagreement_count=int((a.sign() != b.sign()).sum()),
                        reference_nonzero_count=int((b != 0).sum()), passed=relative <= 1e-4)

        reference = None
        variants = ["native", "paired_fast"] + (["paired_native"] if args.include_paired_native else [])
        for name in variants:
            occupancy()
            loss, values = run(name)
            if reference is None:
                reference = values
            checks = {key: compare(value, reference[key]) for key, value in values.items()}
            row = dict(variant=name, loss=loss, checks=checks, passed=all(c["passed"] for c in checks.values()))
            report["results"].append(row)
            save(args.out, report)
            print(row, flush=True)
            torch.cuda.synchronize()
        occupancy()
        report.update(complete=True, passed=all(row["passed"] for row in report["results"]))
        report["status"] = "passed" if report["passed"] else "numerical_mismatch"
    except Exception as exc:
        report.update(status="error", error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    save(args.out, report)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
