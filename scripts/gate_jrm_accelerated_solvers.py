"""Run unchanged native JRM image/motion solvers with native and paired fast physics.

Numerical gate only: 32^3, 12 views, two logical batches of six, two optimizer
iterations. This exercises the original retained spline graph and solver reset.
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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    paths = [Path(__file__), ROOT / "scripts/gate_jrm_accelerated_operator.py",
             ROOT / "scripts/jrm_paired_operator.py", ROOT / "scripts/jrm_fast_warp.py"]
    paths += [JRM / "src" / name for name in (
        "physics/physics.py", "physics/composed_physics.py", "utils/creator_utils.py",
        "models/rigid_motion_theta.py", "optim/rmsprop_x_estimation.py",
        "optim/data_fidelity_grad.py", "optim/rmsprop_motion_estimation.py")]
    report = dict(complete=False, passed=False, results=[], physical_gpu=args.gpu,
                  allow_shared=args.allow_shared, source_sha256=source_hashes(paths),
                  scope="Original solve() methods; FP32 32^3, 12 views, batch 6, iteration 2; numerical parity, no runtime claim.")
    save(args.out, report)
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

        def check_occupancy():
            others = competing_pids(args.gpu)
            report["competing_pids"] = others
            if others and not args.allow_shared:
                raise RuntimeError(f"GPU {args.gpu} occupied by {others}; not running solvers")

        check_occupancy()  # Must precede CUDA imports/initialization.
        sys.path.insert(0, str(JRM))
        import torch
        from src.physics.composed_physics import ExtractorRadonRigidWarper
        from src.physics.physics import Extractor, RigidWarper
        from src.utils.creator_utils import create_volume, create_cone_beam_projector, motion_pattern_to_theta
        from src.models.rigid_motion_theta import RigidMotionTheta
        from src.optim.data_fidelity_grad import JRMDataFidelity
        from src.optim.rmsprop_x_estimation import RMSpropXEstimator
        from src.optim.rmsprop_motion_estimation import RMSpropMotionEstimator
        from jrm_paired_operator import PairedExtractorRadonRigidWarper
        from jrm_fast_warp import FastRigidWarper
        torch.set_num_threads(4)
        torch.manual_seed(20260909)
        torch.backends.cuda.matmul.allow_tf32 = False
        angles = torch.arange(12, device="cuda", dtype=torch.float32) * (2 * torch.pi / 12) + .173
        x = .4 * torch.rand(1, 1, 32, 32, 32, device="cuda") - .5
        prior = x + .01 * torch.randn_like(x)
        cp = .4 * torch.sin(torch.arange(48, device="cuda").reshape(6, 8) * .37)

        def model():
            result = RigidMotionTheta(8, device="cuda", n_base_angles=12, n_angles=12)
            result.set_control_points(cp.clone())
            return result

        def physics(fast):
            radon = create_cone_beam_projector(angles=angles.clone(), volume=create_volume(size=[32] * 3),
                                             det_count_u=48, det_count_v=40, src_dist=120., det_dist=60.)
            return (PairedExtractorRadonRigidWarper(Extractor(), radon, FastRigidWarper(), microbatch=3)
                    if fast else ExtractorRadonRigidWarper(Extractor(), radon, RigidWarper()))

        native, accelerated = physics(False), physics(True)
        with torch.no_grad():
            theta = motion_pattern_to_theta(model()(None, sub_sample=True)).detach()
            target = native.transform(x.expand(12, -1, -1, -1, -1), theta, angles, True)
            target = target + .03 * torch.randn_like(target)
            weight = .5 + torch.rand_like(target)
        paths += [module.__file__ for name, module in list(sys.modules.items())
                  if name.startswith(("torch_radon", "torch_cubic_spline_grids")) and getattr(module, "__file__", None)]
        report.update(source_sha256=source_hashes(paths), torch_version=torch.__version__,
                      cuda_version=torch.version.cuda, gpu_name=torch.cuda.get_device_name(), rtol=1e-4)

        def record(name, value, reference, initial=None):
            a, b = value.detach().double(), reference.detach().double()
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            row = dict(test=name, finite=finite, passed=False)
            if finite:
                row.update(relative_l2=float((a - b).norm() / b.norm().clamp_min(1e-30)),
                           max_abs=float((a - b).abs().max()))
                row["passed"] = row["relative_l2"] <= 1e-4
                if initial is not None:
                    row["update_relative_l2"] = float((a - b).norm() / (b - initial.double()).norm().clamp_min(1e-30))
                    row["passed"] &= row["update_relative_l2"] <= 1e-4
            report["results"].append(row)
            save(args.out, report)
            print(row, flush=True)

        for tau in (0., 10000.):
            outputs = []
            for operator in (native, accelerated):
                check_occupancy()
                fidelity = JRMDataFidelity(operator, weight, angles, angle_batch_size=6)
                outputs.append(RMSpropXEstimator(fidelity, lr=.001).solve(x, theta, target, prior, tau, iteration=2))
            record(f"image_solve_tau_{tau:g}", outputs[1], outputs[0], x)
        outputs = []
        for operator in (native, accelerated):
            check_occupancy()
            estimator = RMSpropMotionEstimator(operator, model(), (.001, .0005), weight, angles, angle_batch_size=6)
            final_theta, dense_motion = estimator.solve(x, target, iteration=2)
            outputs.append((final_theta, dense_motion, estimator.cps.detach().clone()))
            assert not estimator.optimizer.state, "Released motion solver must reset RMSprop state"
            assert torch.equal(estimator.motion_pattern_generator.get_control_points(), estimator.cps)
        for index, name in enumerate(("motion_theta", "motion_dense_120", "motion_cps")):
            record(name, outputs[1][index], outputs[0][index], cp if index == 2 else None)
        check_occupancy()
        report.update(complete=True, passed=all(row["passed"] for row in report["results"]))
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:
        report.update(status="error", error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    save(args.out, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
