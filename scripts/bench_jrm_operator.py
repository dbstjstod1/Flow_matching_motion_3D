"""Compare native and paired JRM operators at the unchanged logical batch size.

Default: one 36-view chunk of real p00 data at 224^3 and 500x700 detector.
This measures operator/loss/gradient passes, not complete patient inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
JRM = ROOT / "refs/jrm-adm"
sys.path.insert(0, str(JRM))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--views", type=int, default=36)
    ap.add_argument("--batch", type=int, default=36)
    ap.add_argument("--microbatch", type=int, default=36)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--modes", nargs="+", choices=["image", "motion"], default=["image", "motion"])
    ap.add_argument("--variants", nargs="+", choices=["native", "paired", "paired_fast"],
                    default=["native", "paired"])
    ap.add_argument("--wait-idle", type=float, default=0, help="Maximum seconds to wait for a free GPU")
    ap.add_argument("--allow-shared", action="store_true", help="Explicit exploratory measurement; time is not an isolated speedup")
    args = ap.parse_args()
    assert args.batch > 0 and 0 < args.views <= 360 and args.views % args.batch == 0
    assert args.repeats > 0 and args.microbatch > 0 and args.wait_idle >= 0
    assert args.variants[0] == "native"
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    def peers():
        value = subprocess.check_output([
            "nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid",
            "--format=csv,noheader,nounits"], text=True)
        return sorted({int(p.strip()) for p in value.splitlines()
                       if p.strip().isdigit()} - {os.getpid()})

    wait_start = time.monotonic()
    while peers() and not args.allow_shared:
        if time.monotonic()-wait_start >= args.wait_idle:
            raise RuntimeError("GPU occupied; no measurement launched. Use --wait-idle to wait.")
        time.sleep(max(0, min(5, args.wait_idle - (time.monotonic()-wait_start))))

    import torch
    from src.physics.physics import Extractor, RigidWarper
    from src.physics.composed_physics import ExtractorRadonRigidWarper
    from src.utils.creator_utils import create_cone_beam_projector, create_volume
    from jrm_paired_operator import PairedExtractorRadonRigidWarper
    if "paired_fast" in args.variants:
        from jrm_fast_warp import FastRigidWarper

    torch.set_num_threads(4)
    torch.manual_seed(42)
    case = torch.load(JRM / "data/ours_cohort/p00.pt", map_location="cpu", weights_only=False, mmap=True)
    recon = torch.load(JRM / "data/recon_ours_v2/p00_result.pt", map_location="cpu", weights_only=False, mmap=True)
    x = (recon["x_est"].cuda() / (0.0193 * 3) * 2 - 1).detach()
    theta = recon["thetas_est"][:args.views].cuda().detach()
    angles = case["angles"][:args.views].cuda()
    y, w = (case[k][:, :, :args.views].cuda() for k in ("b", "yi"))
    star = (x + .01).clamp(-1, 1).detach()
    det = case["det"]

    def make_operator(name):
        radon = create_cone_beam_projector(
            angles=angles, volume=create_volume(size=list(x.shape[2:])),
            det_count_u=det["nu"], det_count_v=det["nv"],
            det_spacing_u=det["du"], det_spacing_v=det["dv"],
            src_dist=det["src_dist"], det_dist=det["det_dist"])
        if name == "native":
            return ExtractorRadonRigidWarper(Extractor(), radon, RigidWarper())
        warper = FastRigidWarper() if name == "paired_fast" else RigidWarper()
        return PairedExtractorRadonRigidWarper(Extractor(), radon, warper, microbatch=args.microbatch)

    operators = {name: make_operator(name) for name in args.variants}
    sources = [Path(__file__), ROOT / "scripts/jrm_paired_operator.py",
               JRM / "src/physics/physics.py", JRM / "src/physics/composed_physics.py"]
    if "paired_fast" in args.variants:
        sources.append(ROOT / "scripts/jrm_fast_warp.py")
    report = dict(started=time.strftime("%Y-%m-%d %H:%M:%S %z"), complete=False,
                  physical_gpu=args.gpu, pid=os.getpid(), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  volume=list(x.shape[2:]), views=args.views, logical_batch=args.batch,
                  operator_microbatch=args.microbatch, detector=det, repeats=args.repeats,
                  loss="Unchanged chunk mean WLS; image additionally tau=10000, synthetic prior clamp(x+.01).",
                  scope="Operator+loss+backward only; excludes spline, optimizer, prior network, DDIM, full sampler. GPU occupancy sampled at pass boundaries.",
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sources if p.exists()},
                  contention_pids=peers(), samples=[], summaries=[])
    save(args.out, report)

    def observe():
        other = peers()
        report["contention_pids"] = sorted(set(report["contention_pids"]) | set(other))
        if other and not args.allow_shared:
            raise RuntimeError(f"GPU contention detected: {other}")

    def run(operator, mode):
        xx = x.detach().requires_grad_(mode == "image")
        tt = theta.detach().requires_grad_(mode == "motion")
        predictions = []
        loss_sum = torch.zeros((), device=x.device)
        torch.cuda.synchronize()
        initial_memory = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for lo in range(0, args.views, args.batch):
            hi = lo + args.batch
            pred = operator.transform(xx.expand(args.batch, -1, -1, -1, -1), tt[lo:hi], angles[lo:hi], True)
            loss = ((pred-y[:, :, lo:hi])**2*w[:, :, lo:hi]).mean()
            if mode == "image":
                loss = loss + 10000. * ((xx-star)**2).mean()
            loss.backward()
            loss_sum += loss.detach()
            predictions.append(pred.detach())
            del pred, loss
        torch.cuda.synchronize()
        timing = dict(seconds=time.perf_counter()-start,
                      incremental_peak_gib=(torch.cuda.max_memory_allocated()-initial_memory)/2**30)
        grad = xx.grad if mode == "image" else tt.grad
        return timing, torch.cat(predictions, 2), grad, float(loss_sum)

    def error(value, base):
        a, b = value.double(), base.double()
        return dict(relative_l2=float((a-b).norm()/b.norm().clamp_min(1e-30)),
                    max_abs=float((a-b).abs().max()))

    try:
        for mode in args.modes:
            for operator in operators.values():
                observe()
                run(operator, mode)
                observe()
            baseline = None
            for repeat in range(args.repeats):
                order = args.variants if repeat % 2 == 0 else list(reversed(args.variants))
                for name in order:
                    observe()
                    timing, prediction, grad, loss = run(operators[name], mode)
                    observe()
                    if baseline is None:
                        assert name == "native"
                        baseline = prediction, grad
                    errors = dict(prediction=error(prediction, baseline[0]), gradient=error(grad, baseline[1]))
                    passed = errors["prediction"]["relative_l2"] < 1e-6 and errors["gradient"]["relative_l2"] < 1e-4
                    row = dict(mode=mode, variant=name, repeat=repeat, loss=loss,
                               numerical_pass=passed, errors=errors, **timing)
                    report["samples"].append(row)
                    save(args.out, report)
                    print(json.dumps(row), flush=True)
                    if not passed:
                        raise AssertionError(f"Numerical check failed for {mode}/{name}")
                    del prediction, grad
            for name in args.variants:
                samples = [s for s in report["samples"] if s["mode"] == mode and s["variant"] == name]
                report["summaries"].append(dict(mode=mode, variant=name,
                    median_seconds=statistics.median(s["seconds"] for s in samples),
                    max_gradient_relative_l2=max(s["errors"]["gradient"]["relative_l2"] for s in samples)))
            del baseline
        report.update(complete=True, status="complete")
    except BaseException as exc:
        report.update(status="interrupted_or_failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["isolated_boundary_checks"] = not report["contention_pids"]
        report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        save(args.out, report)


if __name__ == "__main__":
    main()
