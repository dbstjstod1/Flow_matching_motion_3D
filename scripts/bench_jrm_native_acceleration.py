"""Measure native JRM physics microbatches without changing the estimator.

Uses a saved p00 reconstruction and its original measurements. All 360 views,
the 224^3 volume, FP32 projector, and warp remain unchanged. Multiplying each
microbatch loss by B/36 preserves the released B=36 summed-mean objective,
including its repeated quadratic prior. This is a component benchmark, not a
complete sampler or a claim of final reconstruction equivalence.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JRM = ROOT / "refs/jrm-adm"
sys.path.insert(0, str(JRM))

import torch
from src.physics.physics import Extractor, RigidWarper
from src.utils.creator_utils import create_cone_beam_projector, create_volume


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def error(value, reference):
    a, b = value.double(), reference.double()
    return {"relative_l2": float((a-b).norm() / b.norm().clamp_min(1e-30)),
            "max_abs": float((a-b).abs().max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=1, help="Physical GPU index; refuse competing compute jobs")
    ap.add_argument("--batches", type=int, nargs="+", default=[36, 12, 6, 1])
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    assert args.batches[0] == 36 and all(360 % b == 0 for b in args.batches)
    assert args.repeats > 0
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    def competing_pids():
        output = subprocess.check_output([
            "nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid",
            "--format=csv,noheader,nounits"], text=True)
        return sorted({int(p.strip()) for p in output.splitlines()
                       if p.strip().isdigit()} - {os.getpid()})

    others = competing_pids()
    if others:
        raise RuntimeError(f"GPU {args.gpu} is occupied by {others}; no benchmark launched.")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = "cuda:0"
    case_path = JRM / "data/ours_cohort/p00.pt"
    recon_path = JRM / "data/recon_ours_v2/p00_result.pt"
    case = torch.load(case_path, map_location="cpu", weights_only=False, mmap=True)
    recon = torch.load(recon_path, map_location="cpu", weights_only=False, mmap=True)
    x = (recon["x_est"].to(device) / (0.0193 * 3) * 2 - 1).detach()
    theta = recon["thetas_est"].to(device).detach()
    angles = case["angles"].to(device)
    target, weight = case["b"].to(device), case["yi"].to(device)
    assert tuple(x.shape) == (1, 1, 224, 224, 224)
    assert tuple(theta.shape) == (360, 3, 4)
    xstar = (x + .01).clamp(-1, 1).detach()
    det = case["det"]
    radon = create_cone_beam_projector(
        angles=angles, volume=create_volume(size=list(x.shape[2:])),
        det_count_u=det["nu"], det_count_v=det["nv"],
        det_spacing_u=det["du"], det_spacing_v=det["dv"],
        src_dist=det["src_dist"], det_dist=det["det_dist"])
    warp, extract = RigidWarper(), Extractor()
    source_paths = [JRM / "src/physics/physics.py", JRM / "src/physics/composed_physics.py",
                    JRM / "src/optim/data_fidelity_grad.py",
                    JRM / "src/optim/rmsprop_motion_estimation.py", Path(__file__)]
    report = dict(
        started=time.strftime("%Y-%m-%d %H:%M:%S %z"), complete=False,
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), physical_gpu=args.gpu, pid=os.getpid(),
        gpu_inventory=subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv"], text=True),
        case=str(case_path.relative_to(ROOT)), reconstruction=str(recon_path.relative_to(ROOT)),
        volume=list(x.shape[2:]), views=len(angles), detector=det,
        repeats=args.repeats, batches=args.batches, baseline_batch=36,
        normalization="Each chunk's entire loss multiplied by B/36; optimizer step remains once per 360 views.",
        image_prior_tau=10000., dtype=str(x.dtype),
        scope="Full-view image/affine-gradient passes at one saved state; excludes spline generator, RMSprop, prior network, wavelets and DDIM. Warmup one chunk per shape and gradient mode. CUDA events time components; synchronized wall time excludes result comparison/copies.",
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in source_paths}, results=[])
    save(args.out, report)

    def check_contention():
        others = competing_pids()
        if others:
            report.update(status="stopped_gpu_contention", complete=False,
                          competing_compute_pids=others,
                          timing_validity="Discard interrupted pass; earlier passes passed boundary occupancy checks.")
            save(args.out, report)
            raise RuntimeError(f"GPU {args.gpu} became occupied by {others}; stopping benchmark.")

    def sweep(batch, mode, warmup=False):
        xx = x.detach().requires_grad_(mode == "image")
        tt = theta.detach().requires_grad_(mode == "motion")
        event_rows, predictions = [], []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        total_loss = 0.
        for lo in range(0, batch if warmup else len(angles), batch):
            hi = lo + batch
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            ev[0].record()
            expanded = xx.expand(batch, -1, -1, -1, -1)
            # Same operation order as ExtractorRadonRigidWarper.transform.
            mu = (expanded + 1) * (0.0193 * 3) / 2
            warped = warp.transform(mu, tt[lo:hi])
            ev[1].record()
            projected = radon.transform(warped, angles[lo:hi])
            ev[2].record()
            pred = extract.transform(projected)
            loss = ((pred-target[:, :, lo:hi])**2 * weight[:, :, lo:hi]).mean()
            if mode == "image":
                loss = loss + 10000. * ((xstar-xx)**2).mean()
            loss = loss * (batch / 36.)
            ev[3].record()
            total_loss += loss.item()  # Match the released per-chunk host sync.
            loss.backward()
            ev[4].record()
            predictions.append(pred.detach())
            event_rows.append(ev)
            del expanded, mu, warped, projected, pred, loss
        torch.cuda.synchronize()
        wall = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated() / 2**30
        timings = {key: sum(e[i].elapsed_time(e[i+1]) for e in event_rows) / 1000
                   for i, key in enumerate(("unnormalize_warp_s", "projection_s", "loss_s", "backward_s"))}
        grad = (xx.grad if mode == "image" else tt.grad).detach().cpu()
        prediction = torch.cat(predictions, dim=2).cpu()
        return dict(wall_s=wall, peak_allocated_gib=peak, loss=total_loss, **timings), grad, prediction

    for mode in ("image", "motion"):
        base_grad = base_prediction = None
        for batch in args.batches:
            check_contention()
            sweep(batch, mode, warmup=True)
            samples, checks = [], []
            for repeat in range(args.repeats):
                check_contention()
                timing, grad, prediction = sweep(batch, mode)
                check_contention()
                if base_grad is None:
                    base_grad, base_prediction = grad, prediction
                checks.append({"gradient": error(grad, base_grad),
                               "prediction": error(prediction, base_prediction)})
                samples.append(timing)
                print(json.dumps(dict(mode=mode, batch=batch, repeat=repeat,
                                      timing=timing, checks=checks[-1])), flush=True)
                del grad, prediction
            medians = {key: statistics.median(s[key] for s in samples) for key in samples[0]}
            row = dict(mode=mode, batch=batch, samples=samples, checks=checks, median=medians)
            report["results"].append(row)
            save(args.out, report)
        del base_grad, base_prediction
    report["complete"] = True
    report["status"] = "complete"
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    save(args.out, report)


if __name__ == "__main__":
    main()
