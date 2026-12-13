"""Compare affine-gradient reductions on actual p00 224^3 grid gradients.

The FP64 reference sums the captured FP32 grid gradient against the original
FP32 coordinate values promoted to FP64.  It isolates reduction accuracy from
forward interpolation, projector, and coordinate discretization changes.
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


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def error(value, reference):
    a, b = value.double(), reference.double()
    return {"relative_l2": float((a - b).norm() / b.norm().clamp_min(1e-30)),
            "max_abs": float((a - b).abs().max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--start-view", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--allow-shared", action="store_true", help="Numerical diagnosis only; timings become exploratory")
    args = ap.parse_args()
    assert args.batch > 0 and 0 <= args.start_view < args.start_view + args.batch <= 360
    assert args.repeats > 0
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    observed_peers = set()

    def guard():
        value = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu),
            "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
        peers = sorted({int(p.strip()) for p in value.splitlines()
                        if p.strip().isdigit()} - {os.getpid()})
        observed_peers.update(peers)
        if peers and not args.allow_shared:
            raise RuntimeError(f"GPU {args.gpu} occupied by {peers}; stopping diagnostic")

    guard()  # No CUDA context or input transfer before the occupancy check.
    import torch
    import torch.nn.functional as F
    from src.physics.physics import Extractor
    from src.utils.creator_utils import create_cone_beam_projector, create_volume
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    case = torch.load(JRM / "data/ours_cohort/p00.pt", map_location="cpu", weights_only=False, mmap=True)
    recon = torch.load(JRM / "data/recon_ours_v2/p00_result.pt", map_location="cpu", weights_only=False, mmap=True)
    sl = slice(args.start_view, args.start_view + args.batch)
    x = (recon["x_est"].cuda() / (0.0193 * 3) * 2 - 1).detach()
    theta = recon["thetas_est"][sl].cuda().detach().requires_grad_()
    angles = case["angles"][sl].cuda()
    target, weight = (case[k][:, :, sl].cuda() for k in ("b", "yi"))
    det = case["det"]
    radon = create_cone_beam_projector(angles=angles, volume=create_volume(size=list(x.shape[2:])),
        det_count_u=det["nu"], det_count_v=det["nv"], det_spacing_u=det["du"],
        det_spacing_v=det["dv"], src_dist=det["src_dist"], det_dist=det["det_dist"])
    size = (args.batch, 1, *x.shape[2:])
    depth, height, width = size[2:]
    normalized = theta.clone()
    normalized[:, :, 3] = 2 * normalized[:, :, 3] / theta.new_tensor([width - 1, height - 1, depth - 1])
    grid = F.affine_grid(normalized, size, align_corners=False)
    captured = {}
    grid.register_hook(lambda grad: captured.update(grad_grid=grad.detach()))
    mu = (x.expand(size) + 1) * (0.0193 * 3) / 2
    warped = F.grid_sample(mu, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    prediction = Extractor().transform(radon.transform(warped, angles))
    loss = ((prediction - target).square() * weight).mean() * (args.batch / 36)
    loss.backward()
    torch.cuda.synchronize()
    grad = captured["grad_grid"]
    del warped, grid, mu, prediction, loss, normalized
    guard()

    # Match ATen's separate multiply and divide, including their FP32 rounding.
    coords = [torch.linspace(-1, 1, n, device=grad.device, dtype=grad.dtype) * (n - 1) / n
              if n > 1 else grad.new_zeros(1) for n in (width, height, depth)]
    old_coords = [torch.linspace(-1, 1, n, device=grad.device, dtype=grad.dtype) * ((n - 1) / n)
                 if n > 1 else grad.new_zeros(1) for n in (width, height, depth)]

    def marginal(dtype=torch.float32, coordinates=coords):
        ax, ay, az = (grad.sum(dim=dims, dtype=dtype) for dims in ((1, 2), (1, 3), (2, 3)))
        moments = [(a * c.to(dtype)[None, :, None]).sum(1)
                   for a, c in zip((ax, ay, az), coordinates)]
        return torch.stack((*moments, ax.sum(1)), dim=-1)

    base = grad.new_empty((1, depth, height, width, 4))
    base[..., 0] = coords[0]
    base[..., 1] = coords[1][:, None]
    base[..., 2] = coords[2][:, None, None]
    base[..., 3] = 1
    base = base.view(1, -1, 4).expand(args.batch, -1, -1)
    operations = {
        "native_fp32": lambda: torch.ops.aten.affine_grid_generator_backward(grad, size, False),
        "cached_base_fp32": lambda: torch.bmm(base.transpose(1, 2), grad.reshape(args.batch, -1, 3)).transpose(1, 2),
        "marginal_current_fp32": lambda: marginal(coordinates=old_coords),
        "marginal_aten_coords_fp32": marginal,
        "reference_fp64": lambda: marginal(dtype=torch.float64),
    }
    report = dict(complete=False, physical_gpu=args.gpu, gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, cuda=torch.version.cuda, tf32=False, size=list(size),
        start_view=args.start_view, pid=os.getpid(), repeats=args.repeats,
        allow_shared=args.allow_shared, contention_pids=sorted(observed_peers),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reference="FP64 marginal reductions of actual FP32 grad_grid; ATen FP32 coordinates cast to FP64",
        warning="Batch 1 uses GEMM; batches >1 use BGEMM and may accumulate differently.", results={})
    save(args.out, report)
    values = {}
    try:
        for name, operation in operations.items():
            guard()
            operation()
            torch.cuda.synchronize()
            seconds = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                value = operation()
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - start)
            values[name] = value.detach().cpu()
            report["results"][name] = dict(seconds=seconds, median_seconds=statistics.median(seconds))
            guard()
            save(args.out, report)
        for name, value in values.items():
            report["results"][name].update(vs_native=error(value, values["native_fp32"]),
                vs_reference=error(value, values["reference_fp64"]), gradient=value.tolist())
        report["complete"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["contention_pids"] = sorted(observed_peers)
        report["isolated_boundary_checks"] = not observed_peers
        save(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
