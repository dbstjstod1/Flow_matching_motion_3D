"""Read-only local image-gradient diagnostic for the clinical half-fan arc.

This does not reconstruct, change inference, or establish clinical accuracy.
At fixed saved geometry, compare the deployed image gradient with independent
central finite differences of the *same* raw measured-ray MSE. A third slope,
2 <A(x)-y, A(d)> / N, exploits the fixed-geometry forward model's linearity and
helps separate finite-difference roundoff from an approximate adjoint.

Default: final full DC image/P, all views, a smooth annulus at the first native
detector sample's tangent radius, network axial slice 152, physical mu steps
0.001 and 0.0003. Perturbations are deliberately NOT clipped: clipping would
test a different directional derivative. Optional SF changes only this
process's ADJOINT_MODE and restores it; the Joseph forward pin is untouched.

Run --self-test for a tiny CPU-only algebra/annulus contract check. Production
data evaluation requires a CUDA device selected by the caller.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def annulus(shape, spacing_xyz, center_z, radius_mm, sigma_mm, z_sigma_vox, device):
    """Peak-one Gaussian ring on centered voxel cells, localized in z."""
    depth, height, width = map(int, shape)
    dx, dy, _ = spacing_xyz
    xx = (torch.arange(width, device=device) - (width - 1) / 2) * dx
    yy = (torch.arange(height, device=device) - (height - 1) / 2) * dy
    rho = (yy[:, None].square() + xx[None, :].square()).sqrt()
    xy = torch.exp(-0.5 * ((rho - radius_mm) / sigma_mm).square())
    zz = torch.arange(depth, device=device) - center_z
    z = torch.exp(-0.5 * (zz / z_sigma_vox).square())
    direction = z[:, None, None] * xy[None]
    return direction / direction.max()


def centered_difference(residual_plus, residual_minus, mask, epsilon):
    # Double-precision reduction avoids cancellation of two nearly equal
    # whole-volume scalar losses; forward projections themselves remain fp32.
    plus, minus = residual_plus.double(), residual_minus.double()
    return ((plus.square() - minus.square()) * mask).sum() / (2 * epsilon)


def relative_error(value, reference):
    return abs(value - reference) / max(abs(reference), 1e-12)


def self_test():
    torch.manual_seed(41)
    matrix = torch.randn(9, 7, dtype=torch.float64)
    x = torch.randn(7, dtype=torch.float64, requires_grad=True)
    target, direction = torch.randn(9, dtype=torch.float64), torch.randn(7, dtype=torch.float64)
    mask = torch.tensor([1, 0, 1, 1, 0, 1, 1, 1, 1], dtype=torch.bool)
    residual = matrix @ x - target
    loss = (residual.square() * mask).sum() / mask.sum()
    gradient, = torch.autograd.grad(loss, x)
    analytic = float((2 * residual.detach() * (matrix @ direction) * mask).sum() / mask.sum())
    assert relative_error(float(gradient @ direction), analytic) < 1e-12
    for epsilon in (1e-3, 3e-4):
        fd = float(centered_difference(matrix @ (x.detach() + epsilon * direction) - target,
                                      matrix @ (x.detach() - epsilon * direction) - target,
                                      mask, epsilon) / mask.sum())
        assert relative_error(fd, analytic) < 1e-10
    # A wrong backprojection scale must be detectable by this diagnostic.
    assert relative_error(float((gradient * .8) @ direction), analytic) > .19
    ring = annulus((9, 31, 31), (1, 1, 1), 3, 6, 1, 1, "cpu")
    assert ring.shape == (9, 31, 31) and float(ring.max()) == 1
    assert torch.equal(ring, ring.flip(-1)) and torch.equal(ring, ring.flip(-2))
    assert float(ring[3, 15, 21]) == 1 and ring[3, 15, 15] < .001
    assert ring[3].sum() > ring[2].sum()
    print(json.dumps({"status": "passed", "scope": "CPU algebra and annulus contracts"}))


def run(args):
    from clinical.comparators.common import CaseContext, save_json
    import fm3d.leap_projector as lp

    started = time.monotonic()
    report_path = Path(args.report).resolve()
    source = json.loads(report_path.read_text())
    config = source["provenance"]["config"]
    manifest_path = Path(args.manifest or config["manifest"])
    ctx = CaseContext(source["case_id"], manifest_path, args.device)
    original_mode = lp.ADJOINT_MODE
    try:
        op = copy.copy(ctx.op)
        op.volume_shape_zyx = tuple(source["physics_domain"]["extended_shape"])
        padding = source["physics_domain"]["padding_zyx"]
        if args.image == "final-dc":
            entry = source["outputs"]["full_dc_volume_mu"]
            volume_path = report_path.parent / entry["file"]
            digest = sha256(volume_path)
            if digest != entry["sha256"]:
                raise ValueError("Full DC image no longer matches its report hash")
            volume = torch.from_numpy(np.load(volume_path)).to(args.device)
            image_provenance = {"file": str(volume_path), "sha256": digest}
        else:
            with torch.no_grad():
                volume = op.fdk(ctx.y)
                z, y, x = padding
                d, h, w = ctx.initial_mu.shape
                volume[z:z+d, y:y+h, x:x+w] = ctx.initial_mu
                volume.clamp_(0, source["intensity_mapping"]["mu_max"])
            image_provenance = {"kind": "nominal extended FDK, clipped to inference physical bounds"}
        if tuple(volume.shape) != op.volume_shape_zyx or not torch.isfinite(volume).all():
            raise ValueError("Nonfinite/mismatched full physical image")
        if args.geometry == "estimated":
            entry = source["outputs"]["projection_matrices"]
            matrix_path = report_path.parent / entry["file"]
            digest = sha256(matrix_path)
            if digest != entry["sha256"]:
                raise ValueError("Projection matrices no longer match their report hash")
            matrices = torch.from_numpy(np.load(matrix_path)).to(args.device)
            geometry_provenance = {"file": str(matrix_path), "sha256": digest}
        else:
            matrices = ctx.P_nom
            geometry_provenance = {"kind": "nominal calibrated matrices"}
        if tuple(matrices.shape) != tuple(ctx.P_nom.shape) or not torch.isfinite(matrices).all():
            raise ValueError("Nonfinite/mismatched projection matrices")

        native = op.native_fdk_config
        near_u = (native.center_u - .5) * native.du
        tangent_radius = native.sod * abs(near_u) / math.hypot(native.sdd, near_u)
        radius = tangent_radius if args.radius_mm is None else args.radius_mm
        domain = source["prior_domain"]
        center_z = padding[0] + args.network_z - domain["network_z_offset"] + domain["operator_z_origin"]
        if not 0 <= center_z < volume.shape[0]:
            raise ValueError("Requested network slice is outside the physical image")
        sigma = args.sigma_mm or op.spacing_xyz_mm[0]
        radii = [radius + offset for offset in args.radius_offsets_mm]
        if min(radii) <= 0:
            raise ValueError("All tested ring radii must be positive")
        directions = [annulus(volume.shape, op.spacing_xyz_mm, center_z, r,
                              sigma, args.z_sigma_vox, args.device) for r in radii]
        modes = ["VD", "SF"] if args.sf else ["VD"]
        count = int(ctx.projection_mask.sum())
        if count == 0:
            raise ValueError("No measured valid rays")
        accum = {"loss": 0., "analytic": [0.] * len(radii),
                 "fd": [[0.] * len(args.steps) for _ in radii],
                 "autograd": {mode: [0.] * len(radii) for mode in modes}}
        dx, dy, dz = op.spacing_xyz_mm
        for start in range(0, op.n_views, args.view_batch):
            stop = min(start + args.view_batch, op.n_views)
            grid = op._grid(start, stop, to_native=True)[0].detach()
            p = matrices[None, start:stop].detach()
            target = ctx.y[start:stop]
            mask = ctx.projection_mask[start:stop]

            def project(image):
                canonical = lp.leap_project_3d_batched(image[None, None], p,
                    op.u_coords, op.v_coords, dx=dx, dy=dy, dz=dz)[0]
                return F.grid_sample(canonical[:, None], grid, mode="bilinear",
                                     padding_mode="zeros", align_corners=False)[:, 0]

            for mode in modes:
                lp.ADJOINT_MODE = mode
                leaf = volume.detach().requires_grad_(True)
                predicted = project(leaf)
                residual = predicted - target
                loss = (residual.double().square() * mask).sum() / count
                gradient, = torch.autograd.grad(loss, leaf)
                for i, direction in enumerate(directions):
                    accum["autograd"][mode][i] += float((gradient.double() * direction).sum())
                if mode == "VD":
                    accum["loss"] += float(loss.detach())
                    baseline_residual = residual.detach()
                del gradient, leaf, predicted, residual, loss
            with torch.no_grad():
                for i, direction in enumerate(directions):
                    projected_direction = project(direction)
                    accum["analytic"][i] += float((2 * baseline_residual.double()
                        * projected_direction.double() * mask).sum() / count)
                    for j, epsilon in enumerate(args.steps):
                        plus = project(volume + epsilon * direction) - target
                        minus = project(volume - epsilon * direction) - target
                        accum["fd"][i][j] += float(centered_difference(plus, minus, mask, epsilon) / count)

        results = []
        for i, r in enumerate(radii):
            slope = accum["analytic"][i]
            results.append({"radius_mm": r, "linear_forward_slope": slope,
                "finite_differences": [{"step_mu": epsilon, "slope": accum["fd"][i][j],
                    "relative_error_vs_linear_forward": relative_error(accum["fd"][i][j], slope)}
                    for j, epsilon in enumerate(args.steps)],
                "autograd": {mode: {"slope": accum["autograd"][mode][i],
                    "relative_error_vs_linear_forward": relative_error(accum["autograd"][mode][i], slope),
                    "same_sign": accum["autograd"][mode][i] * slope >= 0}
                    for mode in modes}})
        result = {"schema": "clinical-jrm-local-image-gradient.v1", "status": "completed",
            "case_id": source["case_id"], "report": str(report_path),
            "report_sha256": sha256(report_path), "image": image_provenance,
            "source_sha256": {name: sha256(ROOT / name) for name in (
                "clinical/tests/probe_jrm_arc_gradient.py", "fm3d/leap_projector.py",
                "clinical/operator.py", "clinical/comparators/common.py")},
            "geometry": geometry_provenance, "objective": "uniform raw measured-ray MSE",
            "all_views": op.n_views, "valid_ray_count": count,
            "native_first_sample_tangent_radius_mm": tangent_radius,
            "native_center_u": native.center_u, "network_z": args.network_z,
            "full_z": center_z, "sigma_mm": sigma, "z_sigma_vox": args.z_sigma_vox,
            "volume_shape": list(volume.shape), "baseline_loss": accum["loss"],
            "results": results, "elapsed_seconds": time.monotonic() - started,
            "interpretation": "A local derivative diagnostic, not a clinical quality score. Relative errors are unstable near a zero slope. Independent finite differences should agree across step sizes and with the linear-forward slope before attributing an autograd discrepancy to the approximate backprojector. No clipping, prior, filtering, or redundancy weighting enters this objective."}
        save_json(args.output, result)
        print(json.dumps({"output": str(args.output), "case_id": result["case_id"],
                          "elapsed_seconds": result["elapsed_seconds"], "results": results}))
    finally:
        lp.ADJOINT_MODE = original_mode
        ctx.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report")
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image", choices=("final-dc", "nominal-fdk"), default="final-dc")
    parser.add_argument("--geometry", choices=("estimated", "nominal"), default="estimated")
    parser.add_argument("--network-z", type=int, default=152)
    parser.add_argument("--radius-mm", type=float)
    parser.add_argument("--radius-offsets-mm", nargs="+", type=float, default=[0.])
    parser.add_argument("--sigma-mm", type=float)
    parser.add_argument("--z-sigma-vox", type=float, default=2.)
    parser.add_argument("--steps", nargs="+", type=float, default=[1e-3, 3e-4])
    parser.add_argument("--view-batch", type=int, default=32)
    parser.add_argument("--sf", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.report or not args.output:
        parser.error("--report and --output are required except with --self-test")
    if args.view_batch < 1 or args.z_sigma_vox <= 0 or not args.steps or min(args.steps) <= 0:
        parser.error("Batch, widths and finite-difference steps must be positive")
    if args.sigma_mm is not None and args.sigma_mm <= 0:
        parser.error("--sigma-mm must be positive")
    run(args)


if __name__ == "__main__":
    main()
