"""Prepare analytic synthetic-motion bridges from gated normal clinical scans.

The full-support measured FDK, clipped to nonnegative attenuation, is an anatomy
seed with residual reconstruction/artifact bias. The terminal synthetic target is
FDK(A(seed, P_nom), P_nom), NOT the supplied MAR volume or pre-MAR baseline and NOT
a paired clinical motion-free ground truth. Real clinical correction accuracy
cannot be inferred from these synthetic training losses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fm3d.rigid_motion import bridge_P_and_dP, random_motion
from .data import case_fingerprint, close_case, file_sha256, load_case, require_gate
from .model import CACHE_FORMAT, acquisition_domain
from .runtime import build_operator, load_inputs
from .roi import ClinicalROI, ROI_CACHE_FORMAT
from .train import validate_split


@torch.no_grad()
def analytic_bridge_pair(op, seed_mu, theta, t):
    """x(t)=FDK(A(seed,P((1-t)theta)),P_nom), dx/dt=-FDK(dA/ds,P_nom)."""
    if not 0 <= float(t) <= 1:
        raise ValueError("Bridge time must be in [0,1]")
    P, Pdot = bridge_P_and_dP(theta, op.P_nom, 1 - float(t))
    # Keep the vendor value path as the actual bridge value. Its analytic
    # directional kernel supplies only the tangent, matching legacy training.
    projections = op.project(seed_mu, P)
    _, derivative_ds = op.project_tangent(seed_mu, P, Pdot)
    x_t = op.fdk(projections)
    velocity = op.fdk(-derivative_ds)
    if not torch.isfinite(x_t).all() or not torch.isfinite(velocity).all():
        raise FloatingPointError("Non-finite analytic clinical bridge")
    return x_t, velocity


def prepare_cache(args):
    if args.draws < 1 or args.nodes < 3 or args.trans_mm_p2p <= 0 or args.rot_deg_p2p <= 0:
        raise ValueError("Draws and amplitudes must be positive; Akima motion needs >=3 nodes")
    output = Path(args.out)
    if output.suffix != ".pt":
        raise ValueError("Bridge output must have .pt extension")
    if output.exists():
        raise FileExistsError(f"Choose a new cache path: {output}")
    split = json.loads(Path(args.split).read_text())
    rows = validate_split(split)
    row = rows.get(args.case)
    if row is None or row["split"] not in {"train", "val"}:
        raise ValueError("Bridge generation requires an explicit training/validation case in the split")
    sample = load_case(args.package, args.case)
    try:
        if int(sample["label"]) != 0:
            raise ValueError("Only labelled normal cases may seed synthetic clinical motion bridges")
        reviewed = args.case in split.get("reviewed_normal_case_ids", [])
        if not reviewed and split.get("accept_provisional_normal_labels") is not True:
            raise ValueError("Review the normal label or explicitly accept provisional labels in the split")
        fingerprint = case_fingerprint(sample)
        gate = require_gate(args.gate, args.case, fingerprint, purpose="training")
        op = build_operator(sample, gate, device=args.device)
        if not getattr(op, "supports_geometry_grad", False) or not hasattr(op, "project_tangent"):
            raise ValueError("Analytic clinical bridges require the validated LEAP geometry-gradient backend")
        inputs = load_inputs(sample, gate, device=args.device)
        with torch.no_grad():
            seed_mu = op.fdk(inputs["projections"]).clamp_min(0).detach()
        if not torch.isfinite(seed_mu).all() or not seed_mu.any():
            raise ValueError("Normal measured FDK seed is empty or non-finite")
        roi = ClinicalROI.from_sample(sample, op) if getattr(args, "roi_native_top320", False) else None
        rng = torch.Generator().manual_seed(args.seed)
        times = torch.rand(args.draws, generator=rng)
        if getattr(args, "stratified_times", False):
            times = (torch.arange(args.draws) + times) / args.draws
            times = times[torch.randperm(args.draws, generator=rng)]
        # Allocate final CPU cache once; never keep every synthetic sinogram on GPU.
        network_shape = roi.mask.shape if roi else seed_mu.shape
        x_values = torch.empty((args.draws, *network_shape), dtype=torch.float32)
        velocity_values = torch.empty_like(x_values)
        trajectories = []
        for draw, t in enumerate(times):
            theta = random_motion(op.P_nom.shape[0], trans_mm=args.trans_mm_p2p,
                                  rot_deg=args.rot_deg_p2p, kind="akima", n_nodes=args.nodes,
                                  amp_mode="thies", device=args.device, generator=rng)
            x_t, velocity = analytic_bridge_pair(op, seed_mu, theta, float(t))
            if roi is not None:
                x_t, velocity = roi.extract(x_t), roi.extract(velocity)
            x_values[draw].copy_(x_t.cpu())
            velocity_values[draw].copy_(velocity.cpu())
            trajectories.append(theta.cpu())
            print(json.dumps({"draw": draw + 1, "draws": args.draws, "case_id": args.case,
                              "t": float(t), "velocity_mu_rms": float(velocity.square().mean().sqrt())}), flush=True)
        payload = {"format": ROI_CACHE_FORMAT if roi else CACHE_FORMAT,
                   "method": "data_tangent_analytic", "smoke_only": False,
                   "case_id": args.case, "data_fingerprint": fingerprint,
                   "gate_report": str(Path(args.gate).resolve()), "gate_sha256": file_sha256(args.gate),
                   "x_t_mu": x_values, "velocity_mu": velocity_values, "time": times,
                   "theta_mm_rad": torch.stack(trajectories),
                   "metadata": {
                       "seed": args.seed, "source_split_sha256": file_sha256(args.split),
                       "source_label": "normal", "normal_label_reviewed": reviewed,
                       "source_volume": "nonnegative full-support FDK of actual measured projections",
                       "clinical_ground_truth": False,
                       "terminal_anchor": "FDK(A(seed_mu, P_nom), P_nom); synthetic static reconstruction",
                       "bridge": "FDK(A(seed_mu, P((1-t)*theta)), P_nom)",
                       "tangent": "-FDK(dA/ds, P_nom), s=1-t; existing analytic Joseph tangent",
                       "spacing_xyz_mm": list(roi.native_spacing if roi else op.spacing_xyz_mm),
                       "volume_shape_zyx": list(network_shape),
                       "time_sampling": "stratified uniform, shuffled" if getattr(args, "stratified_times", False) else "uniform independent",
                       "operator_settings": gate.get("settings"),
                       "acquisition_domain": acquisition_domain(sample, gate, op),
                       "seed_mu_statistics": {"min": float(seed_mu.min()), "max": float(seed_mu.max()),
                                              "mean": float(seed_mu.mean()), "rms": float(seed_mu.square().mean().sqrt())},
                       "motion": {"family": "akima", "nodes": args.nodes, "amplitude_mode": "thies",
                                  "trans_mm_p2p": args.trans_mm_p2p, "rot_deg_p2p": args.rot_deg_p2p},
                       "training_support": "full reconstructed computational grid; no anatomy-derived mask"}}
        if roi is not None:
            payload["mask"] = roi.mask
            payload["metadata"].update({
                "prior_domain": roi.prior_domain,
                "roi_implementation_sha256": file_sha256(Path(__file__).with_name("roi.py")),
                "training_support": "source-backed CBCT FOV; native saved z[0:320] after full-support bridge construction",
                "bridge_in_network_domain": "L(x_t), L(velocity); identical fixed linear L=C M S",
                "tooth_exclusion_guaranteed": False,
            })
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            torch.save(payload, stream)
        return {"cache": str(output.resolve()), "case_id": args.case, "draws": args.draws,
                "method": payload["method"], "data_fingerprint": fingerprint}
    finally:
        close_case(sample)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="data/motion3d_dataset")
    parser.add_argument("--case", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--trans-mm-p2p", type=float, default=5.0)
    parser.add_argument("--rot-deg-p2p", type=float, default=5.0)
    parser.add_argument("--roi-native-top320", action="store_true",
                        help="Apply source FOV and native saved z[0:320] to each full bridge state/tangent")
    parser.add_argument("--stratified-times", action="store_true",
                        help="Draw one bridge time from each equal-width interval and shuffle")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare_cache(args), indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"Clinical bridge generation blocked: {exc}\n")


if __name__ == "__main__":
    main()
