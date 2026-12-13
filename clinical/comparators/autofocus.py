"""Clinical adaptation of the existing Thies VIF-map autofocus baseline.

Only the quality network is fine-tuned. The inference objective is its spatially
averaged VIF* map, and motion remains a 30-node Akima model with plain gradient
descent. Clinical native filtering/FDK, crop and calibrated projection matrices
are supplied by the common clinical adapter. This is an explicitly documented
clinical reconstruction adaptation, not the original simulator's unweighted BP.

The normal-case bank contains nominal-reference/perturbed-geometry pairs from
fixed measured projections. It is refreshed using a predeclared normal-only
schedule. Fixed synthetic monitor examples use the SAME normal patients and are
not an independent validation set. The final fixed-step checkpoint is selected;
no motion-cohort image or metric enters training or checkpoint selection.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from bench.thies.motion import ThiesSplineMotion
from bench.thies.qmnet import QualityMetricUNet3D, THIES_F_MAPS
from bench.thies.recon import MU_HI, MU_LO, to_unit
from bench.thies.vif import vif_star_map_3d
from fm3d.rigid_motion import akima_motion, params_to_Pmot


SCHEMA = "clinical_comparators.autofocus.v1"
GPU1_UUID = "GPU-3792a26b-8db0-3767-894a-2247211fb76e"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INIT = ROOT / "logs/bench_thies_qm2/qmnet_best.pth"


def digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def load_manifest(path: str | Path) -> dict:
    result = json.loads(Path(path).read_text())
    for key in ("normal_ids", "motion_ids"):
        if not isinstance(result.get(key), list) or not result[key]:
            raise ValueError(f"Manifest requires nonempty {key}")
        if len(result[key]) != len(set(result[key])):
            raise ValueError(f"Duplicate case IDs in {key}")
    if set(result["normal_ids"]) & set(result["motion_ids"]):
        raise ValueError("Normal and motion cohorts overlap")
    return result


def check_device(device: str) -> torch.device:
    """The user allocated physical GPU 1, never an automatically chosen GPU."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible not in (GPU1_UUID, "1"):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the physical GPU 1 UUID before launch")
    if visible == "1" and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("Index-based GPU selection requires CUDA_DEVICE_ORDER=PCI_BUS_ID")
    dev = torch.device(device)
    if dev.type != "cuda" or dev.index not in (None, 0):
        raise ValueError("Use local cuda:0 after restricting visibility to physical GPU 1")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    return dev


def quality_input(volume_mu: torch.Tensor, *, size: int = 128) -> torch.Tensor:
    """Clinical network-grid mu -> Thies input, preserving physical FOV.

    Downsampling is an area average, not an arbitrary crop or a physical-unit
    change. The fixed intensity transform is inherited from the source baseline.
    """
    if volume_mu.ndim != 3 or any(n < size for n in volume_mu.shape):
        raise ValueError("Expected a three-dimensional clinical volume at least as large as the estimation grid")
    v = volume_mu[None, None].float()
    if tuple(v.shape[-3:]) != (size,) * 3:
        v = F.interpolate(v, size=(size,) * 3, mode="area")
    return to_unit(v)


def load_network(path: str | Path, device: torch.device) -> tuple[QualityMetricUNet3D, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError("Quality checkpoint must contain model state")
    net = QualityMetricUNet3D(ck.get("f_maps") or THIES_F_MAPS,
                             norm=ck.get("norm", "none")).to(device)
    net.load_state_dict(ck["model"], strict=True)
    return net, ck


def case_context(case_id: str, manifest: dict, device: torch.device):
    from clinical.comparators.common import load_case_context
    return load_case_context(case_id, manifest, device=str(device))


def native_fdk(ctx):
    from clinical.comparators.operators import NativeFDK
    return NativeFDK(ctx.op, ctx.y)


def close_context(ctx, fdk=None) -> None:
    if fdk is not None and callable(getattr(fdk, "close", None)):
        fdk.close()
    if callable(getattr(ctx, "close", None)):
        ctx.close()
    gc.collect()


def generation_seeds(case_index: int, per_case: int, generation: int,
                     refresh_per_case: int, seed: int) -> list[int]:
    """Immutable seeds make partially written refreshes/resumes reproducible."""
    result = [seed + case_index * 100_000 + slot for slot in range(per_case)]
    for g in range(1, generation + 1):
        for j in range(refresh_per_case):
            slot = ((g - 1) * refresh_per_case + j) % per_case
            result[slot] = seed + g * 10_000_000 + case_index * 100_000 + slot
    return result


class NormalPairBank:
    """CPU/disk bank; only one measured scan/operator is resident during creation."""
    def __init__(self, manifest: dict, output: Path, device: torch.device, *,
                 per_case: int, refresh_per_case: int, seed: int,
                 trans_mm: float, rot_deg: float, sim_nodes: int,
                 est_size: int, manifest_sha256: str):
        if per_case < 1 or not 0 <= refresh_per_case <= per_case:
            raise ValueError("Invalid bank/refresh size")
        self.manifest, self.directory, self.device = manifest, output, device
        self.ids = list(manifest["normal_ids"])
        self.per_case, self.refresh_per_case, self.seed = per_case, refresh_per_case, seed
        self.trans_mm, self.rot_deg = trans_mm, rot_deg
        self.sim_nodes, self.est_size = sim_nodes, est_size
        self.metadata = {
            "schema": SCHEMA, "manifest_sha256": manifest_sha256,
            "normal_ids": self.ids, "per_case": per_case,
            "refresh_per_case": refresh_per_case, "seed": seed,
            "trans_mm": trans_mm, "rot_deg": rot_deg, "sim_nodes": sim_nodes,
            "amp_mode": "thies_hn", "est_size": est_size,
            "input_units": "(mu - MU_LO) / (MU_HI - MU_LO)",
            "MU_LO": MU_LO, "MU_HI": MU_HI,
            "reference": "same normal measured projections reconstructed at nominal geometry",
            "motion_data_used": False,
        }
        output.mkdir(parents=True, exist_ok=True)
        config = output / "config.json"
        if config.exists() and json.loads(config.read_text()) != self.metadata:
            raise ValueError("Existing bank configuration differs; use a new output directory")
        if not config.exists():
            write_json(config, self.metadata)
        self.paths: list[Path] = []
        self.monitor_paths: list[Path] = []

    def path(self, case_id: str, seed: int, monitor=False) -> Path:
        return self.directory / ("monitor" if monitor else "train") / case_id / f"seed_{seed}.pt"

    @torch.no_grad()
    def pair(self, ctx, fdk, reference: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        theta = akima_motion(len(ctx.P_nom), n_nodes=self.sim_nodes,
                             trans_mm=self.trans_mm, rot_deg=self.rot_deg,
                             amp_mode="thies_hn", zero_centre=True,
                             seed=seed, device=self.device)
        moving = fdk(params_to_Pmot(theta, ctx.P_nom))
        image = quality_input(ctx.to_network(moving), size=self.est_size)
        target = vif_star_map_3d(image, reference)
        if not torch.isfinite(image).all() or not torch.isfinite(target).all():
            raise FloatingPointError("Non-finite clinical autofocus training pair")
        return image.detach().cpu(), target.detach().cpu()

    def ensure(self, generation: int, *, include_monitor: bool = True) -> None:
        paths, monitors = [], []
        for i, case_id in enumerate(self.ids):
            seeds = generation_seeds(i, self.per_case, generation,
                                     self.refresh_per_case, self.seed)
            tasks = [(self.path(case_id, seed), seed, False) for seed in seeds]
            monitor_seed = 9_000_000_000 + self.seed + i
            monitor_path = self.path(case_id, monitor_seed, monitor=True)
            if include_monitor:
                tasks.append((monitor_path, monitor_seed, True))
            missing = [t for t in tasks if not t[0].exists()]
            if missing:
                ctx = case_context(case_id, self.manifest, self.device)
                fdk = native_fdk(ctx)
                try:
                    with torch.no_grad():
                        reference = quality_input(ctx.to_network(fdk(ctx.P_nom)), size=self.est_size)
                    for path, seed, monitor in missing:
                        image, target = self.pair(ctx, fdk, reference, seed)
                        save_torch(path, {"image": image, "target": target, "case_id": case_id,
                                          "seed": seed, "monitor": monitor,
                                          "manifest_sha256": self.metadata["manifest_sha256"]})
                        print(f"[autofocus bank] {case_id} seed={seed} monitor={monitor}", flush=True)
                finally:
                    close_context(ctx, fdk)
                    del fdk, ctx
                    torch.cuda.empty_cache()
            paths.extend(self.path(case_id, seed) for seed in seeds)
            monitors.append(monitor_path)
        self.paths, self.monitor_paths = paths, monitors if include_monitor else []
        write_json(self.directory / "index.json", {
            "generation": generation, "train_paths": [str(x) for x in paths],
            "monitor_paths": [str(x) for x in self.monitor_paths], **self.metadata})

    def load(self, path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        pair = torch.load(path, map_location="cpu", weights_only=False)
        if (pair.get("manifest_sha256") != self.metadata["manifest_sha256"] or
                pair.get("case_id") not in self.ids):
            raise ValueError("Bank pair provenance mismatch")
        return pair["image"].to(self.device), pair["target"].to(self.device)

    def draw(self, generator: torch.Generator, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.randint(len(self.paths), (batch_size,), generator=generator).tolist()
        pairs = [self.load(self.paths[i]) for i in indices]
        return torch.cat([x[0] for x in pairs]), torch.cat([x[1] for x in pairs])


@torch.no_grad()
def monitor_loss(net: QualityMetricUNet3D, bank: NormalPairBank) -> float:
    was_training = net.training
    net.eval()
    losses = [float(F.l1_loss(net(image), target)) for image, target in
              (bank.load(path) for path in bank.monitor_paths)]
    net.train(was_training)
    return sum(losses) / len(losses)


def training_config(args, manifest: dict) -> dict:
    return {
        "schema": SCHEMA, "manifest_sha256": digest(args.manifest),
        "init_checkpoint": str(Path(args.init_checkpoint).resolve()),
        "init_checkpoint_sha256": digest(args.init_checkpoint),
        "normal_ids": list(manifest["normal_ids"]),
        "steps": args.steps, "lr": args.lr, "optimizer": "Adam",
        "batch_size": args.batch_size, "seed": args.seed,
        "bank_per_case": args.bank_per_case, "refresh_per_case": args.refresh_per_case,
        "refresh_every": args.refresh_every, "trans_mm": args.trans_mm,
        "rot_deg": args.rot_deg, "sim_nodes": args.sim_nodes, "est_size": args.est_size,
        "amp_mode": "thies_hn", "precision": "float32",
        "selection": "fixed final step; no patient-motion evaluation or checkpoint selection",
        "monitor": "fixed synthetic motion draws on training-normal cases; not held-out patients",
        "clinical_adaptation": "calibrated native FDK and FOV/slab crop; existing VIF* architecture/loss and Akima GD retained",
        "physical_gpu": 1, "physical_gpu_uuid": GPU1_UUID,
    }


def train(args) -> None:
    manifest = load_manifest(args.manifest)
    dev = check_device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("Positive steps, batch size and learning rate are required")
    if args.refresh_every < 0 or args.save_every < 1 or args.monitor_every < 0 or args.log_every < 1:
        raise ValueError("Invalid checkpoint/refresh/monitor interval")
    config = training_config(args, manifest)
    config_path = output / "configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing training configuration differs; use a new output directory")
    if config_path.exists() and not args.resume and (output / "checkpoint_last.pt").exists():
        raise FileExistsError("Run already exists; pass --resume to continue without overwriting")
    torch.manual_seed(args.seed)
    net, initial = load_network(args.init_checkpoint, dev)
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed + 1)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ck.get("configuration") != config:
            raise ValueError("Resume configuration differs from the stored experiment")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        for state in opt.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(dev)
        start = int(ck["iter"])
        generator.set_state(ck["sampling_rng"].cpu())
        torch.set_rng_state(ck["torch_rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), dev)
        if start > args.steps:
            raise ValueError("Resume checkpoint is beyond requested final step")
    else:
        write_json(config_path, config)
    last_loss = ck.get("last_train_l1") if args.resume else None

    def checkpoint(step: int, path: Path) -> None:
        save_torch(path, {"schema": SCHEMA, "model": net.state_dict(),
                         "optimizer": opt.state_dict(), "iter": step,
                         "f_maps": initial.get("f_maps") or THIES_F_MAPS,
                         "norm": initial.get("norm", "none"),
                         "configuration": config, "sampling_rng": generator.get_state(),
                         "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state(dev),
                         "last_train_l1": last_loss})

    # Even interrupted initial pair construction has an explicit resumable state.
    if not args.resume:
        checkpoint(0, output / "checkpoint_last.pt")
    bank = NormalPairBank(manifest, output / "bank", dev,
                          per_case=args.bank_per_case, refresh_per_case=args.refresh_per_case,
                          seed=args.seed + 1_000_000, trans_mm=args.trans_mm,
                          rot_deg=args.rot_deg, sim_nodes=args.sim_nodes,
                          est_size=args.est_size, manifest_sha256=config["manifest_sha256"])
    generation = min(start, args.steps - 1) // args.refresh_every if args.refresh_every else 0
    bank.ensure(generation, include_monitor=bool(args.monitor_every))
    t0 = time.monotonic()

    def monitor(step: int) -> None:
        value = monitor_loss(net, bank)
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite synthetic monitoring loss")
        with (output / "monitor.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step, "l1": value,
                                     "same_training_patients": True,
                                     "used_for_checkpoint_selection": False}) + "\n")
        print(f"[autofocus monitor] step={step} L1={value:.6g}", flush=True)

    if args.monitor_every and start == 0:
        monitor(0)
    write_json(output / "training_report.json", {"status": "running", "steps": start,
                                                "configuration": config})
    for step in range(start + 1, args.steps + 1):
        image, target = bank.draw(generator, args.batch_size)
        opt.zero_grad(set_to_none=True)
        prediction = net(image)
        loss = F.l1_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
            raise FloatingPointError(f"Non-finite quality-network gradient at step {step}")
        opt.step()
        last_loss = float(loss.detach())
        if step == start + 1 or step % args.log_every == 0:
            elapsed = time.monotonic() - t0
            row = {"step": step, "l1": last_loss, "target_mean": float(target.mean()),
                   "prediction_mean": float(prediction.detach().mean()),
                   "elapsed_this_session_sec": elapsed,
                   "seconds_per_step_this_session": elapsed / (step - start)}
            with (output / "training.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"[autofocus train] step={step}/{args.steps} L1={last_loss:.6g} "
                  f"sec/step={elapsed / (step - start):.3f}", flush=True)
        # Release autograd intermediates before loading a measured-projection case.
        del image, target, prediction, loss
        if args.refresh_every and step % args.refresh_every == 0 and step < args.steps:
            bank.ensure(step // args.refresh_every, include_monitor=bool(args.monitor_every))
        if args.monitor_every and step % args.monitor_every == 0:
            monitor(step)
        if step % args.save_every == 0 or step == args.steps:
            checkpoint(step, output / "checkpoint_last.pt")
            write_json(output / "training_report.json", {"status": "running", "steps": step,
                                                        "configuration": config})
    checkpoint(args.steps, output / "checkpoint_final.pt")
    report = {"status": "complete", "steps": args.steps, "checkpoint": str(output / "checkpoint_final.pt"),
              "checkpoint_sha256": digest(output / "checkpoint_final.pt"),
              "configuration": config, "elapsed_this_session_sec": time.monotonic() - t0,
              "motion_cohort_used_for_training_or_selection": False}
    write_json(output / "training_report.json", report)
    print(f"[autofocus complete] {report['checkpoint']}", flush=True)


def infer(args) -> None:
    manifest = load_manifest(args.manifest)
    if args.iterations < 1 or args.step_size <= 0 or not 0 < args.decay <= 1 or args.est_nodes < 5:
        raise ValueError("Invalid autofocus inference schedule")
    if args.case_id not in manifest["motion_ids"] and not args.allow_normal_case:
        raise ValueError("Inference case is not in the predeclared motion cohort")
    dev = check_device(args.device)
    output = Path(args.output)
    if (output / "report.json").exists():
        completed = json.loads((output / "report.json").read_text())
        expected = {"status": "complete", "case_id": args.case_id,
                    "checkpoint_sha256": digest(args.checkpoint),
                    "manifest_sha256": digest(args.manifest),
                    "iterations": args.iterations, "est_nodes": args.est_nodes,
                    "step_size": args.step_size, "decay": args.decay}
        if any(completed.get(key) != value for key, value in expected.items()):
            raise FileExistsError("Existing inference report does not match this requested experiment")
        for filename in ("reconstruction_mu.npy", "uncorrected_mu.npy", "theta_hat_mm_rad.npy"):
            path = output / filename
            if not path.exists() or completed.get("output_sha256", {}).get(filename) != digest(path):
                raise ValueError("Completed inference artifact is missing or has changed")
            arr = np.load(path, mmap_mode="r")
            shape = completed["theta_shape"] if filename.startswith("theta") else completed["output_shape_zyx"]
            if list(arr.shape) != shape or not np.isfinite(arr).all():
                raise ValueError("Completed inference artifact has invalid shape or values")
        print(f"[autofocus infer] validated existing completed result {args.case_id}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    net, ck = load_network(args.checkpoint, dev)
    if ck.get("schema") != SCHEMA:
        raise ValueError("Clinical inference requires this adapter's fine-tuned checkpoint")
    if ck["configuration"]["manifest_sha256"] != digest(args.manifest):
        raise ValueError("Inference manifest differs from fine-tuning manifest")
    if ck["iter"] != ck["configuration"]["steps"]:
        raise ValueError("Only the predeclared final checkpoint is used for clinical comparison")
    net.freeze()
    ctx = case_context(args.case_id, manifest, dev)
    fdk = native_fdk(ctx)
    history = []
    t0 = time.monotonic()
    try:
        motion = ThiesSplineMotion(len(ctx.P_nom), n_nodes=args.est_nodes, device=dev)
        for step in range(args.iterations):
            volume = fdk(motion.Pmot(ctx.P_nom))
            qinput = quality_input(ctx.to_network(volume), size=ck["configuration"]["est_size"])
            score = net.score(qinput).mean()
            if not torch.isfinite(score):
                raise FloatingPointError(f"Non-finite autofocus score at iteration {step}")
            score.backward()
            if motion.x.grad is None or not torch.isfinite(motion.x.grad).all():
                raise FloatingPointError(f"Missing/non-finite pose gradient at iteration {step}")
            before = motion.x.detach().clone()
            step_size = args.step_size * args.decay ** step
            grad_norm = motion.gd_step(step_size)
            if not torch.isfinite(motion.x).all():
                raise FloatingPointError(f"Non-finite pose at iteration {step}")
            row = {"iteration": step, "objective_before_update": float(score.detach()),
                   "step_size": step_size, "gradient_norm": grad_norm,
                   "max_node_update_mm_or_deg": float((motion.x.detach() - before).abs().max())}
            history.append(row)
            with (output / "trace.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"[autofocus infer] {args.case_id} step={step + 1}/{args.iterations} "
                  f"score={row['objective_before_update']:.6g} grad={grad_norm:.5g}", flush=True)
            del volume, qinput, score, before
        with torch.no_grad():
            theta = motion.theta().detach()
            corrected = ctx.to_network(fdk(params_to_Pmot(theta, ctx.P_nom)))
            uncorrected = ctx.to_network(fdk(ctx.P_nom))
            final_score = float(net.score(quality_input(corrected, size=ck["configuration"]["est_size"])).mean())
        if not torch.isfinite(corrected).all() or not torch.isfinite(theta).all():
            raise FloatingPointError("Non-finite final reconstruction or pose")
        np.save(output / "reconstruction_mu.npy", corrected.cpu().numpy().astype(np.float32))
        np.save(output / "uncorrected_mu.npy", uncorrected.cpu().numpy().astype(np.float32))
        np.save(output / "theta_hat_mm_rad.npy", theta.cpu().numpy().astype(np.float32))
        report = {"status": "complete", "method": "clinical_finetuned_learned_autofocus",
                  "case_id": args.case_id, "checkpoint": str(Path(args.checkpoint).resolve()),
                  "checkpoint_sha256": digest(args.checkpoint), "manifest_sha256": digest(args.manifest),
                  "iterations": args.iterations, "est_nodes": args.est_nodes,
                  "step_size": args.step_size, "decay": args.decay,
                  "optimizer": "plain gradient descent; translations mm, rotation nodes degrees",
                  "theta_units": "translation mm, axis-angle rotation radians",
                  "final_objective": final_score, "runtime_seconds": time.monotonic() - t0,
                  "reconstruction": str(output / "reconstruction_mu.npy"),
                  "output_shape_zyx": list(corrected.shape),
                  "theta_shape": list(theta.shape),
                  "output_sha256": {name: digest(output / name) for name in
                                     ("reconstruction_mu.npy", "uncorrected_mu.npy", "theta_hat_mm_rad.npy")},
                  "prior_domain": ctx.roi.prior_domain,
                  "output_units": "native attenuation mu; common clinical network grid",
                  "no_ground_truth_metrics": True,
                  "clinical_reconstruction_adaptation": "native calibrated FDK with common FOV/slab crop",
                  "physical_gpu": 1}
        write_json(output / "report.json", report)
    finally:
        close_context(ctx, fdk)


def smoke(args) -> None:
    """One normal scan: target construction, real weight update and pose backward."""
    manifest = load_manifest(args.manifest)
    if args.case_id not in manifest["normal_ids"]:
        raise ValueError("Smoke test uses a normal training scan only")
    dev = check_device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    net, _ = load_network(args.init_checkpoint, dev)
    ctx = case_context(args.case_id, manifest, dev)
    fdk = native_fdk(ctx)
    try:
        bank = NormalPairBank(manifest, output / "bank_config", dev, per_case=1,
                              refresh_per_case=0, seed=123, trans_mm=8, rot_deg=8,
                              sim_nodes=10, est_size=128, manifest_sha256=digest(args.manifest))
        with torch.no_grad():
            ref = quality_input(ctx.to_network(fdk(ctx.P_nom)))
            image, target = bank.pair(ctx, fdk, ref, seed=991_001)
        image, target = image.to(dev), target.to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-5)
        before = next(net.parameters()).detach().clone()
        losses = []
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = F.l1_loss(net(image), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite smoke training loss")
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        weight_delta = float((next(net.parameters()).detach() - before).abs().max())
        if weight_delta <= 0:
            raise RuntimeError("Smoke optimizer did not update quality-network weights")
        net.freeze()
        motion = ThiesSplineMotion(len(ctx.P_nom), n_nodes=30, device=dev)
        score = net.score(quality_input(ctx.to_network(fdk(motion.Pmot(ctx.P_nom))))).mean()
        score.backward()
        gradient = motion.x.grad
        if gradient is None or not torch.isfinite(gradient).all() or float(gradient.norm()) <= 0:
            raise RuntimeError("Autofocus requires a finite nonzero gradient through clinical FDK to poses")
        write_json(output / "smoke_report.json", {
            "status": "passed", "case_id": args.case_id, "losses": losses,
            "max_weight_update": weight_delta, "pose_gradient_norm": float(gradient.norm()),
            "target_finite": bool(torch.isfinite(target).all()), "network_frozen_at_inference": True,
            "physical_gpu": 1, "clinical_operator_numerical_gradient_test_required_separately": True})
        print("[autofocus smoke] passed", flush=True)
    finally:
        close_context(ctx, fdk)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("train", "infer", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--device", default="cuda:0")
        if name in ("train", "smoke"):
            p.add_argument("--init-checkpoint", default=str(DEFAULT_INIT))
        if name in ("infer", "smoke"):
            p.add_argument("--case-id", required=True)
        if name == "train":
            p.add_argument("--steps", type=int, default=20_000)
            p.add_argument("--lr", type=float, default=1e-5)
            p.add_argument("--batch-size", type=int, default=1)
            p.add_argument("--seed", type=int, default=20261109)
            p.add_argument("--bank-per-case", type=int, default=32)
            p.add_argument("--refresh-per-case", type=int, default=1)
            p.add_argument("--refresh-every", type=int, default=2000)
            p.add_argument("--sim-nodes", type=int, default=10)
            p.add_argument("--trans-mm", type=float, default=8)
            p.add_argument("--rot-deg", type=float, default=8)
            p.add_argument("--est-size", type=int, default=128)
            p.add_argument("--save-every", type=int, default=500)
            p.add_argument("--monitor-every", type=int, default=2000)
            p.add_argument("--log-every", type=int, default=20)
            p.add_argument("--resume")
        if name == "infer":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--iterations", type=int, default=100)
            p.add_argument("--step-size", type=float, default=10.0)
            p.add_argument("--decay", type=float, default=0.97)
            p.add_argument("--est-nodes", type=int, default=30)
            p.add_argument("--allow-normal-case", action="store_true")
    return ap


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    {"train": train, "infer": infer, "smoke": smoke}[args.command](args)


if __name__ == "__main__":
    main()
