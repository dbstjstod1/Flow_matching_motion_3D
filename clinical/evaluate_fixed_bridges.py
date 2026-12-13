"""Frozen synthetic-bridge patch diagnostics on training anatomy, not clinical validation.

Build reads saved float32 bridges only, with no projector or GPU work. Evaluation
compares identical inputs/targets across checkpoints and measures velocity error
relative to the zero-velocity baseline. Nothing modifies the running trainer.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch

from fm3d.prior_patch import tile_coords
from .model import ModelConfig, load_checkpoint
from .train import atomic_json, atomic_write, file_sha256, supported_patch_coords
from .train_online import canonical_sha256, prepare_entry
from .train_cached import read_checkpoint

FORMAT = "clinical_fm3d.fixed-bridge-patches.v1"
SCOPE = "Development diagnostic on training anatomy and saved training-bank draws; not held-out clinical validation"
TIME_BINS = (("low", 0., 1/3), ("middle", 1/3, 2/3), ("high", 2/3, 1.))


def select_entries(records, metadata, case_ids):
    """Select three distinct draws/case, favoring the center of each time bin."""
    selected = []
    for cid in case_ids:
        candidates = [r for r in records if r["case_id"] == cid]
        if len(candidates) < 3:
            raise ValueError(f"At least three stored draws are needed for case {cid}")
        used = set()
        for label, lo, hi in TIME_BINS:
            choices = [r for r in candidates if r["draw_seed"] not in used]
            for record in choices:
                t = metadata[record["draw_seed"]]["draw_signature"]["time"]
                if not isinstance(t, (int, float)) or not math.isfinite(t) or not 0 <= t < 1:
                    raise ValueError("Stored bridge time must be finite and in [0,1)")
            inside = [r for r in choices if lo <= metadata[r["draw_seed"]]["draw_signature"]["time"] < hi]
            chosen = min(inside or choices, key=lambda r: (
                abs(metadata[r["draw_seed"]]["draw_signature"]["time"] - (lo+hi)/2), r["draw_seed"]))
            selected.append({"record": chosen, "requested_time_bin": label, "bin_available": bool(inside)})
            used.add(chosen["draw_seed"])
    return selected


def extract_patches(payload, config, provenance, rng, *, count=2, minimum_fraction=.9):
    seed = payload["metadata"]["draw_signature"]["draw_seed"]
    entry = prepare_entry(payload, config, provenance, seed)
    coords = []
    for _ in range(100*count):
        coord = tuple(supported_patch_coords(payload["mask"], payload["mask"].shape,
                                             config.patch, 1, rng, minimum_fraction)[0])
        if coord not in coords:
            coords.append(coord)
        if len(coords) == count:
            break
    if len(coords) != count:
        raise ValueError("Could not select distinct supported fixed patches")
    p = config.patch
    patches = []
    for z, y, x in coords:
        patches.append({"coords_zyx": [z, y, x],
            "x_t_mu": payload["x_t_mu"][:, z:z+p, y:y+p, x:x+p].clone().contiguous(),
            "velocity_mu": payload["velocity_mu"][:, z:z+p, y:y+p, x:x+p].clone().contiguous(),
            "mask": payload["mask"][z:z+p, y:y+p, x:x+p].clone().contiguous()})
    return entry["context"].clone() if entry["context"] is not None else None, patches


def batch_inputs(dataset, indices, device):
    config = ModelConfig(**dataset["model_config"])
    psize = (config.patch,)*3
    inputs, targets, masks, times = [], [], [], []
    for index in indices:
        patch = dataset["patches"][index]
        entry = dataset["entries"][patch["entry_index"]]
        x = config.to_net(patch["x_t_mu"])
        if config.context:
            positions = tile_coords([patch["coords_zyx"]], psize, dataset["volume_shape_zyx"], "cpu")[0]
            x = torch.cat([x, entry["context"][0], positions], dim=0)
        inputs.append(x)
        targets.append(config.tangent_to_net(patch["velocity_mu"]))
        masks.append(patch["mask"][None].float())
        times.append(entry["time"])
    return (torch.stack(inputs).to(device), torch.stack(targets).to(device),
            torch.stack(masks).to(device), torch.tensor(times, dtype=torch.float32, device=device))


def metric_sums(prediction, target, mask):
    if prediction.shape != target.shape or target.shape != mask.shape:
        raise ValueError("Prediction, target and supported-voxel mask must have identical shapes")
    if not all(torch.isfinite(v).all() for v in (prediction, target, mask)):
        raise ValueError("Nonfinite fixed-patch metric input")
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Fixed-patch metrics require a binary support mask")
    prediction, target, mask = (v.double() for v in (prediction, target, mask))
    return {"squared_error": float(((prediction-target).square()*mask).sum()),
        "target_energy": float((target.square()*mask).sum()),
        "prediction_energy": float((prediction.square()*mask).sum()),
        "dot": float((prediction*target*mask).sum()), "valid_voxels": int(mask.sum())}


def summarize(sums, mu_scale):
    n, target, pred = sums["valid_voxels"], sums["target_energy"], sums["prediction_energy"]
    if n <= 0:
        raise ValueError("Fixed diagnostic contains no supported voxels")
    return {**sums, "mse_net": sums["squared_error"]/n,
        "mse_mu": sums["squared_error"]/n*mu_scale**2,
        "zero_velocity_mse_net": target/n,
        "normalized_mse": sums["squared_error"]/target if target > 0 else None,
        "velocity_cosine": sums["dot"]/math.sqrt(target*pred) if target > 0 and pred > 0 else None,
        "gain_along_target": sums["dot"]/target if target > 0 else None,
        "prediction_target_rms_ratio": math.sqrt(pred/target) if target > 0 else None}


def aggregate(rows, scale):
    return summarize({key: sum(r[key] for r in rows) for key in
        ("squared_error", "target_energy", "prediction_energy", "dot", "valid_voxels")}, scale)


def build_dataset(args):
    from .bridge_bank import _validate_payload
    from .online_bridge import OnlineBridgeSource
    output, bank_dir = Path(args.output).resolve(), Path(args.bank_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = None
    with tempfile.TemporaryDirectory(prefix="frozen_bridge_links.", dir=output) as temporary:
        links = Path(temporary)
        # Pin all selected immutable inodes before qualification or copying patches;
        # concurrent bank GC may unlink originals, but cannot remove these hardlinks.
        for attempt in range(5):
            for path in links.iterdir():
                path.unlink()
            try:
                checkpoint, checkpoint_sha = read_checkpoint(args.checkpoint)
                records = checkpoint["training_state"]["bank_state"]["entries"]
                provenance = checkpoint["provenance"]
                metadata = {r["draw_seed"]: json.loads((bank_dir/"entries"/f"draw_{r['draw_seed']:019d}.meta.json").read_text()) for r in records}
                selected = select_entries(records, metadata, provenance["training_case_ids"])
                for selection in selected:
                    seed = selection["record"]["draw_seed"]
                    os.link(bank_dir/"entries"/f"draw_{seed:019d}.pt", links/f"draw_{seed}.pt")
                break
            except FileNotFoundError:
                if attempt == 4:
                    raise RuntimeError("Live bank changed during snapshot; rerun build after the next checkpoint")
        try:
            worker = json.loads((bank_dir/"worker.json").read_text())
            source = OnlineBridgeSource(**worker["source"], device="cpu")
            source.prepare_seeds()
            if (source.provenance != provenance["online_source_provenance"]
                    or canonical_sha256(source.provenance) != worker["expected_source_sha256"]):
                raise ValueError("Fixed probe source differs from checkpoint/producer provenance")
            config = ModelConfig(**checkpoint["model_config"])
            dataset = {"format": FORMAT, "scope": SCOPE, "model_config": asdict(config),
                "source_provenance": source.provenance, "source_sha256": canonical_sha256(source.provenance),
                "snapshot_checkpoint_sha256": checkpoint_sha, "snapshot_step": int(checkpoint["step"]),
                "volume_shape_zyx": list(source._roi.mask.shape), "patch_seed": args.seed,
                "minimum_mask_fraction": args.min_mask_fraction, "entries": [], "patches": []}
            rng = torch.Generator().manual_seed(args.seed)
            for selection in selected:
                record = selection["record"]
                seed, path = record["draw_seed"], links/f"draw_{record['draw_seed']}.pt"
                if file_sha256(path) != record["payload_sha256"]:
                    raise ValueError("Frozen bridge content differs from checkpoint-pinned payload hash")
                payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                _validate_payload(payload, source, seed, has_mask=False)
                if payload["metadata"]["draw_signature"] != metadata[seed]["draw_signature"]:
                    raise ValueError("Frozen bridge signature differs from bank metadata")
                payload["mask"] = source._roi.mask
                context, patches = extract_patches(payload, config, provenance, rng,
                    count=args.patches_per_entry, minimum_fraction=args.min_mask_fraction)
                theta = payload["theta_mm_rad"][0]
                peak = theta.amax(0)-theta.amin(0)
                actual_t = float(payload["time"][0])
                entry = {"case_id": payload["case_id"], "draw_seed": seed, "time": actual_t,
                    "requested_time_bin": selection["requested_time_bin"],
                    "actual_time_bin": next(name for name,lo,hi in TIME_BINS if lo<=actual_t<hi),
                    "requested_bin_available": selection["bin_available"],
                    "signature": payload["metadata"]["draw_signature"],
                    "payload_sha256": record["payload_sha256"], "context": context,
                    "translation_peak_to_peak_mm": peak[:3].tolist(),
                    "rotation_peak_to_peak_deg": torch.rad2deg(peak[3:]).tolist()}
                for patch in patches:
                    patch["entry_index"] = len(dataset["entries"])
                dataset["entries"].append(entry)
                dataset["patches"].extend(patches)
                print(json.dumps({"phase":"fixed_patches_ready","entries":len(dataset["entries"]),"case_id":entry["case_id"],"time":actual_t}),flush=True)
                del payload
            atomic_write(output/"dataset.pt", lambda stream: torch.save(dataset, stream))
            manifest = {"format": FORMAT, "scope": SCOPE, "dataset_sha256": file_sha256(output/"dataset.pt"),
                "source_sha256": dataset["source_sha256"], "snapshot_step":dataset["snapshot_step"],
                "snapshot_checkpoint_sha256":checkpoint_sha, "model_config":dataset["model_config"],
                "patch_seed":args.seed, "patches":len(dataset["patches"]),
                "entries":[{k:v for k,v in e.items() if k!="context"} for e in dataset["entries"]],
                "patch_coordinates":[{"entry_index":p["entry_index"],"coords_zyx":p["coords_zyx"]} for p in dataset["patches"]]}
            atomic_json(output/"manifest.json",manifest)
            return manifest
        finally:
            if source is not None:
                source.close()


def load_dataset(path):
    path = Path(path)
    manifest = json.loads(path.with_name("manifest.json").read_text())
    if manifest.get("format") != FORMAT or file_sha256(path) != manifest.get("dataset_sha256"):
        raise ValueError("Frozen patch dataset content/hash mismatch")
    dataset = torch.load(path, map_location="cpu", weights_only=True)
    if (dataset.get("format") != FORMAT or dataset.get("source_sha256") != manifest["source_sha256"]
            or canonical_sha256(dataset["source_provenance"]) != dataset["source_sha256"]
            or canonical_sha256(dataset.get("model_config")) != canonical_sha256(manifest["model_config"])
            or len(dataset["patches"]) != manifest["patches"]):
        raise ValueError("Frozen patch dataset identity mismatch")
    return dataset, manifest


@torch.no_grad()
def evaluate_checkpoint(dataset, checkpoint_path, device="cpu", batch=1, weights="ema"):
    model, config, checkpoint = load_checkpoint(checkpoint_path, device="cpu")
    if (canonical_sha256(asdict(config)) != canonical_sha256(dataset["model_config"])
            or checkpoint["provenance"].get("bridge_source_kind") != "online_operator"
            or checkpoint["provenance"].get("online_source_sha256") != dataset["source_sha256"]
            or checkpoint["provenance"].get("online_source_provenance") != dataset["source_provenance"]):
        raise ValueError("Checkpoint model or original bridge source differs from frozen diagnostic")
    if weights == "raw":
        model.load_state_dict(checkpoint["training_state"]["raw_state_dict"], strict=True)
    elif weights != "ema":
        raise ValueError("Weights must be ema or raw")
    model = model.float().to(device).eval()
    rows = []
    started = time.monotonic()
    for start in range(0,len(dataset["patches"]),batch):
        indices = list(range(start,min(start+batch,len(dataset["patches"]))))
        inputs, targets, masks, times = batch_inputs(dataset,indices,device)
        prediction = model(inputs,times).float()
        for offset,index in enumerate(indices):
            patch = dataset["patches"][index]
            entry = dataset["entries"][patch["entry_index"]]
            rows.append({"patch_index":index,"case_id":entry["case_id"],"time":entry["time"],
                "time_bin":entry["actual_time_bin"],**metric_sums(prediction[offset],targets[offset],masks[offset])})
    result = {"step":int(checkpoint["step"]),"weights":weights,"seconds":time.monotonic()-started,
        "global":aggregate(rows,config.mu_scale),"per_case":{},"per_time_bin":{},"patches":rows}
    for key,field in (("per_case","case_id"),("per_time_bin","time_bin")):
        for value in sorted({row[field] for row in rows}):
            result[key][value] = aggregate([row for row in rows if row[field]==value],config.mu_scale)
    del model
    return result


def evaluate(args):
    from .monitor_eval import snapshot_checkpoint
    output = Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    dataset, manifest = load_dataset(args.dataset)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose cpu explicitly or use the configured environment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"format":"clinical_fm3d.fixed-bridge-evaluation.v1","scope":dataset.get("scope",SCOPE),
        "dataset":str(Path(args.dataset).resolve()),"dataset_sha256":manifest["dataset_sha256"],
        "precision":"float32, autocast and TF32 disabled","results":[]}
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir=str(output/"tb"))
    try:
        for checkpoint_path in args.checkpoints:
            snapshot, digest = snapshot_checkpoint(checkpoint_path, output/"checkpoint_snapshots")
            for kind in (["ema","raw"] if args.weights=="both" else [args.weights]):
                row = evaluate_checkpoint(dataset,snapshot,args.device,args.batch,kind)
                row.update(checkpoint=str(Path(checkpoint_path).resolve()),checkpoint_sha256=digest)
                report["results"].append(row)
                for key in ("mse_net","zero_velocity_mse_net","normalized_mse","velocity_cosine","gain_along_target","prediction_target_rms_ratio"):
                    value=row["global"][key]
                    if value is not None:
                        prefix = "val_fixed" if kind=="ema" else "val_fixed/raw"
                        tag = "zero_velocity_mse" if key=="zero_velocity_mse_net" else key
                        writer.add_scalar(f"{prefix}/{tag}",value,row["step"])
                for time_bin, metrics in row["per_time_bin"].items():
                    for key in ("normalized_mse","velocity_cosine","gain_along_target"):
                        if metrics[key] is not None:
                            writer.add_scalar(f"{prefix}/{time_bin}/{key}",metrics[key],row["step"])
                writer.flush()
                atomic_json(output/"report.json",report)
                print(json.dumps({"step":row["step"],"weights":kind,"global":row["global"]}),flush=True)
            snapshot.rename(snapshot.with_name(f"step_{row['step']:07d}_{digest[:12]}.pt"))
    finally:
        writer.close()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for kind in sorted({r["weights"] for r in report["results"]}):
        values=sorted([r for r in report["results"] if r["weights"]==kind],key=lambda r:r["step"])
        for ax,key,label in zip(axes,("normalized_mse","velocity_cosine","gain_along_target"),("Normalized MSE (zero prediction = 1)","Velocity cosine","Gain along target (ideal = 1)")):
            ax.plot([r["step"] for r in values],[r["global"][key] for r in values],"o-",label=kind)
            ax.set_title(label);ax.set_xlabel("Checkpoint step");ax.grid(alpha=.2);ax.legend()
    axes[0].axhline(1,color="gray",linestyle="--");axes[2].axhline(1,color="gray",linestyle="--")
    fig.suptitle("Fixed synthetic patches on training anatomy; not held-out clinical validation")
    fig.tight_layout();fig.savefig(output/"fixed_velocity_comparison.png",dpi=160);plt.close(fig)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,default=2)
    sub=parser.add_subparsers(dest="command",required=True)
    build=sub.add_parser("build")
    for key in ("checkpoint","bank-dir","output"):
        build.add_argument("--"+key,required=True)
    build.add_argument("--seed",type=int,default=20261020)
    build.add_argument("--patches-per-entry",type=int,default=2)
    build.add_argument("--min-mask-fraction",type=float,default=.9)
    evaluation=sub.add_parser("evaluate")
    evaluation.add_argument("--dataset",required=True)
    evaluation.add_argument("--checkpoints",nargs="+",required=True)
    evaluation.add_argument("--output",required=True)
    evaluation.add_argument("--device",default="cpu")
    evaluation.add_argument("--batch",type=int,default=1)
    evaluation.add_argument("--weights",choices=("ema","raw","both"),default="ema")
    args=parser.parse_args()
    if args.threads<1 or (args.command=="build" and (args.patches_per_entry<1 or not 0<=args.min_mask_fraction<=1)) or (args.command=="evaluate" and args.batch<1):
        parser.error("Invalid thread/batch/patch support settings")
    torch.set_num_threads(args.threads)
    result=build_dataset(args) if args.command=="build" else evaluate(args)
    print(json.dumps({"output":args.output,"scope":SCOPE,"completed":True}))


if __name__=="__main__":
    main()
