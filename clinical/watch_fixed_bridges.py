"""Monitor fixed synthetic velocity diagnostics without changing the trainer.

One latest available checkpoint is evaluated per scheduled step bucket. Results
are immutable; failed buckets remain explicitly failed and are not silently
retried. TensorBoard is rebuilt from durable reports on restart using purge_step=0.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import time

import torch

from .evaluate_fixed_bridges import evaluate_checkpoint, load_dataset
from .monitor_eval import checkpoint_step, snapshot_checkpoint
from .train import atomic_json, file_sha256
from .train_online import StopRequest, canonical_sha256

FORMAT = "clinical_fm3d.fixed-bridge-watch.v1"
METRICS = ("mse_net", "zero_velocity_mse_net", "normalized_mse", "velocity_cosine",
           "gain_along_target", "prediction_target_rms_ratio")


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("clinical/watch_fixed_bridges.py", "clinical/evaluate_fixed_bridges.py",
             "clinical/monitor_eval.py", "clinical/model.py", "clinical/train.py",
             "clinical/train_online.py", "fm3d/prior_patch.py", "fm3d/unet_3d.py")
    return {name: file_sha256(root/name) for name in names}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def due(step, attempted_steps, every, first_step):
    if any(type(v) is not int or v < 1 for v in (step, every, first_step)):
        raise ValueError("Checkpoint step and monitoring schedule must be positive integers")
    if step < first_step:
        return False
    if attempted_steps and step < max(attempted_steps):
        raise ValueError("Checkpoint step moved backward relative to durable evaluations")
    return step//every not in {s//every for s in attempted_steps if s >= first_step}


def protocol(args, dataset, manifest):
    return {"format":FORMAT, "dataset_sha256":manifest["dataset_sha256"],
        "source_sha256":dataset["source_sha256"], "model_config":dataset["model_config"],
        "weights":"ema", "precision":"float32, autocast and TF32 disabled",
        "batch":args.batch, "every":args.every, "first_step":args.first_step,
        "schedule_policy":"latest available checkpoint once per step bucket; missed historical checkpoints are not reconstructed",
        "failure_policy":"record failed checkpoint/bucket; no automatic same-bucket retry",
        "implementation_sha256":source_hashes()}


def require_fixed(path, value):
    if path.exists():
        if canonical_sha256(json.loads(path.read_text())) != canonical_sha256(value):
            raise ValueError(f"Fixed monitoring contract changed: {path}")
    else:
        atomic_json(path,value)


def validate_result(row):
    if type(row.get("step")) is not int or row["step"] < 1 or row.get("weights") != "ema":
        raise ValueError("Fixed monitoring result has an invalid step/weight kind")
    if not isinstance(row.get("checkpoint_sha256"),str) or len(row["checkpoint_sha256"]) != 64:
        raise ValueError("Fixed monitoring result lacks checkpoint content identity")
    for metrics in [row.get("global",{})] + list(row.get("per_time_bin",{}).values()):
        for key in METRICS:
            value = metrics.get(key)
            if value is None and key in ("velocity_cosine","gain_along_target","prediction_target_rms_ratio","normalized_mse"):
                continue
            if not isinstance(value,(float,int)) or not math.isfinite(value):
                raise ValueError(f"Invalid diagnostic metric: {key}")
        if metrics["mse_net"] < 0 or metrics["zero_velocity_mse_net"] < 0:
            raise ValueError("Diagnostic mean squared errors cannot be negative")


def load_records(output, identity_sha, every):
    records = []
    buckets = set()
    for path in sorted(output.glob("step_*/report.json")):
        row = json.loads(path.read_text())
        if (row.get("format") != FORMAT or row.get("protocol_sha256") != identity_sha
                or row.get("status") not in ("completed","failed")
                or type(row.get("step")) is not int or row["step"] < 1
                or path.parent.name != f"step_{row['step']:07d}"):
            raise ValueError("Saved fixed evaluations differ from the locked protocol")
        bucket = row["step"]//every
        if bucket in buckets:
            raise ValueError("Multiple durable fixed evaluations occupy the same step bucket")
        buckets.add(bucket)
        if row["status"] == "completed":
            validate_result(row["result"])
            if row["result"]["step"] != row["step"] or row["result"]["checkpoint_sha256"] != row["checkpoint_sha256"]:
                raise ValueError("Saved diagnostic result does not match its checkpoint record")
        records.append(row)
    return records


def initial_results(args, output, manifest):
    path = output/"initial_results.json"
    if args.initial_report:
        source = Path(args.initial_report)
        report = json.loads(source.read_text())
        if (report.get("format") != "clinical_fm3d.fixed-bridge-evaluation.v1"
                or report.get("dataset_sha256") != manifest["dataset_sha256"]
                or report.get("precision") != "float32, autocast and TF32 disabled"):
            raise ValueError("Historical evaluation report uses another dataset or precision protocol")
        rows = [r for r in report.get("results",[]) if r.get("weights") == "ema"]
        seen = set()
        for row in rows:
            validate_result(row)
            if row["step"] in seen:
                raise ValueError("Historical evaluation has duplicate EMA steps")
            seen.add(row["step"])
        value = {"format":FORMAT,"dataset_sha256":manifest["dataset_sha256"],
                 "source_report_sha256":file_sha256(source),"results":sorted(rows,key=lambda r:r["step"])}
        require_fixed(path,value)
    if not path.exists():
        return []
    value = json.loads(path.read_text())
    if value.get("format") != FORMAT or value.get("dataset_sha256") != manifest["dataset_sha256"]:
        raise ValueError("Historical fixed evaluations differ from the current dataset")
    for row in value["results"]:
        validate_result(row)
    return value["results"]


def write_scalars(writer, row):
    for group, metrics in [("",row["global"])] + [(key+"/",value) for key,value in row["per_time_bin"].items()]:
        for key in METRICS:
            value = metrics.get(key)
            if value is not None:
                tag = "zero_velocity_mse" if key=="zero_velocity_mse_net" else key
                writer.add_scalar(f"val_fixed/{group}{tag}",value,row["step"])
    writer.flush()


def release_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_initialized():
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def run(args):
    if (min(args.every,args.first_step,args.batch,args.threads) < 1
            or not 1 <= args.poll_seconds <= 60 or args.first_step % args.every):
        raise ValueError("Positive settings required; first-step must be a scheduling boundary and poll 1..60 seconds")
    if str(args.device).startswith("cuda") and args.device not in ("cuda","cuda:0"):
        raise ValueError("Use the explicitly selected physical GPU0 as logical cuda:0")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    with (output/".watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another fixed-bridge watcher owns this output") from exc
        dataset,manifest = load_dataset(args.dataset)
        identity = protocol(args,dataset,manifest)
        identity_sha = canonical_sha256(identity)
        require_fixed(output/"protocol.json",identity)
        historical = initial_results(args,output,manifest)
        records = load_records(output,identity_sha,args.every)
        attempted = {r["step"] for r in records} | {r["step"] for r in historical if r["step"] >= args.first_step}
        from torch.utils.tensorboard import SummaryWriter
        # Purge old event tails, then reconstruct the visible curve from immutable reports.
        # This avoids duplicate visible points even if the process died between event
        # publication and acknowledgement; event files themselves remain append-only.
        writer = SummaryWriter(log_dir=str(output/"tb"),purge_step=0)
        completed_by_step = {r["step"]:r for r in historical}
        for record in records:
            if record["status"] == "completed":
                row = record["result"]
                if row["step"] in completed_by_step and canonical_sha256(row) != canonical_sha256(completed_by_step[row["step"]]):
                    writer.close()
                    raise ValueError("Conflicting historical and ongoing evaluation for the same step")
                completed_by_step[row["step"]] = row
        for row in sorted(completed_by_step.values(),key=lambda r:r["step"]):
            write_scalars(writer,row)

        def status(phase,**details):
            value = {"format":FORMAT,"phase":phase,"timestamp_utc":utc_now(),
                "protocol_sha256":identity_sha,"scope":dataset.get("scope"),
                "evaluated_steps":sorted(completed_by_step),"attempted_steps":sorted(attempted),**details}
            atomic_json(output/"status.json",value)
            print(json.dumps(value,allow_nan=False),flush=True)
            return value

        try:
            with StopRequest() as stop:
                release_cuda(args.device)
                while stop.signum is None:
                    snapshot = None
                    current = None
                    if Path(args.checkpoint).exists():
                        current = checkpoint_step(args.checkpoint)
                        if due(current,attempted,args.every,args.first_step):
                            if (file_sha256(args.dataset) != manifest["dataset_sha256"]
                                    or source_hashes() != identity["implementation_sha256"]):
                                raise ValueError("Fixed dataset or evaluator implementation changed while monitoring")
                            try:
                                snapshot,digest = snapshot_checkpoint(args.checkpoint,output/".snapshots")
                                actual = checkpoint_step(snapshot)
                                if not due(actual,attempted,args.every,args.first_step):
                                    continue
                                destination=output/f"step_{actual:07d}"/"report.json"
                                if destination.exists():
                                    raise ValueError("Refusing to overwrite an immutable fixed evaluation")
                                started=time.monotonic()
                                started_utc=utc_now()
                                status("evaluating",checkpoint_step=actual,checkpoint_sha256=digest,
                                       bucket_start=(actual//args.every)*args.every)
                                try:
                                    result=evaluate_checkpoint(dataset,snapshot,args.device,args.batch,"ema")
                                    result.update(checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_sha256=digest)
                                    validate_result(result)
                                    record={"format":FORMAT,"status":"completed","step":actual,
                                        "checkpoint_sha256":digest,"protocol_sha256":identity_sha,
                                        "started_at_utc":started_utc,"completed_at_utc":utc_now(),
                                        "duration_seconds":time.monotonic()-started,"result":result}
                                except Exception as exc:
                                    record={"format":FORMAT,"status":"failed","step":actual,
                                        "checkpoint_sha256":digest,"protocol_sha256":identity_sha,
                                        "started_at_utc":started_utc,"failed_at_utc":utc_now(),
                                        "duration_seconds":time.monotonic()-started,
                                        "error":f"{type(exc).__name__}: {exc}"}
                                atomic_json(destination,record)
                                attempted.add(actual)
                                if record["status"]=="completed":
                                    completed_by_step[actual]=result
                                    write_scalars(writer,result)
                                state=status(record["status"],checkpoint_step=actual,
                                    report=str(destination),duration_seconds=record["duration_seconds"],
                                    error=record.get("error"))
                                if args.once:
                                    return state
                            finally:
                                if snapshot is not None:
                                    snapshot.unlink(missing_ok=True)
                                release_cuda(args.device)
                    state=status("waiting",latest_checkpoint_step=current,
                                 next_bucket_start=max([args.first_step]+[(s//args.every+1)*args.every for s in attempted]))
                    if args.once:
                        return state
                    time.sleep(args.poll_seconds)
                return status("stopped",stop_signal=stop.signum)
        except BaseException as exc:
            status("failed",error=f"{type(exc).__name__}: {exc}",fatal=True)
            raise
        finally:
            writer.close()
            release_cuda(args.device)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","checkpoint","output"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--initial-report")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--every",type=int,default=10000)
    parser.add_argument("--first-step",type=int,default=140000)
    parser.add_argument("--poll-seconds",type=int,default=30)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    run(args)


if __name__=="__main__":main()
