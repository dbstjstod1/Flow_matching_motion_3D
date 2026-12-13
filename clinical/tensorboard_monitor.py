"""Read-only CPU follower for clinical training and completed image evaluations.

This deliberately lives outside the provenance-bound training process. History
may be atomically rewritten when training resumes; per-tag step watermarks keep
that from replaying old samples. Event files are also inspected on startup to
recover from a monitor crash between flushing events and saving the cursor.

Evaluation reports live at ``<eval-dir>/step_*/report.json`` and contain
``status=completed``, ``step``, ``case_id``, ``images`` (tag -> relative PNG path),
and optionally ``scalars`` (tag -> finite number). Evaluation tags must begin
with ``eval/severe_motion/``. One fixed case is permitted per monitor output.
Immutable ``progress_ode_XX.json`` reports may publish explicitly partial ODE
images under separate progress tags while ``report.json`` remains unfinished.
"""
from __future__ import annotations

import argparse
from collections import deque
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import time


STATE_FORMAT = "clinical_fm3d.tensorboard-monitor.v1"
SCALAR_FIELDS = {
    "synthetic_tangent_mse": "train/fm_loss",
    "lr": "train/lr",
    "gradient_norm_before_clip": "train/gradient_norm_before_clip",
    "optimizer_step_skipped": "train/optimizer_step_skipped",
    "scaler_scale": "train/scaler_scale",
    "ema_decay": "train/ema_decay",
    "effective_batch": "train/effective_batch",
    "microbatch": "train/microbatch",
    "valid_voxel_fraction": "train/valid_voxel_fraction",
    "successful_optimizer_updates": "train/successful_optimizer_updates",
    "skipped_optimizer_updates": "train/skipped_optimizer_updates",
    "elapsed_seconds": "train/elapsed_seconds",
}
STATUS_CODES = {"initializing": 0, "running": 1, "stopped": 2, "completed": 3, "failed": 4}
EVAL_PREFIX = "eval/severe_motion/"
PARTIAL_FORMAT = "clinical.actual_motion_monitor_progress.v1"


def _number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _step(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("step must be a nonnegative integer")
    return value


def _atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _read_json(path):
    try:
        with path.open() as stream:
            return json.load(stream)
    except (FileNotFoundError, json.JSONDecodeError):
        # Writers can be partway through a line/report when polled.
        return None


def _validate_partial(path, report, step):
    """A partial image cannot claim the final-output tag or a different checkpoint."""
    if report.get("format") != PARTIAL_FORMAT:
        raise ValueError("unsupported partial evaluation format")
    directory = re.fullmatch(r"step_(\d+)", path.parent.name)
    if directory is None or int(directory[1]) != step or _step(report.get("checkpoint_step")) != step:
        raise ValueError("partial evaluation checkpoint step does not match its directory/report")
    digest = report.get("checkpoint_sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("partial evaluation requires its checkpoint SHA256")
    completed = _step(report.get("ode_completed"))
    total = _step(report.get("total_ode_steps"))
    if not 0 < completed < total:
        raise ValueError("partial ODE progress must be greater than zero and less than total")
    identity = report.get("evaluation_identity")
    if not isinstance(identity, dict) or _step(identity.get("ode_steps")) != total:
        raise ValueError("partial ODE total differs from fixed evaluation identity")
    name = f"progress_ode_{completed:02d}"
    if path.name != name + ".json":
        raise ValueError("partial ODE filename does not match completed ODE steps")
    if report.get("images") != {EVAL_PREFIX + name: name + ".png"}:
        raise ValueError("partial ODE image must use its own progress tag and PNG")
    if report.get("scalars") not in (None, {}):
        raise ValueError("partial ODE reports cannot publish final evaluation scalars")


class TensorBoardMonitor:
    """Single-writer follower; it never opens a model, operator, or CUDA device."""

    def __init__(self, run_dir, output=None, eval_dir=None, case_id=None):
        self.run_dir = Path(run_dir).resolve()
        self.output = Path(output).resolve() if output else self.run_dir / "tb"
        self.eval_dir = Path(eval_dir).resolve() if eval_dir else None
        if not self.run_dir.is_dir():
            raise ValueError(f"training run directory does not exist: {self.run_dir}")
        self.output.mkdir(parents=True, exist_ok=True)
        self._lock = (self.output / ".monitor.lock").open("a+")
        self.writer = None
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError(f"another monitor holds {self.output}") from None
        try:
            self.state_path = self.output / "monitor_state.json"
            previous = _read_json(self.state_path)
            if self.state_path.exists() and previous is None:
                raise ValueError("monitor state is not valid JSON")
            identity = {"run_dir": str(self.run_dir),
                        "eval_dir": str(self.eval_dir) if self.eval_dir else None}
            if previous is not None and (previous.get("format") != STATE_FORMAT or
                                         previous.get("identity") != identity):
                raise ValueError("monitor output belongs to a different run or evaluation directory")
            self.state = previous or {"format": STATE_FORMAT, "identity": identity,
                "tag_steps": {}, "case_id": case_id, "history_last_step": -1,
                "recent_logged_losses": [], "evaluation_reports": {}}
            if case_id is not None and self.state.get("case_id") not in (None, case_id):
                raise ValueError("requested evaluation case differs from monitor's fixed case")
            if case_id is not None:
                self.state["case_id"] = case_id
            self._recover_events()
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.output), max_queue=10, flush_secs=10)
        except BaseException:
            self.close()
            raise

    def _recover_events(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        accumulator = EventAccumulator(str(self.output), size_guidance={"scalars": 0, "images": 0,
                                                                       "tensors": 0})
        accumulator.Reload()
        tags = accumulator.Tags()
        for category, reader in (("scalars", accumulator.Scalars), ("images", accumulator.Images),
                                 ("tensors", accumulator.Tensors)):
            for tag in tags.get(category, []):
                # SummaryWriter adds /text_summary to text tags in event files.
                key = tag.removesuffix("/text_summary") if category == "tensors" else tag
                values = reader(tag)
                if values:
                    self.state["tag_steps"][key] = max(self.state["tag_steps"].get(key, -1),
                                                       max(event.step for event in values))

    def _scalar(self, tag, value, step):
        if not _number(value) or step <= self.state["tag_steps"].get(tag, -1):
            return 0
        self.writer.add_scalar(tag, float(value), step)
        self.state["tag_steps"][tag] = step
        return 1

    def _text(self, tag, value, step):
        if step <= self.state["tag_steps"].get(tag, -1):
            return 0
        self.writer.add_text(tag, value, step)
        self.state["tag_steps"][tag] = step
        return 1

    def _history(self):
        path = self.run_dir / "history.jsonl"
        if not path.exists():
            return 0
        emitted = 0
        recent = deque(self.state["recent_logged_losses"], maxlen=50)
        # At 500k steps/50-step logging the complete file has only ~10k rows.
        # Re-reading avoids inode/offset races with atomic resume rewrites.
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                try:
                    row = json.loads(line)
                    step = _step(row["step"])
                except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, ValueError):
                    continue
                for field, tag in SCALAR_FIELDS.items():
                    emitted += self._scalar(tag, row.get(field), step)
                for field in ("patch_samples_per_case", "draws_per_case", "batch_case_counts"):
                    for case, value in (row.get(field) or {}).items():
                        emitted += self._scalar(f"cohort/{field}/{case}", value, step)
                if step > self.state["history_last_step"]:
                    loss = row.get("synthetic_tangent_mse")
                    if _number(loss):
                        recent.append(float(loss))
                        emitted += self._scalar("train/fm_loss_logged_ma50", sum(recent)/len(recent), step)
                    self.state["history_last_step"] = step
        self.state["recent_logged_losses"] = list(recent)
        return emitted

    def _training_report(self):
        report = _read_json(self.run_dir / "training_report.json")
        if not isinstance(report, dict):
            return 0
        progress = report.get("progress") or {}
        candidates = [v for v in (report.get("completed_steps"), progress.get("completed_steps"))
                      if isinstance(v, int) and not isinstance(v, bool) and v >= 0]
        step = max(candidates, default=0)
        emitted = self._scalar("monitor/completed_steps", step, step)
        emitted += self._scalar("monitor/status_code", STATUS_CODES.get(report.get("status")), step)
        if report.get("status") in STATUS_CODES:
            emitted += self._scalar(f"monitor/status/{report['status']}", 1, step)
        emitted += self._scalar("monitor/last_checkpoint_step", report.get("last_checkpoint_step"), step)
        emitted += self._scalar("monitor/refresh_duration_seconds", progress.get("refresh_duration_seconds"), step)
        emitted += self._text("monitor/status", json.dumps({"status": report.get("status"),
            "phase": report.get("phase"), "completed_steps": step,
            "status_codes": STATUS_CODES}, ensure_ascii=False, sort_keys=True), step)
        self.state["latest_training_status"] = {"status": report.get("status"),
            "phase": report.get("phase"), "completed_steps": step}
        return emitted

    def _evaluations(self):
        if self.eval_dir is None or not self.eval_dir.exists():
            return 0
        from PIL import Image
        import numpy as np
        candidates = []
        for path in self.eval_dir.glob("step_*/report.json"):
            report = _read_json(path)
            if isinstance(report, dict) and report.get("status") == "completed":
                step = _step(report.get("step"))
                candidates.append((step, path, report, False))
        for path in self.eval_dir.glob("step_*/progress_ode_*.json"):
            report = _read_json(path)
            if isinstance(report, dict) and report.get("status") == "partial":
                step = _step(report.get("step"))
                _validate_partial(path, report, step)
                candidates.append((step, path, report, True))
        emitted = 0
        for step, path, report, partial in sorted(candidates, key=lambda item: (item[0], str(item[1]))):
            case_id = report.get("case_id")
            if not isinstance(case_id, str) or not case_id:
                raise ValueError(f"evaluation has no case_id: {path}")
            if self.state["case_id"] not in (None, case_id):
                raise ValueError(f"evaluation case changed from {self.state['case_id']} to {case_id}")
            identity = report.get("evaluation_identity")
            if "evaluation_identity" in self.state and self.state["evaluation_identity"] != identity:
                raise ValueError("fixed evaluation input/FOV/config identity changed")
            checkpoint_digest = report.get("checkpoint_sha256")
            checkpoint_bindings = self.state.setdefault("evaluation_checkpoint_sha256", {})
            if (str(step) in checkpoint_bindings and checkpoint_digest is not None and
                    checkpoint_bindings[str(step)] != checkpoint_digest):
                raise ValueError("evaluation checkpoint changed for an existing training step")
            relative = str(path.relative_to(self.eval_dir))
            digest = hashlib.sha256(json.dumps(report, sort_keys=True, separators=(",", ":"),
                                              allow_nan=False).encode()).hexdigest()
            previous = self.state["evaluation_reports"].get(relative)
            if previous is not None:
                if previous != {"step": step, "sha256": digest}:
                    raise ValueError(f"immutable evaluation report was modified: {path}")
                continue
            images = report.get("images") or {}
            scalars = report.get("scalars") or {}
            if not isinstance(images, dict) or not isinstance(scalars, dict):
                raise ValueError(f"evaluation images/scalars must be tag mappings: {path}")
            if not images:
                raise ValueError(f"completed evaluation has no images: {path}")
            prepared = []
            for tag, image_path in images.items():
                if not isinstance(tag, str) or not tag.startswith(EVAL_PREFIX):
                    raise ValueError(f"unsupported evaluation image tag: {tag}")
                if not isinstance(image_path, str) or Path(image_path).is_absolute():
                    raise ValueError("evaluation image paths must be relative to their report")
                resolved = (path.parent / image_path).resolve()
                if not resolved.is_relative_to(self.eval_dir):
                    raise ValueError("evaluation image path escapes evaluation directory")
                if (partial and report.get("image_sha256") is not None and
                        hashlib.sha256(resolved.read_bytes()).hexdigest() != report["image_sha256"]):
                    raise ValueError("partial evaluation PNG differs from its published SHA256")
                with Image.open(resolved) as img:
                    prepared.append((tag, np.array(img.convert("RGB"))))
            for tag, value in scalars.items():
                if not isinstance(tag, str) or not tag.startswith(EVAL_PREFIX) or not _number(value):
                    raise ValueError(f"unsupported/nonfinite evaluation scalar: {tag}")
            self.state["case_id"] = case_id
            self.state["evaluation_identity"] = identity
            if checkpoint_digest is not None:
                checkpoint_bindings[str(step)] = checkpoint_digest
            emitted += self._text("eval/severe_motion/case_id", case_id, step)
            if partial:
                emitted += self._text(f"eval/severe_motion/progress_ode_{report['ode_completed']:02d}_status",
                    f"PARTIAL ODE {report['ode_completed']}/{report['total_ode_steps']}; "
                    "prior-only preview; no ground truth or correction-accuracy claim.", step)
            for tag, pixels in prepared:
                if step > self.state["tag_steps"].get(tag, -1):
                    self.writer.add_image(tag, pixels, step, dataformats="HWC")
                    self.state["tag_steps"][tag] = step
                    emitted += 1
            for tag, value in scalars.items():
                emitted += self._scalar(tag, value, step)
            self.state["evaluation_reports"][relative] = {"step": step, "sha256": digest}
        return emitted

    def poll(self):
        emitted = self._text("monitor/notes", "Read-only CPU follower. train/fm_loss_logged_ma50 "
            "is the mean of the last 50 logged losses, not 50 consecutive training steps. "
            "Repeated/backward steps after resume are not replayed. Evaluation images use a fixed case.", 0)
        emitted += self._history()
        emitted += self._training_report()
        emitted += self._evaluations()
        self.writer.flush()
        self.state["last_poll_unix_seconds"] = time.time()
        _atomic_json(self.state_path, self.state)
        return emitted

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if getattr(self, "_lock", None) is not None and not self._lock.closed:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-dir", type=Path)
    parser.add_argument("--case-id")
    parser.add_argument("--poll", type=float, default=10, help="poll interval seconds (0 < poll <= 30)")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.poll <= 30:
        parser.error("--poll must be greater than 0 and at most 30 seconds")
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with TensorBoardMonitor(args.run_dir, args.output, args.eval_dir, args.case_id) as monitor:
        print(json.dumps({"status": "following", "run_dir": str(monitor.run_dir),
                          "tensorboard_dir": str(monitor.output), "pid": os.getpid()}), flush=True)
        while True:
            emitted = monitor.poll()
            if emitted:
                print(json.dumps({"events_added": emitted,
                    "history_last_step": monitor.state["history_last_step"]}), flush=True)
            if args.once or stopping:
                break
            deadline = time.monotonic() + args.poll
            while not stopping and time.monotonic() < deadline:
                time.sleep(min(0.25, max(0, deadline-time.monotonic())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
