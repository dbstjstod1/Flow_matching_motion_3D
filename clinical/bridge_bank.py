"""Lossless, bounded clinical bridge reuse with a separate deterministic producer.

Only the trainer owns bank membership. The producer publishes immutable float32
artifacts, never changes membership, and never deletes files. A checkpoint pins
its bank and active draws until the next checkpoint has been committed. The
original online source and its numerical provenance remain unchanged.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import time

import torch

from .data import file_sha256, read_json
from .online_bridge import OnlineBridgeSource, _atomic_json, _atomic_write
from .roi import ROI_CACHE_FORMAT


BANK_FORMAT = "clinical_fm3d.persistent-bridge-bank.v1"
ENTRY_FORMAT = "clinical_fm3d.lossless-bridge-entry.v1"
WORKER_FORMAT = "clinical_fm3d.bridge-producer.v1"
_SEED_RE = re.compile(r"^draw_(\d{19})\.(?:pt|meta\.json|ready\.json|json)$")


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _valid_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("Bridge draw seed must be an integer in [0, 2**63)")
    return seed


def _stem(seed):
    return f"draw_{_valid_seed(seed):019d}"


def _case_for_seed(case_ids, seed):
    rng = torch.Generator(device="cpu").manual_seed(_valid_seed(seed))
    return case_ids[int(torch.randint(len(case_ids), (), generator=rng))]


def write_worker_config(source, bank_dir):
    """Write the immutable producer configuration after source.prepare_seeds()."""
    root = Path(bank_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = {"format": WORKER_FORMAT, "bank_dir": str(root),
              "expected_source_sha256": canonical_sha256(source.provenance),
              "source": {key: str(getattr(source, key)) for key in
                         ("package", "split_path", "gates_path", "work_dir")}}
    config["source"].update({key: getattr(source, key) for key in
                             ("seed", "trans_mm", "rot_deg", "nodes")})
    sigma = float(getattr(source, "lowpass_sigma_mm", 0.0))
    if sigma > 0:
        config["source"]["lowpass_sigma_mm"] = sigma
    if getattr(source, "network_grid", "native") != "native":
        config["source"]["network_grid"] = source.network_grid
        if getattr(source, "network_pad_z", None) is not None:
            config["source"]["network_pad_z"] = int(source.network_pad_z)
        if getattr(source, "network_extra_slices", 0):
            config["source"]["network_extra_slices"] = int(source.network_extra_slices)
        if getattr(source, "network_center_z", False):
            config["source"]["network_center_z"] = True
    if getattr(source, "bridge_mode", "synthetic_tangent") != "synthetic_tangent":
        config["source"]["bridge_mode"] = source.bridge_mode
    path = root / "worker.json"
    if path.exists() and read_json(path) != config:
        raise ValueError("Bridge bank producer configuration/source changed")
    if not path.exists():
        _atomic_json(path, config)
    return path


def _entry_paths(root, seed):
    base = root / "entries" / _stem(seed)
    return Path(str(base) + ".pt"), Path(str(base) + ".meta.json"), Path(str(base) + ".ready.json")


def _finite(tensor):
    # A full ROI has 84 million voxels: bound temporary validation memory.
    flat = tensor.reshape(-1)
    return all(bool(torch.isfinite(flat[start:start + 2**20]).all())
               for start in range(0, flat.numel(), 2**20))


def _validate_payload(payload, source, seed, *, has_mask):
    provenance = source.provenance
    cid = _case_for_seed(source.case_ids, seed)
    if (payload.get("format") != ROI_CACHE_FORMAT or payload.get("case_id") != cid
            or payload.get("method") not in ("data_tangent_analytic", "measured_fdk_tangent_exact")):
        raise ValueError("Bridge payload case/method differs from deterministic source")
    if payload.get("smoke_only") is not False:
        raise ValueError("Bridge bank rejects smoke-only/unspecified artifacts")
    record = provenance["cases"][cid]
    for key in ("data_fingerprint", "gate_report", "gate_sha256"):
        if payload.get(key) != record[key]:
            raise ValueError(f"Bridge payload {key} differs from qualified source")
    meta = payload.get("metadata", {})
    signature = meta.get("draw_signature", {})
    if (meta.get("draw_seed") != seed or signature.get("draw_seed") != seed
            or signature.get("case_id") != cid):
        raise ValueError("Bridge payload draw identity is inconsistent")
    for key, expected in (("acquisition_domain", record["acquisition_domain"]),
                          ("prior_domain", provenance["prior_domains"][0]),
                          ("operator_settings", record["operator_settings"]),
                          ("roi_implementation_sha256", provenance["roi_implementation_sha256"])):
        if meta.get(key) != expected:
            raise ValueError(f"Bridge payload {key} differs from source provenance")
    if meta.get("clinical_ground_truth") is not False or meta.get("source_label") != "normal":
        raise ValueError("Bridge payload must retain its synthetic/normal provenance")
    shape = tuple(source._roi.mask.shape)
    for key in ("x_t_mu", "velocity_mu", "time", "theta_mm_rad"):
        value = payload.get(key)
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != torch.float32 or not value.is_contiguous() or not _finite(value)):
            raise ValueError(f"Bridge {key} must be finite contiguous CPU float32")
    if (tuple(payload["x_t_mu"].shape) != (1, *shape)
            or tuple(payload["velocity_mu"].shape) != (1, *shape)
            or tuple(payload["time"].shape) != (1,)
            or payload["theta_mm_rad"].ndim != 3 or payload["theta_mm_rad"].shape[0] != 1
            or payload["theta_mm_rad"].shape[1] != record["acquisition_domain"]["view_count"]
            or payload["theta_mm_rad"].shape[-1] != 6):
        raise ValueError("Bridge tensor shapes do not match the source ROI/motion contract")
    if not 0 <= float(payload["time"][0]) < 1 or signature.get("time") != float(payload["time"][0]):
        raise ValueError("Bridge time differs from its deterministic signature")
    theta_hash = hashlib.sha256(memoryview(payload["theta_mm_rad"][0].numpy()).cast("B")).hexdigest()
    if signature.get("theta_payload_sha256") != theta_hash:
        raise ValueError("Bridge theta differs from its deterministic signature")
    seed_hash = provenance["seed_artifacts"][cid]["npy_sha256"]
    if signature.get("seed_npy_sha256") != seed_hash:
        raise ValueError("Bridge anatomy seed differs from source provenance")
    if has_mask:
        mask = payload.get("mask")
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.device.type != "cpu" or not torch.equal(mask, source._roi.mask)):
            raise ValueError("Bridge mask must equal the shared source boolean FOV mask")
    elif "mask" in payload:
        raise ValueError("Stored bridge duplicates the shared FOV mask")


def publish_entry(source, bank_dir, seed):
    """Producer-only: compute and atomically publish one lossless artifact."""
    root = Path(bank_dir)
    (root / "entries").mkdir(parents=True, exist_ok=True)
    path, metadata_path, ready_path = _entry_paths(root, seed)
    if ready_path.exists():
        return read_json(ready_path)
    started = time.monotonic()
    payload = source.draw(seed)
    _validate_payload(payload, source, seed, has_mask=True)
    payload = {key: value for key, value in payload.items() if key != "mask"}
    _atomic_write(path, lambda stream: torch.save(payload, stream))
    metadata = {"format": ENTRY_FORMAT, "draw_seed": seed, "case_id": payload["case_id"],
                "source_sha256": canonical_sha256(source.provenance),
                "payload_sha256": file_sha256(path), "payload_bytes": path.stat().st_size,
                "dtype": "float32", "mask": "shared source ROI; omitted without modification",
                "draw_signature": copy.deepcopy(payload["metadata"]["draw_signature"]),
                "shapes": {key: list(payload[key].shape) for key in
                           ("x_t_mu", "velocity_mu", "time", "theta_mm_rad")}}
    _atomic_json(metadata_path, metadata)
    ready = {"format": ENTRY_FORMAT, "draw_seed": seed, "source_sha256": metadata["source_sha256"],
             "metadata_sha256": file_sha256(metadata_path), "payload_sha256": metadata["payload_sha256"],
             "case_id": payload["case_id"], "generation_seconds": time.monotonic() - started}
    _atomic_json(ready_path, ready)
    return ready


class PersistentBridgeBank:
    """Single trainer bank; fresh membership changes at deterministic step boundaries."""

    def __init__(self, source, bank_dir, *, max_entries=128, min_per_case=2,
                 fresh_every=36, prefetch=4, seed=20261019, wait_timeout=900):
        self.source = source
        self.case_ids = tuple(source.case_ids)
        self.source_sha256 = canonical_sha256(source.provenance)
        if (not self.case_ids or max_entries % len(self.case_ids) or min_per_case < 1
                or max_entries < min_per_case * len(self.case_ids) or fresh_every < 1
                or prefetch < 1 or not math.isfinite(wait_timeout) or wait_timeout <= 0):
            raise ValueError("Invalid bank capacity, balanced case quotas, refresh cadence, or timeout")
        self.root = Path(bank_dir).expanduser().resolve()
        for name in ("entries", "requests", "failures"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self._lock = (self.root / ".client.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock.close()
            raise RuntimeError("Another trainer owns this bridge bank") from exc
        try:
            self.worker_config = write_worker_config(source, self.root)
        except BaseException:
            self._lock.close()
            raise
        self.max_entries, self.min_per_case = int(max_entries), int(min_per_case)
        self.per_case_capacity = self.max_entries // len(self.case_ids)
        self.fresh_every, self.prefetch, self.wait_timeout = int(fresh_every), int(prefetch), float(wait_timeout)
        self.seed = _valid_seed(seed)
        self.config = {"max_entries": self.max_entries, "min_per_case": self.min_per_case,
                       "fresh_every": self.fresh_every, "prefetch": self.prefetch,
                       "seed": self.seed, "source_sha256": self.source_sha256}
        self._rng = random.Random(self.seed)
        self._entries, self._pending = [], []
        self._known, self._verified = {}, {}
        self._active, self._checkpoint_pins = set(), set()
        self._fresh_count, self._last_commit_step = 0, None
        self._prepared, self._closed = False, False
        self.wait_seconds = 0.0

    def _assert_current(self):
        if self._closed:
            raise RuntimeError("Bridge bank is closed")
        if canonical_sha256(self.source.provenance) != self.source_sha256:
            raise ValueError("Bridge bank source provenance changed")

    def _request(self, seed):
        self._assert_current()
        _valid_seed(seed)
        value = {"format": WORKER_FORMAT, "draw_seed": seed, "source_sha256": self.source_sha256,
                 "case_id": _case_for_seed(self.case_ids, seed)}
        path = self.root / "requests" / (_stem(seed) + ".json")
        if path.exists() and read_json(path) != value:
            raise ValueError("Existing bridge producer request has conflicting identity")
        if not path.exists():
            _atomic_json(path, value)

    def _read_record(self, seed, *, expected=None, verify_payload=False):
        path, metadata_path, ready_path = _entry_paths(self.root, seed)
        ready = read_json(ready_path)
        if (ready.get("format") != ENTRY_FORMAT or ready.get("draw_seed") != seed
                or ready.get("source_sha256") != self.source_sha256
                or ready.get("case_id") != _case_for_seed(self.case_ids, seed)):
            raise ValueError("Bridge ready record has stale or inconsistent identity")
        if expected is not None and ready != expected:
            raise ValueError("Bridge entry differs from checkpoint-pinned identity")
        if file_sha256(metadata_path) != ready.get("metadata_sha256"):
            raise ValueError("Bridge metadata checksum mismatch")
        metadata = read_json(metadata_path)
        if (metadata.get("format") != ENTRY_FORMAT or metadata.get("draw_seed") != seed
                or metadata.get("source_sha256") != self.source_sha256
                or metadata.get("case_id") != ready["case_id"]
                or metadata.get("payload_sha256") != ready.get("payload_sha256")
                or metadata.get("payload_bytes") != path.stat().st_size):
            raise ValueError("Bridge metadata/payload identity mismatch")
        stat = path.stat()
        identity = (stat.st_size, stat.st_mtime_ns, stat.st_ino, ready["payload_sha256"])
        if verify_payload and self._verified.get(seed) != identity:
            if file_sha256(path) != ready["payload_sha256"]:
                raise ValueError("Bridge payload checksum mismatch")
            self._verified[seed] = identity
        self._known[seed] = ready
        return ready

    def _wait_record(self, seed):
        started = time.monotonic()
        self._request(seed)
        ready_path = _entry_paths(self.root, seed)[2]
        failure = self.root / "failures" / (_stem(seed) + ".json")
        while not ready_path.exists():
            if failure.exists():
                raise RuntimeError(f"Bridge producer failed for {seed}: {read_json(failure).get('error')}")
            fatal = self.root / "worker_error.json"
            if fatal.exists():
                raise RuntimeError(f"Bridge producer stopped: {read_json(fatal).get('error')}")
            if time.monotonic() - started > self.wait_timeout:
                raise TimeoutError(f"Bridge producer timed out waiting for {seed}; inspect worker_status.json")
            time.sleep(.1)
        self.wait_seconds += time.monotonic() - started
        return self._read_record(seed, expected=self._known.get(seed), verify_payload=True)

    def _new_seed(self, cid):
        occupied = {record["draw_seed"] for record in self._entries} | set(self._pending) | self._active | set(self._known)
        while True:
            seed = self._rng.randrange(2**63)
            if seed not in occupied and _case_for_seed(self.case_ids, seed) == cid:
                return seed

    def _fill_prefetch(self):
        while len(self._pending) < self.prefetch:
            cid = self.case_ids[(self._fresh_count + len(self._pending)) % len(self.case_ids)]
            seed = self._new_seed(cid)
            self._pending.append(seed)
            self._request(seed)

    def prepare(self, parent_draw_seeds=None):
        if self._prepared:
            raise RuntimeError("Bridge bank was already prepared/restored")
        self._assert_current()
        parent = list(dict.fromkeys(parent_draw_seeds or []))
        self.set_active_draw_seeds(parent)
        planned = list(parent)
        for cid in self.case_ids:
            count = sum(_case_for_seed(self.case_ids, seed) == cid for seed in planned)
            while count < self.min_per_case:
                seed = self._new_seed(cid)
                if seed not in planned:
                    planned.append(seed)
                    count += 1
        for seed in planned:
            self._request(seed)
        for seed in planned:
            record = self._wait_record(seed)
            # Parent draws remain active/pinned even if unusually concentrated in one case.
            if sum(entry["case_id"] == record["case_id"] for entry in self._entries) < self.per_case_capacity:
                self._entries.append(record)
        self._prepared = True
        self._fill_prefetch()
        return self.snapshot_state()

    def get(self, actual_draw_seed):
        seed = _valid_seed(actual_draw_seed)
        self._assert_current()
        record = self._wait_record(seed)
        path = _entry_paths(self.root, seed)[0]
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        _validate_payload(payload, self.source, seed, has_mask=False)
        if payload["metadata"]["draw_signature"] != read_json(_entry_paths(self.root, seed)[1])["draw_signature"]:
            raise ValueError("Bridge payload signature differs from its metadata")
        payload["mask"] = self.source._roi.mask
        # These fields explicitly distinguish selection from the actual saved motion draw.
        payload["metadata"]["bank_entry_id"] = _stem(seed)
        payload["metadata"]["actual_motion_draw_seed"] = seed
        payload["metadata"]["bank_payload_sha256"] = record["payload_sha256"]
        return payload

    def draw_cached(self, selection_seed):
        self._assert_current()
        if not self._prepared or not self._entries:
            raise RuntimeError("Prepare/restore the bridge bank before selecting")
        rng = torch.Generator(device="cpu").manual_seed(_valid_seed(selection_seed))
        # Uniform cases even during growth; uniformly select one artifact within that case.
        cid = self.case_ids[int(torch.randint(len(self.case_ids), (), generator=rng))]
        choices = [entry for entry in self._entries if entry["case_id"] == cid]
        entry = choices[int(torch.randint(len(choices), (), generator=rng))]
        payload = self.get(entry["draw_seed"])
        payload["metadata"]["bank_selection_seed"] = selection_seed
        return payload

    def advance(self, step):
        if not self._prepared:
            raise RuntimeError("Prepare/restore bridge bank before advancing")
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError("Training step must be a positive integer")
        if self._last_commit_step is not None and step < self._last_commit_step:
            raise ValueError("Bridge refresh step cannot move backward")
        if step % self.fresh_every or step == self._last_commit_step:
            return None
        seed = self._pending[0]
        wait_before = self.wait_seconds
        record = self._wait_record(seed)
        matching = [entry for entry in self._entries if entry["case_id"] == record["case_id"]]
        removed = None
        if len(matching) >= self.per_case_capacity:
            removed = matching[0]
            self._entries.remove(removed)
        self._entries.append(record)
        self._pending.pop(0)
        self._fresh_count += 1
        self._last_commit_step = step
        self._fill_prefetch()
        return {"step": step, "draw_seed": seed, "case_id": record["case_id"],
                "evicted_draw_seed": None if removed is None else removed["draw_seed"],
                "bank_entries": len(self._entries), "producer_wait_seconds": self.wait_seconds - wait_before}

    def set_active_draw_seeds(self, seeds):
        self._active = {_valid_seed(seed) for seed in seeds}

    def snapshot_state(self):
        if not self._prepared:
            raise RuntimeError("Cannot snapshot an unprepared bridge bank")
        return copy.deepcopy({"format": BANK_FORMAT, "config": self.config,
            "entries": self._entries, "pending_draw_seeds": self._pending,
            "rng_state": self._rng.getstate(), "fresh_count": self._fresh_count,
            "last_commit_step": self._last_commit_step,
            "active_draw_seeds": sorted(self._active),
            "active_records": [self._known[seed] for seed in sorted(self._active) if seed in self._known]})

    def restore(self, state):
        self._assert_current()
        if self._prepared:
            raise RuntimeError("Cannot restore an already prepared bridge bank")
        if state.get("format") != BANK_FORMAT or state.get("config") != self.config:
            raise ValueError("Checkpoint bridge bank configuration/source changed")
        records = state.get("entries", [])
        seeds = [record["draw_seed"] for record in records]
        if (not records or len(seeds) != len(set(seeds)) or len(seeds) > self.max_entries
                or any(not self.min_per_case <= sum(r["case_id"] == cid for r in records) <= self.per_case_capacity
                       for cid in self.case_ids)):
            raise ValueError("Checkpoint bridge bank membership violates balanced capacity")
        pending = state.get("pending_draw_seeds", [])
        if len(pending) != self.prefetch or len(pending) != len(set(pending)) or set(pending) & set(seeds):
            raise ValueError("Checkpoint bridge bank prefetch plan is inconsistent")
        for record in records + state.get("active_records", []):
            self._read_record(record["draw_seed"], expected=record)
        for seed in pending:
            _valid_seed(seed)
        def tuples(value):
            return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
        self._rng.setstate(tuples(state["rng_state"]))
        self._entries = copy.deepcopy(records)
        self._pending = list(pending)
        self._fresh_count, self._last_commit_step = state["fresh_count"], state["last_commit_step"]
        self.set_active_draw_seeds(state["active_draw_seeds"])
        if self._active != {record["draw_seed"] for record in state.get("active_records", [])}:
            raise ValueError("Checkpoint lacks identities for active bridge artifacts")
        self._checkpoint_pins = set(seeds) | self._active | set(pending)
        self._prepared = True
        for seed in self._pending:
            self._request(seed)

    def checkpoint_committed(self, state, active_draw_seeds=None):
        """Acknowledge an already atomically committed checkpoint, then collect safely."""
        if state.get("format") != BANK_FORMAT or state.get("config") != self.config:
            raise ValueError("Cannot pin a checkpoint from a different bridge bank")
        active = state["active_draw_seeds"] if active_draw_seeds is None else active_draw_seeds
        self._checkpoint_pins = ({record["draw_seed"] for record in state["entries"]}
                                 | set(active) | set(state["pending_draw_seeds"]))
        return self.collect_garbage()

    def collect_garbage(self):
        pins = ({record["draw_seed"] for record in self._entries} | set(self._pending)
                | self._active | self._checkpoint_pins)
        removed = []
        for path in (self.root / "entries").glob("draw_*.ready.json"):
            match = _SEED_RE.match(path.name)
            if not match:
                continue
            seed = int(match.group(1))
            if seed in pins:
                continue
            # Only entries of this exact source may be collected; unrelated files stay untouched.
            ready = read_json(path)
            if ready.get("format") != ENTRY_FORMAT or ready.get("source_sha256") != self.source_sha256:
                continue
            # Remove request while its ready marker still exists, preventing regeneration.
            for directory in ("requests", "failures"):
                (self.root / directory / (_stem(seed) + ".json")).unlink(missing_ok=True)
            for artifact in _entry_paths(self.root, seed):
                artifact.unlink(missing_ok=True)
            self._known.pop(seed, None)
            self._verified.pop(seed, None)
            removed.append(seed)
        return removed

    state_dict = snapshot_state
    load_state_dict = restore

    def close(self):
        if not self._closed:
            self._closed = True
            self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def run_worker(config_path, *, device="cuda:0", idle_timeout=0, threads=4):
    """Standalone producer; select physical GPU with CUDA_VISIBLE_DEVICES externally."""
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("Producer CPU thread count must be a positive integer")
    torch.set_num_threads(threads)
    config = read_json(config_path)
    if config.get("format") != WORKER_FORMAT:
        raise ValueError("Invalid clinical bridge producer configuration")
    root = Path(config["bank_dir"]).resolve()
    lock = (root / ".worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError("Another producer owns this bridge bank") from exc
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    source = None
    completed, last_work, last_idle_status = 0, time.monotonic(), 0.
    runtime = {"device": device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "cpu_threads": threads}
    try:
        (root / "worker_error.json").unlink(missing_ok=True)
        for directory in ("entries", "requests", "failures"):
            (root / directory).mkdir(parents=True, exist_ok=True)
        _atomic_json(root / "worker_status.json", {"status": "preparing", "pid": os.getpid(), **runtime})
        source = OnlineBridgeSource(**config["source"], device=device)
        source.prepare_seeds()
        if canonical_sha256(source.provenance) != config["expected_source_sha256"]:
            raise ValueError("Producer source provenance differs from trainer configuration")
        while not stopping and not (root / "STOP").exists():
            jobs = []
            for path in (root / "requests").glob("draw_*.json"):
                try:
                    jobs.append((path.stat().st_mtime_ns, path.name, path))
                except FileNotFoundError:  # Trainer collected an already-published request.
                    continue
            jobs = [record[2] for record in sorted(jobs)]
            selected = None
            for job in jobs:
                match = _SEED_RE.match(job.name)
                if not match:
                    raise ValueError(f"Malformed producer job filename: {job.name}")
                seed = int(match.group(1))
                if not _entry_paths(root, seed)[2].exists() and not (root / "failures" / job.name).exists():
                    selected = (job, seed)
                    break
            if selected is None:
                source.release_gpu()
                if time.monotonic() - last_idle_status >= 5:
                    _atomic_json(root / "worker_status.json", {"status": "idle", "pid": os.getpid(),
                                                              "completed": completed, **runtime})
                    last_idle_status = time.monotonic()
                if idle_timeout > 0 and time.monotonic() - last_work > idle_timeout:
                    break
                time.sleep(.25)
                continue
            job, seed = selected
            try:
                request = read_json(job)
            except FileNotFoundError:
                continue
            try:
                if request != {"format": WORKER_FORMAT, "draw_seed": seed,
                               "source_sha256": config["expected_source_sha256"],
                               "case_id": _case_for_seed(source.case_ids, seed)}:
                    raise ValueError("Producer job/source identity mismatch")
                _atomic_json(root / "worker_status.json", {"status": "generating", "pid": os.getpid(),
                                                          "draw_seed": seed, "completed": completed, **runtime})
                record = publish_entry(source, root, seed)
                completed += 1
                last_work = time.monotonic()
                print(json.dumps({"event": "bridge_entry_ready", **record}), flush=True)
            except BaseException as exc:
                _atomic_json(root / "failures" / job.name,
                             {"draw_seed": seed, "error": f"{type(exc).__name__}: {exc}"})
                raise
        _atomic_json(root / "worker_status.json", {"status": "stopped", "pid": os.getpid(),
                                                  "completed": completed, **runtime})
    except BaseException as exc:
        _atomic_json(root / "worker_error.json", {"error": f"{type(exc).__name__}: {exc}", "pid": os.getpid()})
        raise
    finally:
        if source is not None:
            source.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--config", required=True)
    worker.add_argument("--device", default="cuda:0")
    worker.add_argument("--idle-timeout", type=float, default=0)
    worker.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run_worker(args.config, device=args.device, idle_timeout=args.idle_timeout, threads=args.threads)


if __name__ == "__main__":
    main()
