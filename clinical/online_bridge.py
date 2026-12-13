"""Deterministic online clinical bridges with CPU-backed full anatomy seeds.

Call prepare_seeds() before constructing the training model. This computes each
normal scan's measured full-support FDK once, or validates its persisted NPY.
The immutable provenance is available after that preparation. draw(seed) changes
no provenance and selects case, time and Akima motion from its own CPU RNG.
Only one clinical operator may be resident; release_gpu() frees it between
bridge refreshes and network optimization without changing the seed cache.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from fm3d.rigid_motion import random_motion
from .data import (case_fingerprint, close_case, file_sha256, load_case,
                   operator_source_hashes, read_json, require_gate)
from .model import acquisition_domain
from .prepare import analytic_bridge_pair
from .roi import ClinicalROI, ROI_CACHE_FORMAT
from .runtime import build_operator, computational_grid, load_inputs
from .train import validate_split


SOURCE_FORMAT = "clinical_fm3d.online-bridge-source.v1"
SEED_FORMAT = "clinical_fm3d.full-fdk-seed.v1"


def _implementation_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("clinical/online_bridge.py", "clinical/prepare.py", "clinical/roi.py", "clinical/model.py", "clinical/measured_bridge.py")
    return {**operator_source_hashes(), **{name: file_sha256(root / name) for name in names}}


def _atomic_write(path, writer):
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path, value):
    encoded = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    _atomic_write(path, lambda stream: stream.write(encoded))


def _stat_identity(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ino)


def _validate_seed_array(array, shape):
    if tuple(array.shape) != tuple(shape) or array.dtype != np.float32:
        raise ValueError("Full FDK seed has the wrong shape or float32 dtype")
    nonempty = False
    for start in range(0, len(array), 8):
        block = array[start:start + 8]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("Full FDK seed must contain finite nonnegative attenuation")
        nonempty = nonempty or bool((block > 0).any())
    if not nonempty:
        raise ValueError("Full FDK seed is empty")


class OnlineBridgeSource:
    """Uniform normal-case draws; full physics precedes fixed native ROI extraction."""

    def __init__(self, package, split_path, gates_path, work_dir, device="cuda:0",
                 seed=20261019, trans_mm=15, rot_deg=20, nodes=10, lowpass_sigma_mm=0.0,
                 network_grid="native", network_pad_z=None, bridge_mode="synthetic_tangent",
                 network_extra_slices=0, network_center_z=False):
        if (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63
                or isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 3
                or not math.isfinite(trans_mm) or not math.isfinite(rot_deg)
                or trans_mm <= 0 or rot_deg <= 0
                or isinstance(lowpass_sigma_mm, bool) or not isinstance(lowpass_sigma_mm, (int, float))
                or not math.isfinite(lowpass_sigma_mm) or lowpass_sigma_mm < 0):
            raise ValueError("Seed, Akima nodes, motion amplitudes and network low-pass sigma must be valid")
        self.lowpass_sigma_mm = float(lowpass_sigma_mm)
        if network_grid not in ("native", "operator"):
            raise ValueError("network_grid must be 'native' (512 ROI) or 'operator' (reconstruction grid)")
        if network_grid == "operator" and self.lowpass_sigma_mm > 0:
            raise ValueError("The operator-grid network domain does not combine with a low-pass")
        self.network_grid = network_grid
        if network_pad_z is not None and (network_grid != "operator" or isinstance(network_pad_z, bool)
                                          or not isinstance(network_pad_z, int) or network_pad_z < 1):
            raise ValueError("network_pad_z is a positive slice count and only applies to the operator-grid domain")
        self.network_pad_z = network_pad_z
        if bridge_mode not in ("synthetic_tangent", "measured_fdk"):
            raise ValueError("bridge_mode must be 'synthetic_tangent' (forward-projected seed) or 'measured_fdk' (raw projections, perturbed matrices)")
        if (isinstance(network_extra_slices, bool) or not isinstance(network_extra_slices, int) or network_extra_slices < 0
                or (network_extra_slices and network_grid != "operator") or (network_center_z and network_grid != "operator")):
            raise ValueError("network_extra_slices / network_center_z are non-negative options of the operator-grid domain")
        self.bridge_mode, self.network_extra_slices, self.network_center_z = bridge_mode, int(network_extra_slices), bool(network_center_z)
        self._projections = {}
        self.package = Path(package).expanduser().resolve()
        self.split_path = Path(split_path).expanduser().resolve()
        self.gates_path = Path(gates_path).expanduser().resolve()
        if self.gates_path.is_dir():
            self.gates_path /= "status.json"
        self.work_dir = Path(work_dir).expanduser().resolve()
        self.device = torch.device(device)
        self.seed, self.trans_mm, self.rot_deg, self.nodes = seed, float(trans_mm), float(rot_deg), nodes
        self._op = self._op_case = None
        self._roi = None
        self._seeds, self._seed_records, self._seed_stats = {}, {}, {}
        self._records = {}
        self._provenance = None
        self._closed = False
        self._sources = _implementation_hashes()
        self._split_hash = file_sha256(self.split_path)
        self._gates_hash = file_sha256(self.gates_path)
        split = read_json(self.split_path)
        rows = validate_split(split)
        if any(row["split"] != "train" for row in rows.values()):
            raise ValueError("Online normal bridge source requires an explicit train-only split")
        manifest = read_json(self.gates_path)
        if (manifest.get("status") != "passed" or not isinstance(manifest.get("cases"), dict)
                or set(manifest["cases"]) != set(rows)):
            raise ValueError("Every selected normal case must have a completed training gate")
        self.case_ids = tuple(sorted(rows))
        domains = []
        try:
            for cid in self.case_ids:
                if Path(cid).name != cid or cid in (".", ".."):
                    raise ValueError("Case identifiers must be safe single path components")
                sample = load_case(self.package, cid)
                try:
                    if int(sample["label"]) != 0:
                        raise ValueError(f"Non-normal case cannot seed online training: {cid}")
                    reviewed = cid in split.get("reviewed_normal_case_ids", [])
                    if not reviewed and split.get("accept_provisional_normal_labels") is not True:
                        raise ValueError(f"{cid}: normal label needs review or explicit provisional-label acceptance")
                    patient_group = sample.get("metadata", {}).get("patient_group_id")
                    if patient_group and rows[cid]["patient_group_id"] != patient_group:
                        raise ValueError(f"{cid}: dataset patient group differs from the split")
                    entry = manifest["cases"][cid]
                    if entry.get("status") != "passed":
                        raise ValueError(f"Training qualification is incomplete: {cid}")
                    gate_path = Path(entry["gate_report"])
                    if not gate_path.is_absolute():
                        gate_path = self.gates_path.parent / gate_path
                    gate_path = gate_path.resolve()
                    fingerprint = case_fingerprint(sample)
                    gate = require_gate(gate_path, cid, fingerprint, purpose="training")
                    settings = gate["settings"]
                    if (settings.get("backend") != "leap" or settings.get("fdk_mode") != "source_native"
                            or settings.get("grid_policy") != "isotropic"
                            or any(settings.get(key) != 1 for key in ("detector_bin", "view_stride"))
                            or (self.network_grid == "native" and settings.get("volume_bin") != 1)
                            or not isinstance(settings.get("volume_bin"), int) or settings.get("volume_bin") < 1):
                        raise ValueError("Online bridges require all-view source-native LEAP gates "
                                         "(full-resolution volume for the native ROI domain)")
                    grid = computational_grid(sample, gate)
                    descriptor = gate["operator"]
                    surrogate = SimpleNamespace(**grid,
                        projection_shape_vu=tuple(descriptor["native_shape_vu"]),
                        P_nom=np.empty((sample["projections"].shape[0], 3, 4)),
                        rectification=SimpleNamespace(pitch_uv_mm=tuple(descriptor["virtual_pitch_uv_mm"])))
                    domain = acquisition_domain(sample, gate, surrogate)
                    roi = (ClinicalROI.from_sample_operator_grid(sample, surrogate, pad_z_to=self.network_pad_z,
                                                                 extra_slices=self.network_extra_slices, center_z=self.network_center_z)
                           if self.network_grid == "operator"
                           else ClinicalROI.from_sample(sample, surrogate, lowpass_sigma_mm=self.lowpass_sigma_mm))
                    if self._roi is None:
                        self._roi = roi
                    elif roi.prior_domain != self._roi.prior_domain:
                        raise ValueError("All online training cases must share the exact native ROI/FOV contract")
                    if domain not in domains:
                        domains.append(domain)
                    self._records[cid] = {"data_fingerprint": fingerprint, "gate_report": str(gate_path),
                        "gate_sha256": file_sha256(gate_path), "operator_settings": copy.deepcopy(settings),
                        "acquisition_domain": domain, "normal_label_reviewed": reviewed,
                        "seed_shape_zyx": list(grid["volume_shape_zyx"]),
                        "seed_spacing_xyz_mm": list(grid["spacing_xyz_mm"])}
                finally:
                    close_case(sample)
        except BaseException:
            self.close()
            raise
        self._base_provenance = {
            "format": SOURCE_FORMAT, "method": "data_tangent_analytic" if self.bridge_mode == "synthetic_tangent" else "measured_fdk_tangent_exact",
            "bridge_mode": self.bridge_mode, "network_extra_slices": self.network_extra_slices, "network_center_z": self.network_center_z,
            "package": str(self.package),
            "split_sha256": self._split_hash, "split": split, "gates_manifest_sha256": self._gates_hash,
            "training_case_ids": list(self.case_ids), "cases": copy.deepcopy(self._records),
            "data_fingerprints": {cid: record["data_fingerprint"] for cid, record in self._records.items()},
            "acquisition_domains": domains, "prior_domains": [copy.deepcopy(self._roi.prior_domain)],
            "network_domain_kind": "native_roi" if self.network_grid == "native" else "operator_grid_roi",
            "development_only": split["development_only"],
            "network_lowpass_sigma_mm": self.lowpass_sigma_mm, "network_grid": self.network_grid,
            "network_pad_z": self.network_pad_z,
            "roi_implementation_sha256": file_sha256(Path(__file__).with_name("roi.py")),
            "implementation_sha256": copy.deepcopy(self._sources),
            "generator": {"base_seed": seed, "case_sampling": "uniform sorted training case IDs",
                          "time_sampling": "uniform [0,1), independently redrawn per draw seed",
                          "motion_family": "Akima", "nodes": nodes, "amplitude_mode": "thies",
                          "translation_parameter_bound_mm": self.trans_mm,
                          "rotation_parameter_bound_degrees": self.rot_deg,
                          "rng": "CPU torch.Generator(draw_seed): case, time, then existing random_motion"},
            "source_volume": "nonnegative full-support FDK of actual measured projections",
            **({"terminal_anchor": "FDK(A(seed_mu,P_nom),P_nom); synthetic static reconstruction",
                "bridge": "L(FDK(A(seed_mu,P((1-t)*theta)),P_nom))",
                "target": "L(-FDK(dA/ds,P_nom)), s=1-t"} if self.bridge_mode == "synthetic_tangent" else
               {"terminal_anchor": "FDK(y_measured, P_nom) (unclamped) = static reconstruction of the RAW projections",
                "bridge": "L(FDK(y_measured, P((1-t)*theta))); Thies regime: static data, perturbed matrices, no simulation",
                "target": "L(-dFDK/ds), exact VD backprojection tangent through the source-native filter chain, s=1-t"}),
            "network_domain": ("L = M G C M S (fixed Gaussian low-pass in the native ROI)" if self.lowpass_sigma_mm > 0
                               else "L = C M S"),
            "clinical_ground_truth": False,
        }

    def _assert_current(self):
        if self._closed:
            raise RuntimeError("Online bridge source is closed")
        if (_implementation_hashes() != self._sources or file_sha256(self.split_path) != self._split_hash
                or file_sha256(self.gates_path) != self._gates_hash):
            raise RuntimeError("Online bridge implementation, split, or gate manifest changed")

    def _open_case(self, cid):
        sample = load_case(self.package, cid)
        try:
            record = self._records[cid]
            if int(sample["label"]) != 0 or case_fingerprint(sample) != record["data_fingerprint"]:
                raise ValueError(f"Online seed case label/data changed: {cid}")
            if file_sha256(record["gate_report"]) != record["gate_sha256"]:
                raise ValueError(f"Training gate changed after online source validation: {cid}")
            gate = require_gate(record["gate_report"], cid, record["data_fingerprint"], purpose="training")
            return sample, gate
        except BaseException:
            close_case(sample)
            raise

    def _operator(self, cid, sample, gate):
        if self._op_case != cid:
            self.release_gpu()
            op = build_operator(sample, gate, device=str(self.device))
            if not getattr(op, "supports_geometry_grad", False) or not hasattr(op, "project_tangent"):
                raise ValueError("Online bridge requires the validated analytic geometry derivative")
            if acquisition_domain(sample, gate, op) != self._records[cid]["acquisition_domain"]:
                raise ValueError("Actual online operator differs from the qualified acquisition domain")
            self._op, self._op_case = op, cid
        return self._op

    def _seed_identity(self, cid):
        record = self._records[cid]
        return {"format": SEED_FORMAT, "case_id": cid, "data_fingerprint": record["data_fingerprint"],
                "gate_sha256": record["gate_sha256"], "operator_settings": record["operator_settings"],
                "shape_zyx": record["seed_shape_zyx"], "spacing_xyz_mm": record["seed_spacing_xyz_mm"],
                "dtype": "float32", "formation": "clamp_min_0(FDK(actual measured full projections))",
                "implementation_sha256": self._sources}

    def prepare_seeds(self):
        """Compute/verify each anatomy seed once, then freeze complete provenance."""
        self._assert_current()
        if self._provenance is not None:
            return
        import fcntl
        seed_dir = self.work_dir / "seeds"
        seed_dir.mkdir(parents=True, exist_ok=True)
        with (self.work_dir / ".seed-cache.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another process is preparing this online seed cache") from exc
            try:
                preparation_started = monotonic()
                for index, cid in enumerate(self.case_ids, start=1):
                    case_started = monotonic()
                    sample, gate = self._open_case(cid)
                    try:
                        path, metadata_path = seed_dir / f"{cid}.npy", seed_dir / f"{cid}.json"
                        reused = path.exists()
                        print(json.dumps({"event": "online_seed_start", "case_id": cid,
                                          "index": index, "total": len(self.case_ids),
                                          "action": "verify_cache" if reused else "reconstruct"}), flush=True)
                        identity = self._seed_identity(cid)
                        if path.exists() != metadata_path.exists():
                            raise ValueError(f"Incomplete seed artifact pair for {cid}; use a fresh work directory")
                        if path.exists():
                            record = read_json(metadata_path)
                            if record.get("identity") != identity or file_sha256(path) != record.get("npy_sha256"):
                                raise ValueError(f"Stale or altered full FDK seed: {cid}")
                        else:
                            self._operator(cid, sample, gate)
                            inputs = load_inputs(sample, gate, device=str(self.device))
                            with torch.no_grad():
                                seed = self._op.fdk(inputs["projections"]).clamp_min(0).detach().cpu().numpy()
                            del inputs
                            _validate_seed_array(seed, identity["shape_zyx"])
                            if case_fingerprint(sample) != identity["data_fingerprint"]:
                                raise ValueError(f"Clinical data changed during seed reconstruction: {cid}")
                            self._assert_current()
                            _atomic_write(path, lambda stream: np.save(stream, seed, allow_pickle=False))
                            record = {"identity": identity, "npy_sha256": file_sha256(path)}
                            _atomic_json(metadata_path, record)
                            del seed
                        array = np.load(path, mmap_mode="r", allow_pickle=False)
                        try:
                            _validate_seed_array(array, identity["shape_zyx"])
                        except BaseException:
                            array._mmap.close()
                            raise
                        self._seeds[cid] = array
                        self._seed_records[cid] = {**record, "path": str(path)}
                        self._seed_stats[cid] = _stat_identity(path)
                    finally:
                        close_case(sample)
                        self.release_gpu()
                    print(json.dumps({"event": "online_seed_ready", "case_id": cid,
                                      "index": index, "total": len(self.case_ids),
                                      "reused": reused, "seconds": round(monotonic() - case_started, 3)}), flush=True)
                provenance = copy.deepcopy(self._base_provenance)
                provenance["seed_cache_sha256"] = {record["path"]: record["npy_sha256"]
                                                    for record in self._seed_records.values()}
                provenance["seed_artifacts"] = copy.deepcopy(self._seed_records)
                # JSON round-trip proves the public contract contains no tensors/Path objects.
                provenance = json.loads(json.dumps(provenance, sort_keys=True, allow_nan=False))
                manifest_path = self.work_dir / "seed_manifest.json"
                if manifest_path.exists() and read_json(manifest_path) != provenance:
                    raise ValueError("Online source provenance differs from the existing seed manifest")
                if not manifest_path.exists():
                    _atomic_json(manifest_path, provenance)
                self._provenance = provenance
                print(json.dumps({"event": "online_seeds_ready", "total": len(self.case_ids),
                                  "seconds": round(monotonic() - preparation_started, 3),
                                  "manifest": str(manifest_path)}), flush=True)
            except BaseException:
                self.release_gpu()
                for value in self._seeds.values():
                    value._mmap.close()
                self._seeds.clear()
                raise

    @property
    def provenance(self):
        if self._provenance is None:
            raise RuntimeError("Call prepare_seeds() before reading immutable online provenance")
        return copy.deepcopy(self._provenance)

    @torch.no_grad()
    def draw(self, draw_seed: int):
        self._assert_current()
        if self._provenance is None:
            raise RuntimeError("Call prepare_seeds() before drawing an online bridge")
        if isinstance(draw_seed, bool) or not isinstance(draw_seed, int) or not 0 <= draw_seed < 2**63:
            raise ValueError("draw_seed must be an integer in [0,2**63)")
        rng = torch.Generator(device="cpu").manual_seed(draw_seed)
        cid = self.case_ids[int(torch.randint(len(self.case_ids), (), generator=rng))]
        time = torch.rand(1, generator=rng)
        sample, gate = self._open_case(cid)
        try:
            seed_record = self._seed_records[cid]
            if _stat_identity(Path(seed_record["path"])) != self._seed_stats[cid]:
                raise ValueError(f"Full FDK seed changed during online training: {cid}")
            op = self._operator(cid, sample, gate)
            theta = random_motion(op.P_nom.shape[0], trans_mm=self.trans_mm, rot_deg=self.rot_deg,
                                  kind="akima", n_nodes=self.nodes, amp_mode="thies",
                                  device=str(self.device), generator=rng)
            if self.bridge_mode == "measured_fdk":
                if cid not in self._projections:        # raw measured projections, cached on the CPU per case
                    from .runtime import load_inputs
                    self._projections[cid] = load_inputs(sample, gate, device="cpu")["projections"].contiguous()
                from .measured_bridge import measured_bridge_pair
                x, velocity = measured_bridge_pair(op, self._projections[cid].to(self.device, non_blocking=True), theta, float(time[0]))
            else:
                # Own CPU staging memory: never expose a writable torch view of a read-only mmap.
                seed_mu = torch.from_numpy(np.array(self._seeds[cid], copy=True)).to(self.device)
                x, velocity = analytic_bridge_pair(op, seed_mu, theta, float(time[0]))
            x = self._roi.extract(x).detach().to(device="cpu", dtype=torch.float32).contiguous()[None]
            velocity = self._roi.extract(velocity).detach().to(device="cpu", dtype=torch.float32).contiguous()[None]
            theta_cpu = theta.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if case_fingerprint(sample) != self._records[cid]["data_fingerprint"]:
                raise ValueError(f"Clinical data changed during online bridge construction: {cid}")
            self._assert_current()
            signature = {"draw_seed": draw_seed, "case_id": cid, "time": float(time[0]),
                         "theta_payload_sha256": hashlib.sha256(memoryview(theta_cpu.numpy()).cast("B")).hexdigest(),
                         "seed_npy_sha256": seed_record["npy_sha256"]}
            record = self._records[cid]
            return {"format": ROI_CACHE_FORMAT, "method": self._base_provenance["method"], "smoke_only": False,
                    "case_id": cid, "data_fingerprint": record["data_fingerprint"],
                    "gate_report": record["gate_report"], "gate_sha256": record["gate_sha256"],
                    "x_t_mu": x, "velocity_mu": velocity, "time": time,
                    "theta_mm_rad": theta_cpu[None], "mask": self._roi.mask,
                    "metadata": {"draw_seed": draw_seed, "draw_signature": signature,
                        "source_label": "normal", "normal_label_reviewed": record["normal_label_reviewed"],
                        "clinical_ground_truth": False, "operator_settings": copy.deepcopy(record["operator_settings"]),
                        "acquisition_domain": copy.deepcopy(record["acquisition_domain"]),
                        "prior_domain": copy.deepcopy(self._roi.prior_domain),
                        "roi_implementation_sha256": self._base_provenance["roi_implementation_sha256"],
                        "spacing_xyz_mm": list(self._roi.native_spacing),
                        "volume_shape_zyx": list(self._roi.mask.shape),
                        "bridge_in_network_domain": "L(x_t), L(velocity); identical fixed linear L=C M S"}}
        finally:
            close_case(sample)

    def release_gpu(self):
        """Drop the sole operator and ROI device masks, keeping CPU seed mmaps."""
        had_operator = self._op is not None
        self._op = self._op_case = None
        if self._roi is not None:
            self._roi._device_masks.clear()
            self._roi._device_support.clear()
        if had_operator:
            gc.collect()
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()

    def close(self):
        self.release_gpu()
        for value in self._seeds.values():
            value._mmap.close()
        self._seeds.clear()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
