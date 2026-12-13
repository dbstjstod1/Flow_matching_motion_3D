"""Shared measured-data and physical-grid contract for clinical comparators.

The existing source/native reconstruction gates validate scanner geometry and
FDK. Their training-purpose contract does not certify an exact clinical forward
model; comparator data consistency is an explicitly unweighted log-domain fit.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
GPU_UUID = "GPU-3792a26b-8db0-3767-894a-2247211fb76e"


def read_manifest(manifest):
    value = json.loads(Path(manifest).read_text()) if isinstance(manifest, (str, Path)) else dict(manifest)
    normals, motions = value["normal_ids"], value["motion_ids"]
    if len(normals) != 8 or len(motions) != 7 or len(set(normals + motions)) != 15:
        raise ValueError("Expected disjoint eight-normal/seven-motion acquisition lists")
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class CaseContext:
    def __init__(self, case_id, manifest, device):
        from clinical.data import load_case, close_case, case_fingerprint, require_gate
        from clinical.runtime import build_operator, load_inputs
        from clinical.roi import ClinicalROI
        self.case_id = case_id
        self.manifest = read_manifest(manifest)
        if case_id not in self.manifest["normal_ids"] + self.manifest["motion_ids"]:
            raise ValueError("Case is outside the frozen study cohort")
        self.device = torch.device(device)
        self._grids = {}
        sample = load_case(self.manifest["package"], case_id)
        try:
            self.fingerprint = case_fingerprint(sample)
            self.gate = require_gate(self.manifest["gate_paths"][case_id], case_id,
                                     self.fingerprint, purpose="training")
            self.op = build_operator(sample, self.gate, device)
            self.roi = ClinicalROI.from_sample_operator_grid(sample, self.op, pad_z_to=256,
                                                            extra_slices=32, center_z=True)
            self.network_mask = self.roi._mask_on(device)
            self.P_nom = self.op.P_nom
            inputs = load_inputs(sample, self.gate, device)
            self.y = inputs["projections"]
            self.projection_mask = inputs["mask"] & self.op.valid_projection_mask
        finally:
            close_case(sample)
        # Cache only the nominal source-native FDK, bound to case/operator/ROI.
        identity = {"case_fingerprint": self.fingerprint,
                    "gate_sha256": self.gate["_report_sha256"],
                    "roi": self.roi.prior_domain,
                    "operator_shape": list(self.op.volume_shape_zyx)}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = Path(self.manifest["run_dir"]) / "cache/nominal" / case_id
        cache.mkdir(parents=True, exist_ok=True)
        meta, vol = cache / "identity.json", cache / "full_mu.npy"
        valid = meta.exists() and vol.exists() and json.loads(meta.read_text()).get("key") == key
        if valid:
            arr = np.load(vol)
            valid = arr.shape == self.op.volume_shape_zyx and np.isfinite(arr).all()
        if valid:
            self.initial_mu = torch.from_numpy(arr).to(device)
        else:
            with torch.no_grad():
                self.initial_mu = self.op.fdk(self.y).detach()
            if not torch.isfinite(self.initial_mu).all():
                raise FloatingPointError("Nonfinite nominal clinical FDK")
            temp = vol.with_name(f"full_mu.tmp.{os.getpid()}.npy")
            np.save(temp, self.initial_mu.cpu().numpy())
            temp.replace(vol)
            save_json(meta, {"key": key, **identity})
        self.initial_net_mu = self.to_network(self.initial_mu).detach()

    def to_network(self, full_mu):
        return self.roi.extract(full_mu)

    def from_network(self, delta):
        return self.roi.lift_delta(delta)

    def lift_network(self, net_mu):
        return self.initial_mu + self.from_network(net_mu - self.initial_net_mu)

    def project(self, net_mu, P=None):
        return self.op.project(self.lift_network(net_mu), self.P_nom if P is None else P)

    def project_views(self, net_mu, P_full, indices):
        """All requested measured detector pixels, with exact matching cameras.

        Chunks are contiguous and ordered, as in the original all-view objective.
        No view subsampling or changed angular weighting is introduced.
        """
        from fm3d.leap_projector import leap_project_3d_batched
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.op.n_views)
            ix = np.arange(start, stop, step)
        elif isinstance(indices, torch.Tensor):
            ix = indices.detach().cpu().numpy()
        else:
            ix = np.asarray(indices)
        if ix.ndim != 1 or len(ix) < 1 or not np.issubdtype(ix.dtype, np.integer):
            raise ValueError("View indices must be a nonempty integer vector")
        start, stop = int(ix[0]), int(ix[-1]) + 1
        if start < 0 or stop > self.op.n_views or not np.array_equal(ix, np.arange(start, stop)):
            raise ValueError("project_views requires a contiguous ascending view chunk")
        dx, dy, dz = self.op.spacing_xyz_mm
        p = self.P_nom if P_full is None else P_full
        full = self.lift_network(net_mu)
        y = leap_project_3d_batched(full[None, None], p[None, start:stop], self.op.u_coords,
                                   self.op.v_coords, dx=dx, dy=dy, dz=dz)[0]
        # Retain only a small number of grids; storing 800 full detector grids
        # would consume several GB of otherwise useful prior-model memory.
        key = (start, stop)
        if key not in self._grids:
            self._grids.clear()
            self._grids[key] = self.op._grid(start, stop, to_native=True)[0]
        return F.grid_sample(y[:, None], self._grids[key], mode="bilinear",
                             padding_mode="zeros", align_corners=False)[:, 0]

    def adjoint(self, sino, P=None):
        return self.to_network(self.op.adjoint(sino, P))

    def close(self):
        self._grids.clear()
        for name in ("op", "roi", "y", "P_nom", "network_mask", "projection_mask",
                     "initial_mu", "initial_net_mu"):
            setattr(self, name, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_case_context(case_id, manifest, device="cuda:0"):
    return CaseContext(case_id, manifest, device)
