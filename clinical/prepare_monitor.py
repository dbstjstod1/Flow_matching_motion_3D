"""Freeze one actual-motion reconstruction for qualitative prior monitoring.

This uses the reconstruction/geometry/derivative qualification shared with the
training purpose. It does not run a measured-projection motion fit, relax the
blind-inference gate, or add the motion case to the training cohort.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import case_fingerprint, close_case, file_sha256, load_case, require_gate
from .model import acquisition_domain, inference_domain_report, load_checkpoint
from .roi import ClinicalROI
from .runtime import computational_grid
from .train import atomic_write


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default="data/motion3d_dataset")
    parser.add_argument("--case", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-domain-shift", action="store_true",
                        help="prepare a case whose acquisition differs from training as an explicit research view; "
                             "ROI policy, shape and low-pass must still match the checkpoint")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    model, config, checkpoint = load_checkpoint(args.checkpoint, device="cpu")
    del model
    sample = load_case(args.package, args.case)
    try:
        fingerprint = case_fingerprint(sample)
        if int(sample["label"]) != 1 or args.case in checkpoint["provenance"]["training_case_ids"]:
            raise ValueError("Monitor requires one actual motion-labelled case outside the training cohort")
        gate_path = Path(args.gate).resolve()
        gate = require_gate(gate_path, args.case, fingerprint, purpose="training")
        settings = gate["settings"]
        prior_domains = checkpoint["provenance"]["prior_domains"]
        trained_bin = checkpoint["provenance"]["acquisition_domains"][0].get("volume_bin", 1)
        if (settings.get("backend") != "leap" or settings.get("fdk_mode") != "source_native"
                or settings.get("grid_policy") != "isotropic"
                or any(settings.get(name) != 1 for name in ("detector_bin", "view_stride"))
                or settings.get("volume_bin") != trained_bin):
            raise ValueError("Monitor input requires an all-view source-native reconstruction on the trained volume bin")
        grid = computational_grid(sample, gate)
        descriptor = gate["operator"]
        surrogate = SimpleNamespace(**grid,
            projection_shape_vu=tuple(descriptor["native_shape_vu"]),
            P_nom=np.empty((sample["projections"].shape[0], 3, 4)),
            rectification=SimpleNamespace(pitch_uv_mm=tuple(descriptor["virtual_pitch_uv_mm"])))
        domain = acquisition_domain(sample, gate, surrogate)
        domain_report = inference_domain_report(domain, checkpoint["provenance"]["acquisition_domains"],
                                                allow_shift=args.allow_domain_shift)
        roi = ClinicalROI.from_sample_for_domain(sample, surrogate, prior_domains[0])
        domain_shift = None
        if args.allow_domain_shift:
            from .monitor_eval import PRIOR_DOMAIN_SHIFT_INVARIANTS
            if not any(all(roi.prior_domain.get(key) == trained.get(key) for key in PRIOR_DOMAIN_SHIFT_INVARIANTS)
                       for trained in prior_domains):
                raise ValueError("Domain-shift monitoring requires the trained ROI policy, shape and low-pass; "
                                 "only FOV mask and physical spacing may differ")
            domain_shift = {"override_requested": True, **domain_report,
                            "prior_domain_differences": [
                                {"training_domain_index": index,
                                 "differences": {key: {"monitor": roi.prior_domain.get(key), "training": trained.get(key)}
                                                 for key in sorted(set(roi.prior_domain) | set(trained))
                                                 if roi.prior_domain.get(key) != trained.get(key)}}
                                for index, trained in enumerate(prior_domains)],
                            "meaning": "qualitative research view on a different acquisition; not a validated result"}
        else:
            roi.require_prior_domains(prior_domains)
        reconstruction = gate_path.parent / "full_reconstruction_mu.npy"
        full = torch.from_numpy(np.load(reconstruction, allow_pickle=False))
        if not torch.isfinite(full).all():
            raise ValueError("Non-finite monitor reconstruction")
        initial = roi.extract(full).contiguous()
        del full
        if not torch.isfinite(initial).all() or not torch.count_nonzero(initial):
            raise ValueError("Monitor ROI must be finite and nonempty")
        if fingerprint != case_fingerprint(sample):
            raise ValueError("Monitor clinical data changed during preparation")
        payload = {
            "schema_version": "clinical.actual_motion_monitor_input.v1",
            "case_id": args.case, "initial_roi_mu": initial, "fov_mask": roi.mask,
            "spacing_zyx_mm": list(roi.native_spacing[::-1]),
            "prior_domain": roi.prior_domain, "acquisition_domain": domain,
            "case_fingerprint": fingerprint,
            **({"domain_shift": domain_shift} if domain_shift is not None else {}),
            "source_provenance": {
                "purpose": "prior_only_qualitative_monitor", "reconstruction_validated": True,
                "gate_report": str(gate_path), "gate_report_sha256": file_sha256(gate_path),
                "operator_source_hashes": gate["operator_source_hashes"],
                "qualification_scope": "Source reconstruction, geometry, payload and analytic derivative checks; no measured-projection fitting",
                "gate_purpose_evaluations": gate.get("purpose_evaluations", {}),
                "full_reconstruction": str(reconstruction),
                "full_reconstruction_sha256": file_sha256(reconstruction),
                "preparation_source_sha256": file_sha256(__file__),
                "roi_implementation_sha256": file_sha256(Path(__file__).with_name("roi.py")),
                "reference_comparison": gate["native_reference_comparison"],
                "projection_consistency": gate["projection_consistency"],
                "input": "FDK of measured MAR/BH-processed projections, fixed trained ROI/FOV; no synthetic motion",
                "paired_clean_ground_truth": False,
            },
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(output, lambda stream: torch.save(payload, stream))
        summary = {key: value for key, value in payload.items()
                   if key not in {"initial_roi_mu", "fov_mask"}}
        summary.update(input=str(output), input_sha256=file_sha256(output),
                       shape_zyx=list(initial.shape), patch=config.patch)
        output.with_suffix(".json").write_text(json.dumps(summary, indent=2)+"\n")
        print(json.dumps({"input": str(output), "case": args.case, "shape": list(initial.shape),
                          "reconstruction_validated": True,
                          "training_domain_matches": not domain_report["domain_shift"],
                          "domain_shift_override": bool(args.allow_domain_shift)}))
    finally:
        close_case(sample)


if __name__ == "__main__":
    main()
