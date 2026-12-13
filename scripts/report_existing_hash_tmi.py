"""Rebuild TMI evidence from the existing 16-level Hash-INR cohorts, on CPU only.

This reads the archived geometry/image-linear results and verifies their hashes
against the earlier Hash-INR audit. It never runs inference or edits a manuscript.
The Akima-era comparison record is used only for unchanged uncorrected-FDK image
scores; all proposed-method results come from the original Hash-INR result.pt files.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fm3d.dataset_cq500 import select_series, split_patients
from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
from fm3d.rigid_motion import (_project_points, apply_rigid_motion,
                              rigid_motion_matrices, sphere_points, zero_centre_gauge)

AUDIT = ROOT / "docs/tmi/provenance/hash_results_audit.json"
COLD_REFERENCE = ROOT / "docs/arxiv/codex_review/arxiv_by_codex/akima_revision_20260909/main_results.json"
ROOTS = {"geometry": ROOT / "data/fm3d_test30_databridge", "linear": ROOT / "data/linbridge_test30"}
FIELDS = ("psnr", "ssim", "fdk_psnr", "fdk_ssim", "rpe")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stats(values):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Empty or nonfinite metric")
    return dict(n=len(values), mean=float(values.mean()), sd=float(values.std(ddof=0)))


def rpe(theta, truth_uv, P, points, *, center=True):
    theta = zero_centre_gauge(theta.double()) if center else theta.double()
    uv = _project_points(apply_rigid_motion(P, rigid_motion_matrices(theta)), points)
    return float((uv - truth_uv).norm(dim=-1).mean())


def original_runtime(audit):
    path = ROOT / audit["runtime"]["main_hash_cohort"]["source"]
    text = path.read_text()
    starts = re.findall(r"^##### (p\d{2}) :: split=test run=(\d+) seed=(\d+) :: (\d\d:\d\d:\d\d) #####", text, re.M)
    if [(p, int(i), int(seed)) for p, i, seed, _ in starts] != [(f"p{i:02d}", i, 1000 + i) for i in range(30)]:
        raise RuntimeError("Original runtime log does not contain exactly the paired 30 cases.")
    end = re.search(r"\[chain-dbe \d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)\] step 2 done -- 30/30", text)
    if not end:
        raise RuntimeError("Missing original cohort runtime endpoint")
    times = [datetime.datetime.strptime(row[3], "%H:%M:%S") for row in starts]
    times.append(datetime.datetime.strptime(end.group(1), "%H:%M:%S"))
    seconds = {row[0]: float((times[i + 1] - times[i]).total_seconds() % (24 * 3600)) for i, row in enumerate(starts)}
    if seconds != audit["runtime"]["main_hash_cohort"]["per_patient_seconds"]:
        raise RuntimeError("Original driver intervals differ from the prior Hash-INR audit")
    return path, seconds


def collect():
    torch.set_num_threads(4)
    audit = json.loads(AUDIT.read_text())
    cold = {row["patient"]: row["cold"] for row in json.loads(COLD_REFERENCE.read_text())["rows"]}
    runtime_path, runtime_seconds = original_runtime(audit)
    index_path = ROOT / "data/CQ500/_cq500_index.json"
    test = split_patients(select_series(json.loads(index_path.read_text())))["test"][:30]
    sources = {str(p.relative_to(ROOT)): sha(p) for p in (AUDIT, COLD_REFERENCE, runtime_path, index_path)}
    for relative, proof in audit["frozen_code_checks"].items():
        digest = sha(ROOT / relative)
        if digest != proof["sha256"]:
            raise RuntimeError(f"Archived estimator/protocol code changed: {relative}")
        sources[relative] = digest
    P = build_conebeam_orbit(ConeBeam3DConfig.thies(n_views=360), device="cpu", dtype=torch.float64)
    points = sphere_points(device="cpu", dtype=torch.float64)
    truth_by_patient, arms = {}, {}
    uncorrected_mae = []
    for arm, root in ROOTS.items():
        previous = {r["patient"]: r for r in audit["cohorts"][arm]["rows"]}
        if set(previous) != {f"p{i:02d}" for i in range(30)}:
            raise RuntimeError("Prior Hash-INR audit has an incomplete cohort")
        rows, curves = [], []
        for i in range(30):
            tag = f"p{i:02d}"
            folder = root / tag
            for filename, old_key in (("result.pt", "result_sha256"), ("snaps/meta.pt", "meta_sha256")):
                path = folder / filename
                digest = sha(path)
                if digest != previous[tag][old_key]:
                    raise RuntimeError(f"Archived Hash-INR evidence changed: {path}")
                sources[str(path.relative_to(ROOT))] = digest
            args = torch.load(folder / "snaps/meta.pt", map_location="cpu", weights_only=False)["args"]
            expected = dict(split="test", run=i, seed=1000+i, motion_kind="akima", trans_mm=10., rot_deg=10.,
                            n_steps=50, per=200, estimator="net", loss="l2", lr=None, views_per_iter=24,
                            est_coarse=2, est_coarse_until=.5, dc_op="cg", cg_iters=5, cg_lam=0.,
                            tv_iters=5, tv_step=.015, kappa=.3, theta_avg=1, patch_offsets=2,
                            blend="uniform", context="global", prior_amp=True, compile=True)
            if any(args.get(k) != v for k, v in expected.items()):
                raise RuntimeError(f"Archived Hash-INR protocol differs: {folder}")
            if args.get("prior", "fm") != "fm":
                raise RuntimeError(f"Unexpected image prior: {folder}")
            checkpoint = ROOT / ("logs/fm3d_databridge/ckpt_iter500000.pth" if arm == "geometry" else "logs/fm3d_linbridge/ckpt_iter500000.pth")
            if (ROOT / args["ckpt"]).resolve() != checkpoint:
                raise RuntimeError(f"Unexpected prior checkpoint: {folder}")
            result = torch.load(folder / "result.pt", map_location="cpu", weights_only=False, mmap=True)
            if result["theta_hist"].shape != (50, 360, 6) or not torch.equal(result["theta"], result["theta_hist"][-1]):
                raise RuntimeError(f"Incomplete trajectory: {folder}")
            for key in ("theta", "theta_true", "theta_hist", "x_t", "x_final"):
                if not torch.isfinite(result[key]).all():
                    raise RuntimeError(f"Nonfinite archived result {key}: {folder}")
            tt = result["theta_true"].double()
            if tag in truth_by_patient and not torch.equal(result["theta_true"], truth_by_patient[tag]):
                raise RuntimeError(f"Bridge-arm motion pairing differs: {tag}")
            truth_by_patient[tag] = result["theta_true"].clone()
            true_uv = _project_points(apply_rigid_motion(P, rigid_motion_matrices(tt)), points)
            curve = [rpe(torch.zeros_like(tt), true_uv, P, points, center=False)]
            curve += [rpe(t, true_uv, P, points) for t in result["theta_hist"]]
            th = zero_centre_gauge(result["theta"].double())
            error = (th - tt).abs().mean(0).numpy()
            error[3:] = np.degrees(error[3:])
            if arm == "geometry":
                cold_error = tt.abs().mean(0).numpy()
                cold_error[3:] = np.degrees(cold_error[3:])
                uncorrected_mae.append(cold_error)
            row = dict(patient=tag, cq500_patient_id=test[i]["patient"], split="test", run=i, seed=1000+i,
                       result=str((folder / "result.pt").relative_to(ROOT)), result_sha256=previous[tag]["result_sha256"],
                       psnr=result["final_xt"]["psnr_aligned"], ssim=result["final_xt"]["ssim_aligned"],
                       fdk_psnr=result["final"]["psnr_aligned"], fdk_ssim=result["final"]["ssim_aligned"],
                       rpe=curve[-1], mae=error.tolist(),
                       static_psnr=result["sfdk_vs_gt"]["psnr_aligned"], static_ssim=result["sfdk_vs_gt"]["ssim_aligned"],
                       runtime_seconds=runtime_seconds[tag] if arm == "geometry" else None,
                       isolated_gpu=None, unique_pose_rows=int(torch.unique(result["theta"], dim=0).shape[0]))
            for key in FIELDS:
                old = previous[tag]["rpe_mm" if key == "rpe" else key]
                if not math.isclose(row[key], old, rel_tol=1e-9, abs_tol=1e-9):
                    raise RuntimeError(f"Raw result differs from prior audit: {arm} {tag} {key}")
            if not np.allclose(error, previous[tag]["mae"], rtol=1e-9, atol=1e-9):
                raise RuntimeError(f"Raw component MAE differs from prior audit: {arm} {tag}")
            rows.append(row)
            curves.append(curve)
            if (i + 1) % 10 == 0:
                print(f"Verified {arm}: {i+1}/30 raw results and all51 RPE states", flush=True)
        a = np.asarray(curves)
        cross = np.flatnonzero(a.mean(0) <= .5)
        arms[arm] = dict(rows=rows, summary={key: stats([r[key] for r in rows]) for key in FIELDS},
                         mae=np.mean([r["mae"] for r in rows], axis=0).tolist(),
                         mae_sd=np.std([r["mae"] for r in rows], axis=0, ddof=0).tolist(),
                         rpe_curves=curves, mean_rpe_curve=a.mean(0).tolist(), sd_rpe_curve=a.std(0, ddof=0).tolist(),
                         first_mean_rpe_at_most_half_mm=int(cross[0]) if len(cross) else None,
                         runtime_minutes=stats([r["runtime_seconds"] / 60 for r in rows]) if arm == "geometry" else None)
    baselines = {r["patient"]: r for r in audit["baselines"]["rows"]}
    comparators = {}
    for method, prefix, keys in (("autofocus", "autofocus", ("psnr", "ssim", "rpe")),
                                 ("jrm", "jrm", FIELDS)):
        comparators[method] = {key: stats([row[prefix + "_" + ("rpe_mm" if key == "rpe" else key)] for row in baselines.values()]) for key in keys}
        components = [row[prefix + "_mae"] for row in baselines.values()]
        comparators[method].update(mae=np.mean(components, axis=0).tolist(), mae_sd=np.std(components, axis=0, ddof=0).tolist())
    comparators["uncorrected"] = {key: stats([row[key] for row in cold.values()]) for key in ("psnr", "ssim")}
    comparators["uncorrected"].update(rpe=stats(np.asarray(arms["geometry"]["rpe_curves"])[:, 0]),
                                    mae=np.mean(uncorrected_mae, axis=0).tolist(),
                                    mae_sd=np.std(uncorrected_mae, axis=0, ddof=0).tolist())
    g, l = arms["geometry"], arms["linear"]
    paired = {}
    for key in ("psnr", "ssim", "rpe"):
        diff = np.array([a[key] - b[key] for a, b in zip(g["rows"], l["rows"])])
        paired[key] = dict(geometry_minus_linear=float(diff.mean()), sd_difference=float(diff.std(ddof=0)),
                           geometry_wins=int((diff < 0 if key == "rpe" else diff > 0).sum()), ties=int((diff == 0).sum()))
    paired["rpe_reduction_percent"] = 100 * (1 - g["summary"]["rpe"]["mean"] / l["summary"]["rpe"]["mean"])
    wins = {}
    for own, other, key, sign in [("psnr", "jrm", "psnr", 1), ("ssim", "jrm", "ssim", 1),
                                  ("fdk_psnr", "jrm", "fdk_psnr", 1), ("fdk_ssim", "jrm", "fdk_ssim", 1), ("rpe", "jrm", "rpe_mm", -1),
                                  ("psnr", "autofocus", "psnr", 1), ("ssim", "autofocus", "ssim", 1),
                                  ("fdk_psnr", "autofocus", "psnr", 1), ("fdk_ssim", "autofocus", "ssim", 1), ("rpe", "autofocus", "rpe_mm", -1),
                                  ("psnr", "uncorrected", "psnr", 1), ("ssim", "uncorrected", "ssim", 1)]:
        diff = np.array([r[own] - (cold[r["patient"]][key] if other == "uncorrected" else baselines[r["patient"]][other + "_" + key]) for r in g["rows"]])
        wins[own + "_vs_" + other] = dict(n_better=int((sign * diff > 0).sum()), mean_difference=float(diff.mean()))
    runtime_scope = audit["runtime"]["main_hash_cohort"]["scope"]
    return dict(schema="cq500.existing_hash.restored_results.v1", created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                n=30, arms=arms, comparators=comparators, bridge_comparison=paired, patient_comparisons=wins,
                estimator_configuration=audit["simulation_hash_configuration"],
                estimator_notes="Existing 16-level Hash-INR, Adam0.003, plain L2, no initial-loss normalization and no explicit L1/L2/smooth pose penalties. This restores the archived simulation method, not the Akima estimator or validation-selected clinical transfer.",
                runtime_scope=runtime_scope, runtime_source=str(runtime_path.relative_to(ROOT)),
                runtime_gpu_isolation_verified=False, standard_deviation="population SD, ddof=0",
                metric_convention=audit["metric_convention"],
                cohort=dict(split="test", indices=list(range(30)), seeds=list(range(1000, 1030)),
                            cq500_patient_ids=[r["patient"] for r in test], same_true_motion_both_arms=True),
                checkpoint_paths={arm: audit["cohorts"][arm]["common_args"]["ckpt"] for arm in ROOTS},
                source_sha256=sources,
                verification=dict(all60_result_and_meta_hashes_match_prior_hash_audit=True,
                                  all60_volumes_and_trajectories_finite=True,
                                  image_metrics_read_from_saved_raw_results=True,
                                  all3060_RPE_states_and_component_MAE_recomputed_on_CPU=True,
                                  clinical_data_modified=False),
                comparator_scope=audit["baselines"]["source_scope"],
                auxiliary_reference_scope="The Akima-era comparison JSON is read only for unchanged uncorrected-FDK PSNR/SSIM; no Akima proposed results are imported.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/tmi/provenance/restored_hash_results_20261112.json")
    args = parser.parse_args()
    report = collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({arm: value["summary"] for arm, value in report["arms"].items()}, indent=2))


if __name__ == "__main__":
    main()
