"""Audit and plot existing motion-correction histories without reconstruction.

Run with the flow_matching Python environment. Only this script's output directory
is written. All trajectory metrics are evaluated on CPU from saved poses.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
from fm3d.rigid_motion import (
    _project_points, apply_rigid_motion, reprojection_error,
    rigid_motion_matrices, sphere_points, zero_centre_gauge,
)

PATIENTS = [f"p{i:02d}" for i in range(30)]
FM_DIRS = {
    "geometry_bridge": ROOT / "data/fm3d_test30_databridge",
    "image_linear_bridge": ROOT / "data/linbridge_test30",
}
LABELS = {
    "geometry_bridge": "Geometry bridge (proposed)",
    "image_linear_bridge": "Image-linear bridge",
    "learned_autofocus": "Learned autofocus",
    "jrm_adm": "JRM-ADM",
}
COLORS = {"geometry_bridge": "#2468A0", "image_linear_bridge": "#D48232",
          "learned_autofocus": "#258676", "jrm_adm": "#84619A"}
AF_INDICES = list(range(0, 100, 5)) + [99]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def tensor_digest(value):
    return digest_bytes(value.detach().cpu().contiguous().numpy().tobytes())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric(theta, true_uv, P, pts, zero_mean):
    theta = theta.double()
    if zero_mean:
        theta = zero_centre_gauge(theta)
    estimate_uv = _project_points(apply_rigid_motion(P, rigid_motion_matrices(theta)), pts)
    return float((estimate_uv - true_uv).norm(dim=-1).mean())


def collect():
    torch.set_num_threads(2)
    P = build_conebeam_orbit(ConeBeam3DConfig.thies(n_views=360),
                            device="cpu", dtype=torch.float64)
    pts = sphere_points(device="cpu", dtype=torch.float64)
    records, endpoints, inputs = [], [], []
    truth = {}
    invariants = {"cohort": PATIENTS, "all_motion_realizations_match": True,
                  "all_fm_histories_have_50_updates": True,
                  "fm_final_history_matches_saved_output": True}
    reference_check = None
    image_history_keys = {}

    def row(method, patient, updates, gauge, value, source, kind):
        records.append(dict(method=method, patient=patient, completed_updates=updates,
                            gauge=gauge, rpe_mm=value, source=source, observation_kind=kind))

    for method, folder in FM_DIRS.items():
        available_image_keys = set()
        for patient in PATIENTS:
            path = folder / patient / "result.pt"
            data = load(path)
            thist, tt = data["theta_hist"], data["theta_true"]
            assert thist.shape == (50, 360, 6), (path, thist.shape)
            assert torch.equal(thist[-1], data["theta"]), path
            if patient in truth:
                assert torch.equal(tt, truth[patient]), path
            else:
                truth[patient] = tt.clone()
            true_uv = _project_points(apply_rigid_motion(P, rigid_motion_matrices(tt.double())), pts)
            initial = torch.zeros_like(tt)
            for gauge, use_gauge in (("zero_mean", True), ("raw", False)):
                row(method, patient, 0, gauge, metric(initial, true_uv, P, pts, use_gauge),
                    str(path.relative_to(ROOT)), "zero_pose_initial_state")
                for k, theta in enumerate(thist):
                    value = metric(theta, true_uv, P, pts, use_gauge)
                    row(method, patient, k + 1, gauge, value, str(path.relative_to(ROOT)),
                        "saved_post_update_pose")
                    if method == "geometry_bridge" and patient == "p00" and k == 49:
                        reference_theta = zero_centre_gauge(theta.double()) if use_gauge else theta.double()
                        ref = reprojection_error(reference_theta, tt.double(), P)["rpe_mm"]
                        assert abs(ref - value) < 1e-12, (ref, value)
                        if reference_check is None:
                            reference_check = {}
                        reference_check[gauge] = dict(existing_function_rpe=ref, direct_rpe=value,
                                                     absolute_difference=abs(ref-value))
            for h in data.get("hist", []):
                available_image_keys.update(k for k in h if "psnr" in k or "ssim" in k)
            endpoints.append(dict(method=method, patient=patient,
                                  psnr=data["final_xt"]["psnr_aligned"],
                                  ssim=data["final_xt"]["ssim_aligned"],
                                  source=str(path.relative_to(ROOT))))
            inputs.append(dict(path=str(path.relative_to(ROOT)), size=path.stat().st_size,
                               theta_hist_sha256=tensor_digest(thist),
                               theta_true_sha256=tensor_digest(tt)))
        image_history_keys[method] = sorted(available_image_keys)
        print(f"Read {method}: 30 saved histories, 50 updates each", flush=True)

    af_final_log_difference = []
    for patient in PATIENTS:
        result_path = ROOT / "data/bench_thies_test30" / patient / "result.json"
        pose_path = result_path.with_suffix(".pt")
        log_path = ROOT / "logs/bench_thies_test30" / f"{patient}.log"
        data = json.loads(result_path.read_text())
        poses = load(pose_path)
        assert torch.equal(poses["theta_true"], truth[patient]), pose_path
        found = [(int(n), float(v)) for n, v in re.findall(
            r"^\s*it\s+(\d+)\s+.*?RPE\s+([0-9.eE+-]+)\s+mm", log_path.read_text(), re.M)]
        assert [n for n, _ in found] == AF_INDICES, (log_path, found)
        row("learned_autofocus", patient, 0, "raw", data["rpe_init"]["rpe_mm"],
            str(result_path.relative_to(ROOT)), "saved_zero_pose_initial_metric")
        for n, value in found:
            row("learned_autofocus", patient, n + 1, "raw", value,
                str(log_path.relative_to(ROOT)), "logged_post_update_rpe_3_decimal_places")
        af_final_log_difference.append(abs(found[-1][1] - data["rpe"]["rpe_mm"]))
        row("learned_autofocus", patient, 100, "zero_mean",
            data["rpe_zero_centred"]["rpe_mm"], str(result_path.relative_to(ROOT)),
            "saved_final_metric_only")
        inputs.append(dict(path=str(result_path.relative_to(ROOT)),
                           sha256=digest_bytes(result_path.read_bytes()),
                           log=str(log_path.relative_to(ROOT)),
                           log_sha256=digest_bytes(log_path.read_bytes())))
    print("Read learned autofocus: 30 logs, 21 raw-RPE checkpoints each", flush=True)

    jrm_path = ROOT / "data/jrm_native_test30/scores.json"
    jrm = json.loads(jrm_path.read_text())
    assert sorted(r["tag"] for r in jrm) == PATIENTS
    for data in jrm:
        patient = data["tag"]
        pose_path = ROOT / "refs/jrm-adm/data/recon_ours_v2" / f"{patient}_result.pt"
        poses = load(pose_path)
        assert torch.equal(poses["theta_true"], truth[patient]), pose_path
        for gauge, key in (("zero_mean", "rpe_zc"), ("raw", "rpe_raw")):
            row("jrm_adm", patient, 100, gauge, data[key], str(jrm_path.relative_to(ROOT)),
                "saved_final_metric_only")
        endpoints.append(dict(method="jrm_adm", patient=patient,
                              psnr=data["out_psnr"], ssim=data["out_ssim"],
                              source=str(jrm_path.relative_to(ROOT))))
    inputs.append(dict(path=str(jrm_path.relative_to(ROOT)), sha256=digest_bytes(jrm_path.read_bytes())))
    print("Read JRM-ADM: 30 final endpoints; no saved intermediate motion states", flush=True)

    aggregate = []
    groups = {}
    for r in records:
        groups.setdefault((r["method"], r["gauge"], r["completed_updates"]), []).append(r["rpe_mm"])
    for (method, gauge, step), values in sorted(groups.items()):
        assert len(values) == 30
        aggregate.append(dict(method=method, gauge=gauge, completed_updates=step, n=30,
                              mean=statistics.mean(values), sample_sd=statistics.stdev(values),
                              median=statistics.median(values), minimum=min(values), maximum=max(values)))
    audit = dict(
        purpose="Convergence evidence from archived outputs; no reconstruction, inference or image re-scoring.",
        invariants=invariants, metric_reference_check=reference_check,
        source_code_sha256={str(p.relative_to(ROOT)): digest_bytes(p.read_bytes()) for p in (
            Path(__file__), ROOT / "fm3d/rigid_motion.py", ROOT / "fm3d/geometry_3d.py")},
        inputs=inputs,
        step_definitions={"geometry_bridge": "Completed FM outer updates (one prior evaluation each); history index k is update k+1.",
                          "image_linear_bridge": "Completed FM outer updates (one prior evaluation each); history index k is update k+1.",
                          "learned_autofocus": "Completed GD/quality-network iterations; logged index n is update n+1.",
                          "jrm_adm": "100 completed diffusion sampling steps; only final motion saved."},
        gauge_definitions={"zero_mean": "GT-independent zero_centre_gauge applied to the estimate, then detector-plane RPE.",
                           "raw": "Detector-plane RPE without removal of global pose offset; distinct from the manuscript's reported RPE."},
        fm_logged_image_metric_keys=image_history_keys,
        autofocus_log_final_vs_full_precision_max_difference=max(af_final_log_difference),
        limitations=[
            "Different panels use explicitly labeled gauges; do not compare autofocus raw RPE numerically with zero-mean-gauge curves.",
            "Outer FM updates, autofocus GD updates and JRM sampling steps have different computational costs.",
            "Autofocus intermediate poses were not saved; intermediate zero-mean-gauge RPE cannot be recovered from rounded raw scalar logs.",
            "JRM motion_pattern_full_est indexes acquisition-view resampling, not optimization history; no connecting convergence curve is drawn.",
            "No common saved stepwise PSNR/SSIM series exists. FM archives retain sparse image snapshots, but re-scoring them is outside this extraction.",
            "Lines between available autofocus checkpoints only join observations; no missing checkpoint values are generated.",
            "Bands and endpoint error bars show between-patient sample SD, not confidence intervals.",
            "Recorded FM hist.sec values are per-iteration timings at sparse checkpoints, not cumulative elapsed time; no time-axis curve is inferred.",
        ],
    )
    return records, aggregate, endpoints, audit


def plot(aggregate, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), gridspec_kw={"width_ratios": [1.2, 1.25, 1.05]})

    def rows(method, gauge):
        return sorted((r for r in aggregate if r["method"] == method and r["gauge"] == gauge),
                      key=lambda r: r["completed_updates"])

    def curve(ax, method, gauge):
        data = rows(method, gauge)
        x = np.array([r["completed_updates"] for r in data])
        y = np.array([r["mean"] for r in data])
        sd = np.array([r["sample_sd"] for r in data])
        ax.fill_between(x, np.maximum(y-sd, .01), y+sd, color=COLORS[method], alpha=.13, linewidth=0)
        ax.plot(x, y, color=COLORS[method], lw=2, marker="o" if method == "learned_autofocus" else None,
                markersize=2.8, label=f"{LABELS[method]}  ({y[-1]:.2f} mm final)")

    ax = axes[0]
    curve(ax, "geometry_bridge", "zero_mean")
    curve(ax, "image_linear_bridge", "zero_mean")
    ax.set(title="(a) Flow-matching priors", xlabel="Completed outer correction steps",
           ylabel="RPE after zero-mean gauge (mm)", xlim=(0, 50), ylim=(.1, 9))
    ax.set_yscale("log")
    ax.legend(loc="upper right", frameon=False, fontsize=8)

    ax = axes[1]
    curve(ax, "geometry_bridge", "raw")
    curve(ax, "image_linear_bridge", "raw")
    curve(ax, "learned_autofocus", "raw")
    ax.set(title="(b) Comparison using the saved raw metric", xlabel="Completed prior / quality evaluations",
           ylabel="Raw RPE (mm; global offset retained)", xlim=(0, 100), ylim=(.1, 9))
    ax.set_yscale("log")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.text(.04, .04, "Autofocus: raw log metric only.\nIntermediate poses were not saved.",
            transform=ax.transAxes, fontsize=8, color="#555555", va="bottom")

    ax = axes[2]
    for index, method in enumerate(("geometry_bridge", "image_linear_bridge", "learned_autofocus", "jrm_adm")):
        final = rows(method, "zero_mean")[-1]
        ax.errorbar([index], [final["mean"]], yerr=[final["sample_sd"]], fmt="o", markersize=6,
                    capsize=5, color=COLORS[method], lw=1.5)
        ax.annotate(f"{final['mean']:.2f}", (index, final["mean"] + final["sample_sd"]),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8, color=COLORS[method])
    ax.set(title="(c) Final motion accuracy", xlabel="Method and completed updates",
           ylabel="RPE after zero-mean gauge (mm)", xlim=(-.5, 3.5), ylim=(.1, 9), xticks=range(4),
           xticklabels=["Geometry\n50", "Image-linear\n50", "Autofocus\n100", "JRM-ADM\n100"])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_yscale("log")
    ax.text(.05, .96, "JRM-ADM: only the final pose\nwas saved; no curve is inferred.", transform=ax.transAxes,
            fontsize=8, color="#555555", va="top")

    for ax in axes:
        ax.grid(axis="y", which="major", color="#E6E6E6", lw=.6)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([.1, .2, .5, 1, 2, 5]))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fig.suptitle("Available convergence evidence from the same 30 test patients", fontsize=12, y=.99)
    fig.text(.5, .025, "Means ± between-patient SD. Panel (b) uses raw RPE; panels (a,c) remove the global pose offset.\n"
             "Update definitions and costs differ across methods. Only saved observations are shown; JRM-ADM has no recorded curve.",
             ha="center", va="bottom", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, .12, 1, .94), w_pad=2.0)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"available_convergence.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/arxiv/codex_review/arxiv_by_codex/convergence_20260909")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records, aggregate, endpoints, audit = collect()
    write_csv(args.output / "per_patient_rpe.csv", records)
    write_csv(args.output / "aggregate_rpe.csv", aggregate)
    write_csv(args.output / "available_final_image_metrics.csv", endpoints)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    plot(aggregate, args.output)
    lines = ["# Archived convergence evidence", "", "No reconstruction or inference was rerun. The source archives and active manuscript were not modified.", "",
             "All 30 patient-specific motion realizations match exactly across all four methods.", "",
             "| Method | Available RPE trajectory | Final mean RPE (mm) |", "|---|---|---:|"]
    for method, gauge, description in (("geometry_bridge", "zero_mean", "Initial zero pose + all 50 updates; zero-mean gauge"),
                                      ("image_linear_bridge", "zero_mean", "Initial zero pose + all 50 updates; zero-mean gauge"),
                                      ("learned_autofocus", "raw", "Initial + 21 rounded raw-RPE log checkpoints; no intermediate pose tensors"),
                                      ("jrm_adm", "zero_mean", "Final sampling-step-100 endpoint only; zero-mean gauge")):
        final = max((r for r in aggregate if r["method"] == method and r["gauge"] == gauge), key=lambda r:r["completed_updates"])
        lines.append(f"| {LABELS[method]} | {description} | {final['mean']:.4f} |")
    lines += ["", "Uniform-gauge final endpoints (the manuscript convention):", "",
              "| Method | Completed updates | Zero-mean-gauge RPE, mean ± sample SD (mm) |", "|---|---:|---:|"]
    for method in LABELS:
        final = max((r for r in aggregate if r["method"] == method and r["gauge"] == "zero_mean"), key=lambda r:r["completed_updates"])
        lines.append(f"| {LABELS[method]} | {final['completed_updates']} | {final['mean']:.4f} ± {final['sample_sd']:.4f} |")
    lines += ["", *[f"- {s}" for s in audit["limitations"]], "", "Reproduce:", "", "```bash",
              "/home/mirlab/anaconda3/envs/flow_matching/bin/python scripts/plot_method_convergence_20260909.py", "```", ""]
    (args.output / "README.md").write_text("\n".join(lines))
    print(f"Wrote standalone figure and audits to {args.output}", flush=True)


if __name__ == "__main__":
    main()
