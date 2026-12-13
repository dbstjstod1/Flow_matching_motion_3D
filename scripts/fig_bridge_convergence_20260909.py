"""Publication figure from previously audited per-patient RPE values only.

No reconstruction, pose extraction or metric re-evaluation is performed. The
existing aggregate CSV is used solely to validate the independently grouped means.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ROOT / "docs/arxiv/codex_review/arxiv_by_codex"
SOURCE = ACTIVE / "convergence_20260909"
METHODS = ("geometry_bridge", "image_linear_bridge")
LABELS = ("Geometry bridge", "Image-linear bridge")
COLORS = ("#2468A0", "#D48232")
PATIENTS = [f"p{i:02d}" for i in range(30)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    patient_path = SOURCE / "per_patient_rpe.csv"
    aggregate_path = SOURCE / "aggregate_rpe.csv"
    with patient_path.open(newline="") as f:
        saved = list(csv.DictReader(f))
    with aggregate_path.open(newline="") as f:
        reference = list(csv.DictReader(f))
    steps = np.arange(51)
    curves = {}
    checks = {}
    for method, expected_final, expected_crossing in zip(
            METHODS, (.2759156804296401, .4145020137468179), (30, 39)):
        selected = [r for r in saved if r["method"] == method and r["gauge"] == "zero_mean"]
        assert len(selected) == 30 * 51, (method, len(selected))
        lookup = {(r["patient"], int(r["completed_updates"])): float(r["rpe_mm"])
                  for r in selected}
        assert len(lookup) == len(selected), f"Duplicate observations for {method}"
        assert set(lookup) == {(p, int(s)) for p in PATIENTS for s in steps}
        values = np.array([[lookup[p, int(s)] for s in steps] for p in PATIENTS])
        assert np.isfinite(values).all() and (values > 0).all()
        means, cohort_sd = values.mean(axis=0), values.std(axis=0, ddof=0)
        ref = {int(r["completed_updates"]): float(r["mean"]) for r in reference
               if r["method"] == method and r["gauge"] == "zero_mean"}
        assert set(ref) == set(steps)
        maximum_mean_difference = float(np.max(np.abs(means - [ref[int(s)] for s in steps])))
        assert maximum_mean_difference < 1e-12
        assert abs(means[-1] - expected_final) < 1e-12
        crossing = int(steps[np.flatnonzero(means <= .5)[0]])
        assert crossing == expected_crossing, (method, crossing)
        # No clipping of the SD band is needed on the logarithmic axis.
        assert (means - cohort_sd > 0).all()
        curves[method] = (means, cohort_sd)
        checks[method] = dict(patients=PATIENTS, n=30, completed_updates=steps.tolist(),
                              observations=len(selected), initial_mean_mm=float(means[0]),
                              final_mean_mm=float(means[-1]), final_cohort_sd_mm=float(cohort_sd[-1]),
                              first_mean_rpe_at_most_0_5_mm=crossing,
                              maximum_difference_from_audited_mean_mm=maximum_mean_difference)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for method, label, color in zip(METHODS, LABELS, COLORS):
        mean, sd = curves[method]
        ax.fill_between(steps, mean-sd, mean+sd, color=color, alpha=.14, linewidth=0)
        ax.plot(steps, mean, color=color, lw=1.8, label=label)
    ax.set(xlabel="Completed outer correction steps", ylabel="RPE (mm)",
           xlim=(0, 50), ylim=(.1, 9), yscale="log")
    ax.set_xticks(np.arange(0, 51, 10))
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([.1, .2, .5, 1, 2, 5]))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="y", color="#E7E7E7", linewidth=.55)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=.7)
    outputs = []
    for suffix in ("pdf", "png"):
        path = ACTIVE / f"fig_bridge_convergence.{suffix}"
        fig.savefig(path, dpi=260)
        outputs.append(dict(path=str(path.relative_to(ROOT)), sha256=digest(path)))
    plt.close(fig)

    provenance = dict(
        description="Standalone bridge-convergence ablation figure derived only from previously audited RPE CSV observations.",
        source_inputs={str(path.relative_to(ROOT)): digest(path) for path in (patient_path, aggregate_path)},
        script=dict(path=str(Path(__file__).relative_to(ROOT)), sha256=digest(Path(__file__))),
        gauge="GT-independent zero-mean pose gauge, as recorded in the source CSV.",
        x_axis="Completed outer correction updates, including the true zero-pose initial point at update 0.",
        y_axis="Detector-plane reprojection error in millimeters, logarithmic scale.",
        center="Arithmetic mean of all 30 patient observations at each update.",
        band="Mean plus/minus between-patient cohort standard deviation with divisor n (NumPy ddof=0).",
        no_new_inference_or_metric_evaluation=True,
        validation=checks, outputs=outputs,
    )
    provenance_path = SOURCE / "fig_bridge_convergence_provenance_20260909.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(figure_outputs=outputs, provenance=str(provenance_path.relative_to(ROOT)),
                          validation=checks), indent=2))


if __name__ == "__main__":
    main()
