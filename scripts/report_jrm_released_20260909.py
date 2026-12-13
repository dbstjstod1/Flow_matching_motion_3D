"""Score released-weight results and plot saved RPE observations without rerunning inference."""
from pathlib import Path
import argparse
import csv
import json
import math
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
RUN = ROOT / "data/jrm_released_weights_test30_20260909"


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def score(run, patient):
    import torch
    import score_jrm_native as scoring
    tag = f"p{patient:02d}"
    result = torch.load(run / "recon" / f"{tag}_result.pt",
                        map_location="cpu", weights_only=False, mmap=True)
    trace = torch.load(run / "traces" / tag / "motion_history.pt",
                       map_location="cpu", weights_only=False)
    assert trace["complete"] and trace["completed_steps"] == list(range(101))
    assert torch.equal(trace["thetas_hist"][-1], result["thetas_est"].cpu())
    assert Path(result["model_path"]).resolve() == ROOT / "refs/jrm-adm/weights/model_state_dict.pth"
    assert result["port_args"] == dict(vol=[224]*3, gamma=10000., prior_zflip=True,
                                       angle_batch=36, update_schedule="released", seed=42)
    assert torch.isfinite(result["x_est"]).all() and torch.isfinite(result["thetas_est"]).all()
    scoring.JRM = str(run / "recon")
    row = scoring.score_one(patient, "cuda")
    direct = trace["observations"][-1]
    assert abs(row["rpe_zc"] - direct["rpe_zero_mean_mm"]) < 1e-4
    assert abs(row["rpe_raw"] - direct["rpe_raw_mm"]) < 1e-4
    row.update(rpe_zc_native_scoring=row["rpe_zc"], rpe_raw_native_scoring=row["rpe_raw"],
               rpe_zc=direct["rpe_zero_mean_mm"], rpe_raw=direct["rpe_raw_mm"],
               checkpoint_source="authors_released", inference_seed=42,
               trace_steps=100, timing_scope="Instrumented sampler; scoring recorded separately.",
               training_overlap="Public training patient list unavailable; overlap with our cohort unknown.")
    (run / "scores").mkdir(exist_ok=True)
    destination = run / "scores" / f"{tag}.json"
    if destination.exists():
        raise RuntimeError("Score already exists; preserve it instead of silently replacing it.")
    save_json(destination, row)
    print(json.dumps(row), flush=True)


def report(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import numpy as np
    traces = {}
    completed = []
    for i in range(30):
        tag = f"p{i:02d}"
        p = run / "traces" / tag / "rpe.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(p.open()))
        assert rows and [int(r["completed_steps"]) for r in rows] == list(range(len(rows)))
        assert all(math.isfinite(float(r["rpe_zero_mean_mm"])) for r in rows)
        traces[tag] = rows
        if len(rows) == 101 and (run / "recon" / f"{tag}_result.pt").exists():
            completed.append(tag)
    if not traces:
        save_json(run / "report.json", dict(state="waiting_for_first_trace", completed_patients=0))
        return
    patients = completed or [sorted(traces)[0]]
    live = not completed
    steps = min(len(traces[tag]) for tag in patients)
    source = ROOT / "docs/arxiv/codex_review/arxiv_by_codex/convergence_20260909/per_patient_rpe.csv"
    fm = list(csv.DictReader(source.open()))
    colors = {"geometry_bridge": "#2468A0", "image_linear_bridge": "#D48232",
              "jrm_released": "#84619A"}
    labels = {"geometry_bridge": "Geometry bridge", "image_linear_bridge": "Image-linear bridge",
              "jrm_released": "JRM-ADM (released weights)"}
    statistics_rows = []
    for method in colors:
        indices = range(steps) if method == "jrm_released" else range(51)
        for step in indices:
            if method == "jrm_released":
                vals = [float(traces[tag][step]["rpe_zero_mean_mm"]) for tag in patients]
            else:
                vals = [float(r["rpe_mm"]) for r in fm if r["method"] == method
                        and r["gauge"] == "zero_mean" and r["patient"] in patients
                        and int(r["completed_updates"]) == step]
            assert len(vals) == len(patients)
            statistics_rows.append(dict(method=method, completed_steps=step, n=len(vals),
                                        mean=statistics.mean(vals), sd=statistics.pstdev(vals)))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for method in colors:
        rows = [r for r in statistics_rows if r["method"] == method]
        x = np.array([r["completed_steps"] for r in rows])
        y = np.array([r["mean"] for r in rows])
        sd = np.array([r["sd"] for r in rows])
        ax.fill_between(x, np.maximum(y-sd, .001), y+sd, color=colors[method], alpha=.13, linewidth=0)
        ax.plot(x, y, lw=2, color=colors[method], label=labels[method],
                marker="o" if len(rows) == 1 else None)
    title = (f"Live patient {patients[0]}: JRM {steps-1}/100 steps" if live else
             f"{'Final' if len(patients)==30 else 'Preliminary'} paired comparison ({len(patients)}/30 patients)")
    ax.set(title=title, xlabel="Completed prior / sampling updates",
           ylabel="RPE after zero-mean gauge (mm)", xlim=(0, 100), yscale="log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color="#e6e6e6")
    fig.text(.5, .01, "Means ± cohort SD; identical patient subset and RPE convention.\n"
             "An update has different computational cost across methods. Released-prior training overlap is unknown.",
             ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0,.1,1,1))
    for ext in ("pdf", "png"):
        temp = run / f"convergence.tmp.{ext}"
        fig.savefig(temp, dpi=220, bbox_inches="tight")
        temp.replace(run / f"convergence.{ext}")
    plt.close(fig)
    tmp = run / "cohort_rpe.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(statistics_rows[0]))
        writer.writeheader(); writer.writerows(statistics_rows)
    tmp.replace(run / "cohort_rpe.csv")
    scores = [json.loads(p.read_text()) for p in sorted((run / "scores").glob("p*.json"))]
    summary = {k: dict(n=len(scores), mean=statistics.mean([r[k] for r in scores]),
                       sd=statistics.pstdev([r[k] for r in scores]))
               for k in ("out_psnr","out_ssim","fdk_psnr","fdk_ssim","rpe_zc","rpe_raw")
               if scores}
    save_json(run / "report.json", dict(preliminary=len(completed)<30, live=live,
              completed_patients=len(completed), plotted_patients=patients, scores_n=len(scores),
              summary=summary, checkpoint_source="authors_released",
              steps_recorded=steps-1, matched_cohort=True))
    lines = ["# JRM-ADM with the authors' released weights", "", title, "",
             "The original retrained cohort is preserved separately. These results use the released prior without retraining.",
             "The public training patient list is unavailable, so overlap with our test cohort cannot be verified.", "",
             "All displayed curves use the same patients and zero-mean-gauge RPE. No unsaved values or time-equivalent steps are inferred.", "",
             "| Metric | Completed scored patients | Mean ± cohort SD |", "|---|---:|---:|"]
    for key, s in summary.items():
        lines.append(f"| {key} | {s['n']} | {s['mean']:.5f} ± {s['sd']:.5f} |")
    lines += ["", "![Saved stepwise RPE](convergence.png)", "",
              "Manuscript replacement requires the full 30-patient scores, corresponding figures and revision of the shared-training claim.",
              "Current manuscript results still identify the previously evaluated retrained baseline; this report does not replace them automatically."]
    tmp = run / "report.md.tmp"
    tmp.write_text("\n".join(lines)+"\n"); tmp.replace(run / "report.md")
    print(json.dumps(dict(completed_patients=len(completed), scores_n=len(scores), plotted_patients=patients)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--score", type=int)
    modes.add_argument("--report", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.score is not None:
        score(run, args.score)
    else:
        report(run)


if __name__ == "__main__":
    main()
