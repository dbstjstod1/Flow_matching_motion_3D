#!/usr/bin/env python3
"""Validate the frozen 30-patient experiment and integrate reviewed templates.

--prepare writes an explicitly preliminary, paired-patient preview only.
--apply requires the configured full paired cohort and the queue's complete status.
Archived-control mode uses 30 archived hash controls and 60 new spline tests.
--watch waits for that gate, stopping if inputs or the active manuscript change.
This script never writes to the experiment directory or its frozen sources.
"""
from __future__ import annotations

import argparse
import datetime as dt
from decimal import Decimal
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
ACTIVE = Path("docs/arxiv/codex_review/arxiv_by_codex")
PENDING = ACTIVE / "pending_motion_scheme_20260909"
EXPERIMENT = Path("data/motion_scheme_ablation_20260908")
PYTHON = "/home/mirlab/anaconda3/envs/flow_matching/bin/python"
TECTONIC = "/home/mirlab/anaconda3/envs/texbuild/bin/tectonic"
SCHEMES = ("hash_mlp", "akima_gd", "bspline_rmsprop")
TABLE_ORDER = ("akima_gd", "bspline_rmsprop", "hash_mlp")
LABEL = {"hash_mlp": "Hash MLP + Adam", "akima_gd": "Akima + GD",
         "bspline_rmsprop": "B-spline + RMSprop"}
METRICS = ("psnr", "ssim", "rpe_mm", "fdk_psnr", "fdk_ssim")
PRECISION = {"psnr": 2, "ssim": 3, "rpe_mm": 3}
TOKENS = ("MOTION_SCHEME_TABLE_ROWS", "MOTION_SCHEME_RESULT_TEXT",
          "MOTION_SCHEME_DISCUSSION_TEXT")
OUTPUTS = ("main_by_codex.tex", "make_docx_by_codex.py", "main_by_codex.pdf",
           "main_by_codex.docx", "main_by_codex_raw.docx", "_by_codex_docx.tex",
           "main_by_codex.log", "proof/main_by_codex.pdf")


class AuditError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summary(values):
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "population_sd": statistics.pstdev(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def rounded(value, places):
    return Decimal(f"{value:.{places}f}")


def optimum(audit, metric):
    values = {s: rounded(audit["summary"][s][metric]["mean"], PRECISION[metric])
              for s in SCHEMES}
    best = (min if metric == "rpe_mm" else max)(values.values())
    return [s for s in TABLE_ORDER if values[s] == best]


def delta_clause(delta, metric):
    places = 2 if metric == "PSNR" else 3
    value = rounded(delta, places)
    if not value:
        return f"left mean {metric} unchanged at reported precision"
    verb = ("increased" if value > 0 else "decreased") if metric == "PSNR" else (
        "increased" if value > 0 else "reduced")
    unit = "dB" if metric == "PSNR" else "mm"
    return f"{verb} mean {metric} by {abs(value):.{places}f}\\,{unit}"


def join_names(schemes):
    names = [LABEL[s] for s in schemes]
    return names[0] if len(names) == 1 else " and ".join(names) if len(names) == 2 else (
        ", ".join(names[:-1]) + " and " + names[-1])


def prose(audit):
    require(audit["paired_n"] > 1, "At least two paired patients are needed for the comparison.")
    best = {key: optimum(audit, key) for key in PRECISION}
    rows = []
    for scheme in TABLE_ORDER:
        cells = []
        for key, places in PRECISION.items():
            stat = audit["summary"][scheme][key]
            cell = f"{stat['mean']:.{places}f} $\\pm$ {stat['population_sd']:.{places}f}"
            cells.append(r"\textbf{" + cell + "}" if scheme in best[key] else cell)
        rows.append(LABEL[scheme] + " & " + " & ".join(cells) + r" \\")
    h = audit["summary"]["hash_mlp"]
    control = "archived" if audit.get("hash_control_source") == "archived_main_cohort" else "fresh"
    result = (f"The {control} hash-MLP control achieved {h['psnr']['mean']:.2f}\\,dB PSNR, "
              f"{h['ssim']['mean']:.3f} SSIM and {h['rpe_mm']['mean']:.3f}\\,mm RPE. ")
    for i, scheme in enumerate(TABLE_ORDER[:2]):
        # Audit's paired deltas are spline minus the configured hash control.
        d = audit["paired_differences"][scheme]
        result += (("Relative to this control, " if i == 0 else "") + LABEL[scheme] + " " +
                   delta_clause(d["psnr"]["mean"], "PSNR") + " and " +
                   delta_clause(d["rpe_mm"]["mean"], "RPE") + ". ")
    grouped = {}
    for metric in PRECISION:
        grouped.setdefault(tuple(best[metric]), []).append(metric)
    phrases = []
    for schemes, metrics in grouped.items():
        image_metrics = [m.upper() for m in metrics if m != "rpe_mm"]
        desc = ["the highest mean " + " and ".join(image_metrics)] if image_metrics else []
        if "rpe_mm" in metrics:
            desc.append("the lowest mean RPE")
        connector = ", together with " if len(image_metrics) == 2 and "rpe_mm" in metrics else " and "
        phrases.append(join_names(schemes) + " achieved " + connector.join(desc))
    discussion = "Under the evaluated Akima motion model, " + "; ".join(phrases) + r" at the reported precision (Table~\ref{tab:motion-schemes}). "
    if not all("hash_mlp" in best[key] for key in PRECISION):
        discussion += "This comparison does not establish a consistent accuracy advantage for the deployed hash MLP. "
    discussion += ("The results evaluate complete motion-estimation schemes within the geometry-bridge loop; "
                   "they do not isolate the contribution of hash encoding.")
    return dict(zip(TOKENS, ("\n".join(rows), result.strip(), discussion)))


class Workflow:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.pending = self.root / PENDING
        self.active = self.root / ACTIVE
        self.exp = self.root / EXPERIMENT
        self.stage = None
        self.config_path = self.pending / "integration_config.json"
        self.config = read_json(self.config_path)
        self.config_digest = digest(self.config_path)
        self.archived = self.config.get("hash_control_source", "fresh") == "archived_main_cohort"
        require(self.config.get("hash_control_source", "fresh") in ("fresh", "archived_main_cohort"),
                "Unknown hash-control source.")
        queue_relative = Path(self.config.get("queue_status_file", str(EXPERIMENT / "status.json")))
        require(not queue_relative.is_absolute() and ".." not in queue_relative.parts, "Unsafe queue status path.")
        self.queue_status = self.root / queue_relative
        self.archive = self.root / "data/fm3d_test30_databridge"
        self.archive_pins = {}
        self.manifest = read_json(self.exp / "manifest.json")
        self.selection = read_json(self.exp / "selection.json")
        self.input_digests = {name: digest(self.exp / name) for name in ("manifest.json", "selection.json")}
        self.deep_validated = False
        self.frozen_stats = {}

    def state(self, state, **extra):
        value = dict(state=state, updated=utc(), pid=os.getpid(), **extra)
        if self.stage:
            value["staging_directory"] = str(self.stage)
        write_json(self.pending / "status.json", value)

    def pins(self, active=True, deep=False):
        require(digest(self.config_path) == self.config_digest, "Integration config changed.")
        for name, sha in self.input_digests.items():
            require(digest(self.exp / name) == sha, f"Frozen experiment input changed: {name}")
        require(set(self.config["template_sha256"]) == {"main_template.tex", "make_docx_template.py"},
                "Unexpected template contract.")
        for name, sha in self.config["template_sha256"].items():
            require(digest(self.pending / name) == sha, f"Reviewed template changed: {name}")
        required = {str(ACTIVE / name) for name in (
            "main_by_codex.tex", "make_docx_by_codex.py",
            "fig_bridge_convergence.pdf", "fig_bridge_convergence.png")}
        require(set(self.config["expected_sha256"]) == required, "Unexpected active-file hash contract.")
        if active:
            for name, sha in self.config["expected_sha256"].items():
                require(digest(self.root / name) == sha, f"Active file changed; refusing to overwrite: {name}")
        require(self.config.get("required_patients") == list(range(30)) and
                self.config.get("active_dir") == str(ACTIVE) and self.config.get("experiment_dir") == str(EXPERIMENT),
                "Integration target/cohort contract changed.")
        if deep or not self.deep_validated:
            for name, sha in self.manifest["source_sha256"].items():
                path = (self.root / name).resolve()
                require(self.root.resolve() in path.parents, "Frozen source path leaves repository.")
                require(digest(path) == sha, f"Frozen experiment source changed: {name}")
                stat = path.stat()
                self.frozen_stats[path] = (stat.st_size, stat.st_mtime_ns, sha)
            fixed = self.manifest["fixed_args"]
            ckpt = Path(fixed[fixed.index("--ckpt") + 1])
            require(digest(ckpt) == self.manifest["checkpoint_sha256"], "Frozen checkpoint changed.")
            stat = ckpt.stat()
            self.frozen_stats[ckpt] = (stat.st_size, stat.st_mtime_ns, self.manifest["checkpoint_sha256"])
            self.deep_validated = True
        else:
            for path, (size, mtime, sha) in list(self.frozen_stats.items()):
                stat = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                    require(digest(path) == sha, f"Frozen experiment file changed: {path}")
                    self.frozen_stats[path] = (stat.st_size, stat.st_mtime_ns, sha)
        require(self.manifest["test_cases"] == list(range(30)) and
                self.manifest["test_seeds"] == list(range(1000, 1030)), "Unexpected test cohort.")
        require(self.manifest["validation_cases"] == [0, 1, 2] and
                self.manifest["validation_seeds"] == [2000, 2001, 2002], "Unexpected validation cohort.")
        require(set(self.selection) == set(SCHEMES), "Unexpected selected schemes.")
        require(self.selection["hash_mlp"]["lr"] == .003, "Deployed hash LR changed.")

    def job_path(self, stage, scheme, lr, patient):
        return self.exp / "jobs" / stage / f"{scheme}_lr{lr:g}" / f"p{patient:02d}"

    def job(self, stage, scheme, lr, patient, full=False, allow_invalid=False):
        path = self.job_path(stage, scheme, lr, patient)
        jp, mp = path / "job.json", path / "metrics.json"
        if not jp.exists():
            require(not full, f"Missing job: {path}")
            return None
        j = read_json(jp)
        expected = [PYTHON, "-u", str(self.root / "scripts/run_motion_scheme_case.py"),
                    "--scheme", scheme, *self.manifest["fixed_args"], "--split", stage,
                    "--run", str(patient), "--seed", str((2000 if stage == "val" else 1000) + patient),
                    "--lr", str(float(lr)), "--per", "200", "--out", str(path)]
        require(j["command"] == expected, f"Command/configuration mismatch: {jp}")
        require((j["stage"], j["scheme"], j["lr"], j["patient"], j["gpu"]) ==
                (stage, scheme, lr, patient, 1), f"Job identity mismatch: {jp}")
        require(finite(j["start_unix"]), f"Invalid start time: {jp}")
        if allow_invalid and j.get("invalid_numerics"):
            require(j.get("returncode") not in (None, 0), f"Invalid-candidate status mismatch: {jp}")
            return {"invalid_numerics": True, "job": j, "path": str(path)}
        require(j.get("returncode") in (None, 0), f"Failed job: {jp}")
        complete = j.get("returncode") == 0 and mp.exists() and (path / "result.pt").is_file()
        if not complete:
            require(not full, f"Incomplete job: {path}")
            return None
        require((path / "result.pt").stat().st_size > 0, f"Empty result: {path}")
        require(all(finite(j.get(k)) for k in ("end_unix", "elapsed_seconds")) and
                j["elapsed_seconds"] > 0 and j["end_unix"] >= j["start_unix"], f"Invalid timing: {jp}")
        require(isinstance(j.get("isolated_gpu"), bool) and
                j["isolated_gpu"] == (not j.get("concurrent_compute_pids", [])), f"GPU isolation mismatch: {jp}")
        metrics = read_json(mp)
        require(all(finite(metrics.get(k)) for k in METRICS), f"Missing/nonfinite metrics: {mp}")
        require(all(finite(v) for v in metrics.values()), f"Nonfinite metric field: {mp}")
        require(metrics["rpe_mm"] >= 0, f"Negative RPE: {mp}")
        return {"patient": patient, "scheme": scheme, "lr": lr, "metrics": metrics, "job": j,
                "path": str(path), "job_sha256": digest(jp), "metrics_sha256": digest(mp),
                "result_bytes": (path / "result.pt").stat().st_size}

    def validation(self):
        rows = [self.job("val", "hash_mlp", .003, i, full=True) for i in range(3)]
        for scheme in TABLE_ORDER[:2]:
            selected = self.selection[scheme]
            scores = {}
            for rate, recorded in selected["scores"].items():
                lr = float(rate)
                require(finite(lr) and lr > 0, "Invalid validation learning rate.")
                group = []
                for i in range(3):
                    row = self.job("val", scheme, lr, i, full=True, allow_invalid=True)
                    rows.append(row)
                    if row.get("invalid_numerics"):
                        break
                    group.append(row)
                value = statistics.mean(r["metrics"]["rpe_mm"] for r in group) if len(group) == 3 else None
                require((value is None and recorded is None) or
                        (finite(recorded) and value is not None and math.isclose(value, recorded, abs_tol=1e-12, rel_tol=1e-12)),
                        f"Validation score changed: {scheme}, LR={lr}")
                scores[lr] = value
            ranked = sorted((v, lr) for lr, v in scores.items() if v is not None)
            require(ranked and ranked[0][1] == selected["lr"] and
                    math.isclose(ranked[0][0], selected["validation_rpe"], abs_tol=1e-12, rel_tol=1e-12),
                    f"Selection is not the minimum validation RPE: {scheme}")
            require(selected["boundary_after_search"] == (selected["lr"] in (min(scores), max(scores))),
                    f"Boundary-selection metadata mismatch: {scheme}")
        starts = [read_json(p)["start_unix"] for p in self.exp.glob("jobs/test/*/p*/job.json")]
        if starts:
            last_val = max(r["job"]["end_unix"] for r in rows)
            require(last_val < min(starts), "Validation did not finish before the first test.")
            require((self.exp / "selection.json").stat().st_mtime < min(starts),
                    "Selection timestamp no longer predates testing; manual review required.")
        return rows

    def archived_controls(self):
        """Cache only CPU scalar metrics under pending/, never in the archive."""
        cache_dir = self.pending / "reference_metrics"
        cache_dir.mkdir(parents=True, exist_ok=True)
        fingerprints, missing = {}, []
        for i in range(30):
            path = self.archive / f"p{i:02d}"
            result, meta = path / "result.pt", path / "snaps/meta.pt"
            require(result.is_file() and meta.is_file(), f"Missing archived control: {path}")
            stat = result.stat()
            fp = {"result_bytes": stat.st_size, "result_mtime_ns": stat.st_mtime_ns,
                  "metadata_sha256": digest(meta),
                  "metric_source_sha256": self.manifest["source_sha256"]["fm3d/rigid_motion.py"]}
            require(i not in self.archive_pins or self.archive_pins[i] == fp,
                    f"Archived control changed during integration: {path}")
            self.archive_pins[i] = fp
            fingerprints[str(i)] = fp
            cached = cache_dir / f"p{i:02d}.json"
            if not cached.exists() or read_json(cached).get("fingerprint") != fp:
                missing.append(i)
        if missing:
            helper = r'''
import json, math, os, pathlib, sys, torch
root, archive, cache = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(root))
from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
from fm3d.rigid_motion import reprojection_error, zero_centre_gauge
torch.set_num_threads(4)
request=json.load(sys.stdin)
expected=dict(n_steps=50,per=200,loss='l2',views_per_iter=24,est_coarse=2,est_coarse_until=.5,
              dc_op='cg',cg_iters=5,cg_lam=0.,tv_iters=5,tv_step=.015,kappa=.3,theta_avg=1,
              blend='uniform',patch_offsets=2,prior_batch=64,context='global',prior_amp=True,
              compile=True,motion_kind='akima',trans_mm=10.,rot_deg=10.,estimator='net',split='test')
for i in request['patients']:
    path=archive/f'p{i:02d}'
    args=torch.load(path/'snaps/meta.pt',map_location='cpu',weights_only=False)['args']
    assert all(args.get(k)==v for k,v in dict(expected,run=i,seed=1000+i).items()), f'Archive protocol mismatch: {path}'
    assert args.get('lr') in (None,.003) and args.get('prior','fm')=='fm', f'Archive prior/optimizer mismatch: {path}'
    assert (root/args['ckpt']).resolve()==(root/'logs/fm3d_databridge/ckpt_iter500000.pth').resolve(), f'Archive checkpoint mismatch: {path}'
    r=torch.load(path/'result.pt',map_location='cpu',weights_only=False,mmap=True)
    th,tt=r['theta'].double(),r['theta_true'].double()
    assert tuple(th.shape)==(360,6) and torch.isfinite(th).all() and torch.isfinite(tt).all(), f'Archive motion invalid: {path}'
    cfg=ConeBeam3DConfig.thies(n_views=len(th))
    P=build_conebeam_orbit(cfg,device='cpu',dtype=torch.float64)
    metrics=dict(psnr=r['final_xt']['psnr_aligned'],ssim=r['final_xt']['ssim_aligned'],
                 fdk_psnr=r['final']['psnr_aligned'],fdk_ssim=r['final']['ssim_aligned'],
                 rpe_mm=reprojection_error(zero_centre_gauge(th),tt,P)['rpe_mm'])
    assert all(math.isfinite(v) for v in metrics.values()), f'Archive metrics invalid: {path}'
    record=dict(fingerprint=request['fingerprints'][str(i)],metrics=metrics,metadata_verified=True)
    dest=cache/f'p{i:02d}.json'; tmp=dest.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');os.replace(tmp,dest)
print(json.dumps({'archived_controls_cached':len(request['patients'])}))
'''
            result = subprocess.run([PYTHON, "-c", helper, str(self.root), str(self.archive), str(cache_dir)],
                                    input=json.dumps(dict(patients=missing, fingerprints=fingerprints)),
                                    text=True, capture_output=True, timeout=180)
            require(result.returncode == 0, "Archived-control validation failed: " + result.stderr[-3000:])
        controls = {}
        for i in range(30):
            cached = cache_dir / f"p{i:02d}.json"
            record = read_json(cached)
            require(record.get("metadata_verified") is True and record["fingerprint"] == fingerprints[str(i)] and
                    all(finite(record["metrics"].get(k)) for k in METRICS), f"Invalid archived metric cache: {cached}")
            controls[i] = dict(patient=i, scheme="hash_mlp", lr=.003, metrics=record["metrics"], job=None,
                               path=str(self.archive / f"p{i:02d}"), source="archived_main_cohort",
                               metrics_path=str(cached), metrics_sha256=digest(cached),
                               archive_fingerprint=record["fingerprint"])
        return controls

    def collect(self, full=False):
        self.pins(deep=full)
        state = read_json(self.queue_status)
        require(state["state"] != "stopped_on_error", f"Experiment queue error: {state}")
        require(not full or state["state"] == "complete", "Experiment queue is not complete.")
        validation = self.validation()
        available = {s: {} for s in SCHEMES}
        if self.archived:
            available["hash_mlp"] = self.archived_controls()
        auxiliary_hash = 0
        expected_paths = set()
        for scheme in SCHEMES:
            lr = self.selection[scheme]["lr"]
            for i in range(30):
                jp = self.job_path("test", scheme, lr, i) / "job.json"
                expected_paths.add(jp)
                if self.archived and scheme == "hash_mlp":
                    if jp.exists() and read_json(jp).get("returncode") == 0 and (jp.parent / "metrics.json").exists():
                        auxiliary_hash += 1
                    continue
                row = self.job("test", scheme, lr, i, full=full)
                if row:
                    available[scheme][i] = row
        require(set(self.exp.glob("jobs/test/*/p*/job.json")) <= expected_paths,
                "Unexpected test job or learning rate exists.")
        paired = sorted(set.intersection(*(set(available[s]) for s in SCHEMES)))
        require(not full or paired == list(range(30)), "Full paired 30-patient cohort is missing.")
        stats, deltas = {}, {}
        for scheme in SCHEMES:
            stats[scheme] = {key: summary([available[scheme][i]["metrics"][key] for i in paired]) for key in METRICS}
            stats[scheme]["process_minutes"] = summary([
                available[scheme][i]["job"]["elapsed_seconds"] / 60 for i in paired
                if available[scheme][i]["job"] and available[scheme][i]["job"]["isolated_gpu"]])
        for scheme in TABLE_ORDER[:2]:
            deltas[scheme] = {}
            for key in METRICS:
                values = [available[scheme][i]["metrics"][key] - available["hash_mlp"][i]["metrics"][key] for i in paired]
                item = summary(values)
                direction = -1 if key == "rpe_mm" else 1
                item.update(spline_better=sum(direction * x > 0 for x in values),
                            hash_better=sum(direction * x < 0 for x in values), ties=sum(x == 0 for x in values),
                            per_patient=[dict(patient=i, spline_minus_hash=x) for i, x in zip(paired, values)])
                deltas[scheme][key] = item
        return dict(created=utc(), preliminary=not full, paired_n=len(paired), paired_patients=paired,
                    expected_patients=30, completed_counts={s: len(available[s]) for s in SCHEMES},
                    hash_control_source="archived_main_cohort" if self.archived else "fresh",
                    required_new_test_runs=60 if self.archived else 90,
                    completed_new_spline_runs=sum(len(available[s]) for s in TABLE_ORDER[:2]),
                    auxiliary_fresh_hash_runs=auxiliary_hash if self.archived else 0,
                    queue_status=state, selection=self.selection, summary=stats, paired_differences=deltas,
                    rows=[available[s][i] for i in paired for s in SCHEMES], validation=validation,
                    input_sha256={**self.input_digests, "integration_config.json": self.config_digest},
                    expected_sha256=self.config["expected_sha256"], template_sha256=self.config["template_sha256"],
                    source_sha256=self.manifest["source_sha256"], checkpoint_sha256=self.manifest["checkpoint_sha256"],
                    difference_convention="Spline minus " + ("archived" if self.archived else "fresh") +
                    " paired hash-MLP control.",
                    sd_convention="Tables use cohort SD (population_sd, divisor n), consistent with the main manuscript. "
                    "The audit also retains sample_sd (divisor n-1).")

    def report(self, audit, stem):
        snippets = prose(audit) if audit["paired_n"] > 1 else {}
        audit["rendered_snippets"] = snippets
        title = "PRELIMINARY paired-only preview" if audit["preliminary"] else "Completed motion-estimation scheme audit"
        control_note = ("Hash controls come from the archived 30-patient manuscript cohort; newly completed hash reruns are auxiliary and excluded. "
                        "The completion gate requires 60 new spline runs. Archived controls contribute no new runtime measurement."
                        if self.archived else "The hash row is a fresh paired control, not the archived manuscript cohort.")
        lines = ["# " + title, "", f"Paired patients: {audit['paired_n']} / 30. Available accuracy controls/results: {audit['completed_counts']}.", "",
                 "Only patient IDs complete in all three arms contribute. " + control_note, "",
                 "| Scheme | PSNR | SSIM | RPE (mm) |", "|---|---:|---:|---:|"]
        for scheme in TABLE_ORDER:
            cells = []
            for key, places in PRECISION.items():
                stat = audit["summary"][scheme][key]
                cells.append("pending" if stat["mean"] is None else f"{stat['mean']:.{places}f} ± " +
                             (f"{stat['population_sd']:.{places}f}" if stat["population_sd"] is not None else "pending"))
            lines.append("| " + LABEL[scheme] + " | " + " | ".join(cells) + " |")
        lines += ["", "Means and cohort standard deviations (divisor n), consistent with the main manuscript; "
                  "paired differences are spline minus hash. The JSON audit also retains sample standard deviations (divisor n-1).", "",
                  "Selected learning rates: " + ", ".join(f"{LABEL[s]} = {self.selection[s]['lr']:g}" for s in TABLE_ORDER) + "."]
        for name, snippet in snippets.items():
            lines += ["", "## " + name, "", "```latex", snippet, "```"]
        write_json(self.pending / (stem + ".json"), audit)
        atomic_text(self.pending / (stem + ".md"), "\n".join(lines) + "\n")
        return snippets

    def prepare(self):
        audit = self.collect()
        self.report(audit, "paired_preview")
        print(json.dumps({"mode": "prepare", "paired_n": audit["paired_n"], "counts": audit["completed_counts"]}), flush=True)

    def command(self, command, cwd, timeout):
        result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=timeout)
        with (self.stage / "build_commands.log").open("a") as stream:
            stream.write(json.dumps(command) + "\n" + result.stdout + "\n")
        require(result.returncode == 0, f"Build failed ({result.returncode}): {command[0]}; see {self.stage}/build_commands.log")

    def render_and_build(self, snippets):
        self.stage = Path(tempfile.mkdtemp(prefix="fm3d_motion_scheme_final_"))
        source = (self.pending / "main_template.tex").read_text()
        for name in TOKENS:
            token = "@@" + name + "@@"
            require(source.count(token) == 1, f"Expected exactly one template token: {token}")
            source = source.replace(token, snippets[name])
        require("@@" not in source, "Unreplaced template token.")
        plain = re.sub(r"(?<!\\)%[^\n]*", "", source)
        require(plain.count(r"\begin{figure}") == 7 and plain.count(r"\begin{table}") == 6 and
                len(re.findall(r"\\bibitem\{", plain)) == 16, "Unexpected figure/table/reference count.")
        require(plain.count(r"\label{tab:motion-schemes}") == 1 and "30" in plain,
                "New table label or cohort count missing.")
        table = next((m.group(0) for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", plain, re.S)
                      if r"\label{tab:motion-schemes}" in m.group(0)), "")
        require("30" in table and all(LABEL[s] in table for s in SCHEMES), "New table lacks full cohort/rows.")
        atomic_text(self.stage / "main_by_codex.tex", source)
        shutil.copy2(self.pending / "make_docx_template.py", self.stage / "make_docx_by_codex.py")
        for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source):
            asset = Path(name)
            require(not asset.is_absolute() and ".." not in asset.parts, "Unsafe figure asset path.")
            for suffix in (".pdf", ".png"):
                target = self.stage / asset.with_suffix(suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.active / asset.with_suffix(suffix), target)
        self.command([TECTONIC, "main_by_codex.tex", "--keep-logs"], self.stage, 1800)
        log = (self.stage / "main_by_codex.log").read_text(errors="replace")
        require(not re.search(r"Overfull|(?:Citation|Reference).*undefined|undefined (?:references|citations)", log, re.I),
                "TeX layout/reference warning; review staging log.")
        self.command([PYTHON, "make_docx_by_codex.py"], self.stage, 600)
        (self.stage / "proof").mkdir()
        profile = self.stage / "libreoffice_profile"
        self.command(["libreoffice", "-env:UserInstallation=" + profile.as_uri(), "--headless", "--convert-to", "pdf",
                      "--outdir", "proof", "main_by_codex.docx"], self.stage, 180)
        for name in OUTPUTS:
            require((self.stage / name).is_file() and (self.stage / name).stat().st_size > 0, f"Missing build output: {name}")
        for name in ("main_by_codex.pdf", "proof/main_by_codex.pdf"):
            result = subprocess.run(["pdftotext", str(self.stage / name), "-"], text=True, capture_output=True, check=True)
            text = result.stdout
            require("@@" not in text and "??" not in text and all(label in text for label in LABEL.values()),
                    f"PDF text/row validation failed: {name}")
            require(re.search(r"Table\s*5\b", text) and re.search(r"Table\s*6\b", text), f"New table numbering missing: {name}")
        with zipfile.ZipFile(self.stage / "main_by_codex.docx") as doc:
            xml = ElementTree.fromstring(doc.read("word/document.xml"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        require(len(xml.findall(".//w:tbl", ns)) == 7, "Expected six result tables plus one algorithm table in Word.")
        require(len(xml.findall(".//w:drawing", ns)) == 7, "Expected seven figures in Word.")
        text = " ".join(e.text or "" for e in xml.findall(".//w:t", ns))
        require("@@" not in text and all(label in text for label in LABEL.values()), "Word content validation failed.")

    def apply(self):
        receipt_path = self.pending / "integration_receipt.json"
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            require(all(digest(self.active / name) == sha for name, sha in receipt["published_sha256"].items()),
                    "Previously integrated files changed; refusing to reintegrate.")
            self.state("completed", receipt=str(receipt_path), already_applied=True)
            return
        audit = self.collect(full=True)
        # Read only small motion tensors and saved scalar metadata, once at completion.
        # mmap avoids reading the 90 large image tensors into memory.
        payload_check = r'''
import json, pathlib, sys, torch
exp, root, cache = map(pathlib.Path, sys.argv[1:4])
archived = sys.argv[4] == 'archived_main_cohort'
sel = json.loads((exp / 'selection.json').read_text())
common = {'n_steps':50, 'per':200, 'loss':'l2', 'views_per_iter':24, 'est_coarse':2,
          'est_coarse_until':.5, 'cg_iters':5, 'cg_lam':0., 'tv_iters':5, 'tv_step':.015,
          'kappa':.3, 'dc_op':'cg', 'theta_avg':1, 'context':'global', 'blend':'uniform',
          'patch_offsets':2, 'prior_batch':64, 'prior_amp':True, 'compile':True,
          'motion_kind':'akima', 'trans_mm':10., 'rot_deg':10., 'split':'test', 'prior':'fm'}
for i in range(30):
    old = torch.load(root / 'data/fm3d_test30_databridge' / f'p{i:02d}' / 'result.pt',
                     map_location='cpu', weights_only=False, mmap=True)
    for scheme in ('hash_mlp','akima_gd','bspline_rmsprop'):
        lr = sel[scheme]['lr']
        use_archive = archived and scheme == 'hash_mlp'
        path = (root / 'data/fm3d_test30_databridge' / f'p{i:02d}' if use_archive else
                exp / 'jobs/test' / f'{scheme}_lr{lr:g}' / f'p{i:02d}')
        r = old if use_archive else torch.load(path / 'result.pt', map_location='cpu', weights_only=False, mmap=True)
        args = torch.load(path / 'snaps/meta.pt', map_location='cpu', weights_only=False)['args']
        if use_archive:
            args = dict(args)
            args.setdefault('prior','fm')
            if args.get('lr') is None: args['lr'] = .003
        expected = dict(common, run=i, seed=1000+i, lr=lr,
                        estimator='net' if scheme=='hash_mlp' else scheme)
        assert all(args.get(k)==v for k,v in expected.items()), f'Saved args mismatch: {path}'
        assert (root/args['ckpt']).resolve()==(root/'logs/fm3d_databridge/ckpt_iter500000.pth').resolve(), f'Checkpoint mismatch: {path}'
        assert torch.equal(r['theta_true'], old['theta_true']), f'Motion pairing failed: {path}'
        assert torch.isfinite(r['theta']).all(), f'Nonfinite estimated motion: {path}'
        m = (json.loads((cache / f'p{i:02d}.json').read_text())['metrics'] if use_archive else
             json.loads((path / 'metrics.json').read_text()))
        for key, group, field in [('psnr','final_xt','psnr_aligned'),('ssim','final_xt','ssim_aligned'),
                                  ('fdk_psnr','final','psnr_aligned'),('fdk_ssim','final','ssim_aligned')]:
            assert m[key] == r[group][field], f'Saved metric mismatch: {path}, {key}'
print(json.dumps({'validated_accuracy_payloads':90,'paired_patients':30,
                  'archived_hash_controls':30 if archived else 0,'new_test_payloads':60 if archived else 90}))
'''
        checked = subprocess.run([PYTHON, "-c", payload_check, str(self.exp), str(self.root),
                                  str(self.pending / "reference_metrics"), audit["hash_control_source"]],
                                 text=True, capture_output=True, timeout=180)
        require(checked.returncode == 0, "Saved payload validation failed: " + checked.stderr[-3000:])
        audit["payload_validation"] = json.loads(checked.stdout)
        snippets = self.report(audit, "final_results")
        original = {name: digest(self.active / name) if (self.active / name).exists() else None for name in OUTPUTS}
        self.state("building", paired_n=30)
        self.render_and_build(snippets)
        self.pins(deep=True)
        require(read_json(self.queue_status)["state"] == "complete", "Queue status changed during build.")
        if self.archived:
            self.archived_controls()  # Recheck archive fingerprints before publishing.
        for row in audit["rows"]:
            path = Path(row["path"])
            if row.get("source") == "archived_main_cohort":
                require(digest(Path(row["metrics_path"])) == row["metrics_sha256"],
                        f"Archived metric cache changed during build: {path}")
            else:
                require(digest(path / "job.json") == row["job_sha256"] and digest(path / "metrics.json") == row["metrics_sha256"],
                        f"Experiment result metadata changed during build: {path}")
        for name, sha in original.items():
            path = self.active / name
            require((digest(path) if path.exists() else None) == sha, f"Active output changed during build: {name}")
        backup = self.pending / "before_integration"
        for name, sha in original.items():
            if sha is not None:
                dest = backup / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                require(not dest.exists() or digest(dest) == sha, f"Existing backup differs: {dest}")
                if not dest.exists():
                    shutil.copy2(self.active / name, dest)
        published = {name: digest(self.stage / name) for name in OUTPUTS}
        promoted = []
        try:
            for name in OUTPUTS:
                dest = self.active / name
                require((digest(dest) if dest.exists() else None) == original[name], f"Concurrent edit before promotion: {name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix=".motion_scheme_", dir=dest.parent)
                os.close(fd)
                try:
                    shutil.copy2(self.stage / name, tmp)
                    os.replace(tmp, dest)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                promoted.append(name)
        except BaseException:
            for name in reversed(promoted):
                dest = self.active / name
                if digest(dest) == published[name]:
                    if original[name] is None:
                        dest.unlink()
                    else:
                        shutil.copy2(backup / name, dest)
            raise
        receipt = dict(completed=utc(), paired_n=30, published_sha256=published,
                       staging_directory=str(self.stage), final_audit_sha256=digest(self.pending / "final_results.json"),
                       input_sha256=audit["input_sha256"], template_sha256=audit["template_sha256"])
        write_json(receipt_path, receipt)
        cohort_note = ("60 new spline runs and the 30 archived hash-MLP controls" if self.archived else "90 fresh test runs")
        with (self.active / "revision_notes.md").open("a") as stream:
            stream.write("\n\n" + utc()[:10] + ": Integrated the completed paired 30-patient motion-estimation-scheme ablation "
                         "from reviewed templates after " + cohort_note + " passed frozen-input validation. Used "
                         "validation-selected spline learning rates, cohort standard deviations (divisor n, consistent with the main tables) "
                         "and paired differences. "
                         "Regenerated PDF/Word and verified seven figures, six result tables, sixteen references and resolved references. "
                         "Audit and original outputs: pending_motion_scheme_20260909/.\n")
        self.state("completed", paired_n=30, receipt=str(receipt_path), published_sha256=published)
        print(json.dumps({"state": "completed", "paired_n": 30, "receipt": str(receipt_path)}), flush=True)

    def watch(self):
        previous = None
        while True:
            audit = self.collect()
            key = (audit["queue_status"]["state"], tuple(audit["completed_counts"].items()))
            if key != previous:
                self.report(audit, "paired_preview")
                print(json.dumps({"state": key[0], "counts": audit["completed_counts"], "paired_n": audit["paired_n"]}), flush=True)
                previous = key
            if audit["queue_status"]["state"] == "complete":
                self.apply()
                return
            self.state("waiting", queue_state=key[0], completed_counts=audit["completed_counts"], paired_n=audit["paired_n"])
            time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "apply", "watch"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    workflow = None
    try:
        workflow = Workflow()
        if args.prepare:
            workflow.prepare()
        else:
            with (workflow.pending / ".integration.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                workflow.watch() if args.watch else workflow.apply()
    except (Exception, KeyboardInterrupt) as error:
        message = f"{type(error).__name__}: {error}"
        if workflow is not None:
            workflow.state("stopped_on_error", reason=message)
        print(message, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
