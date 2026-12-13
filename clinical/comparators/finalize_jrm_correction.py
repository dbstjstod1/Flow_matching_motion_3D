"""Integrate completed corrected clinical JRM outputs into the local TMI draft.

The normal-case gross-stability gate and all seven case contracts must pass
before replacing figures or methods. Existing manuscript text is matched
exactly so concurrent author edits are not silently overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


OLD_METHOD = """The nominal FDK background outside the common image region was held
fixed during image updates. The displayed JRM-ADM output is the final denoised prediction,
following its released implementation."""

NEW_METHOD = """Image updates and the prior penalty were evaluated in image space,
with network padding fixed to air. The physical grid was extended by
92 axial and 32 transverse voxels on each side, with the exterior image
jointly optimized and the learned prior restricted to the common image
region. FDK initialization was followed by 100 image-only RMSprop steps
at nominal geometry (learning rate 0.001), before joint reconstruction.
Image and motion learning rates were 0.001 and 0.01 for the first
50 diffusion steps, then 0.0005 and 0.001, respectively. Motion fitting
used a fixed nominal-geometry detector-row band supported by the image
region; image updates used all measured valid rays. These numerical
settings were checked on a normal scan before application to the motion
cohort. The displayed JRM-ADM output is the final denoised prediction,
following its released implementation."""


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--paper-dir", required=True, type=Path)
    p.add_argument("--comparison-report", required=True, type=Path)
    args = p.parse_args()
    run, paper = args.run_dir.resolve(), args.paper_dir.resolve()
    gate_path = run / "normal_validation/gate_report.json"
    gate = load(gate_path)
    if gate["status"] != "passed":
        raise RuntimeError("Normal-scan stability verification has not passed")
    plan = load(run / "plan.json")
    from scripts.run_clinical_comparators_20261109 import completed
    for stage in plan["stages"]:
        if stage["kind"] == "infer" or stage["id"] == "gate_jrm_normal_stability":
            if not completed(run, stage):
                raise RuntimeError(f"Missing validated completion receipt: {stage['id']}")
    normal_report = load(gate["report"])
    if digest(gate["report"]) != gate["report_sha256"]:
        raise ValueError("The passed stability gate refers to a different normal result")
    case_ids = plan["case_order"]
    if len(case_ids) != 7 or len(set(case_ids)) != 7:
        raise ValueError("Expected the complete seven-case cohort")
    source_hashes = normal_report["provenance"]["source_sha256"]
    expected_config = dict(steps=100, gamma=.03, physics_domain="extended", initial_image="fdk",
                           initial_image_lr=.001, initial_motion_lr=.01, initial_dc_steps=100,
                           ext_z=92, ext_xy=32, fixed_motion=False)
    replacements = []
    for cid in case_ids:
        report_path = run / "inference/jrm" / cid / "report.json"
        report = load(report_path)
        if report["status"] != "completed" or report["outer_step"] != 100 or report["case_id"] != cid:
            raise ValueError(f"Incomplete corrected case: {cid}")
        provenance = report["provenance"]
        if any(provenance["config"].get(key) != value for key, value in expected_config.items()):
            raise ValueError(f"Inference settings differ from the manuscript: {cid}")
        stable_config = lambda config: {k:v for k,v in config.items() if k not in ("case_id", "output")}
        if stable_config(provenance["config"]) != stable_config(normal_report["provenance"]["config"]):
            raise ValueError(f"Normal validation used different numerical settings: {cid}")
        if provenance["checkpoint_sha256"] != plan["checkpoint"]["sha256"]:
            raise ValueError(f"Different clinical checkpoint: {cid}")
        if source_hashes != provenance["source_sha256"]:
            raise ValueError("Inference source differs across cases")
        for name in ("volume_mu", "dc_volume_mu", "theta_hat_mm_rad"):
            spec = report["outputs"][name]
            if digest(report_path.parent / spec["file"]) != spec["sha256"]:
                raise ValueError(f"Changed corrected output: {cid}/{name}")
        replacements.append(dict(case_id=cid, report=str(report_path), sha256=digest(report_path)))
    manuscript = paper / "main_tmi.tex"
    source = manuscript.read_text()
    if OLD_METHOD not in source and NEW_METHOD not in source:
        raise RuntimeError("Clinical methods changed during the run; review the new protocol before merging")
    readme = paper / "README.md"
    readme_source = readme.read_text()
    old_note = """  현재 Figure 7의 JRM 배열은 이전 실행 결과이며, 수정 추론의 정상 스캔 검증과
  전체 7건 재실행이 완료된 뒤 교체해야 한다. 초기화·물리적 support·motion drift도
  `data/clinical_comparators/20261110_jrm_diagnosis/`에서 검증 중이다."""
    new_note = ("  수정 추론의 정상 스캔 100단계 안정성 검사와 임상 7건 재실행이 완료되어\n"
                "  Figure 7 및 전체 7건 supplement를 교체했다. 결과는\n"
                f"  `data/clinical_comparators/{run.name}/`에 보존했다.\n"
                "  정상 스캔 검사는 큰 수치적 실패를 확인하는 절차이며 임상 정확도 검증이 아니다.\n"
                "  새 JRM 영상은 이전 영상의 화살표를 자동으로 물려받지 않으며, 추가 주석은 재검토 후 지정한다.")
    if readme_source.count(old_note) + readme_source.count(new_note) != 1:
        raise RuntimeError("README correction status changed during inference; review before replacing")
    archive = paper / "archive" / ("before_corrected_jrm_" + run.name)
    if not archive.exists():
        archive.mkdir(parents=True)
        for rel in ("main_tmi.tex", "main_tmi.pdf", "main_tmi_clean.pdf", "README.md",
                    "figures/fig_clinical_comparators.pdf", "figures/fig_clinical_comparators.png",
                    "figures/clinical_comparators_all7.pdf", "provenance/clinical_comparator_figure_20261110.json"):
            path = paper / rel
            if path.exists():
                target = archive / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    subprocess.run([sys.executable, str(paper / "make_clinical_comparator_figure.py"),
                    "--comparison-report", str(args.comparison_report.resolve()),
                    "--jrm-results-root", str(run / "inference/jrm")], check=True)
    if manuscript.read_text() != source:
        raise RuntimeError("Manuscript changed while rendering; author edits preserved")
    manuscript.write_text(source.replace(OLD_METHOD, NEW_METHOD))
    subprocess.run([sys.executable, str(paper / "build_tmi.py")], check=True)
    if readme.read_text() != readme_source:
        raise RuntimeError("README changed during integration; author edits preserved")
    readme.write_text(readme_source.replace(old_note, new_note))
    result = dict(status="completed", normal_gate=str(gate_path),
                  normal_gate_sha256=digest(gate_path), corrected_cases=replacements,
                  clinical_accuracy_inferred=False, jrm_arrows="withheld until visual reinspection",
                  build_audit=load(paper / "provenance/build_audit.json"),
                  paper_dir=str(paper), archive=str(archive))
    (run / "paper_integration.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(status="completed", corrected_cases=7, paper_dir=str(paper))))


if __name__ == "__main__":
    main()
