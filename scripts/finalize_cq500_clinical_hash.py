"""Build and apply TMI results only after the complete paired CQ500 rerun.

The launch-time publication plan protects intervening manuscript/figure edits.
All figures and both PDFs are built in a candidate directory first. Original
files are archived before validated replacements are installed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TMI = ROOT / 'docs/tmi'
PYTHON = '/home/mirlab/anaconda3/envs/flow_matching/bin/python'
sys.path.insert(0, str(ROOT / 'scripts'))
from report_cq500_clinical_hash import collect, sha, write_json

ASSET_MAP = {
    'fig3_provisional_comparison.pdf': 'fig3_cq500_clinical_hash_comparison.pdf',
    'fig4_provisional_quant.pdf': 'fig4_cq500_clinical_hash_quant.pdf',
    'fig5_provisional_motion.pdf': 'fig5_cq500_clinical_hash_motion.pdf',
    'fig6_provisional_bridge.pdf': 'fig6_cq500_clinical_hash_bridge.pdf',
}


def input_paths():
    source = (TMI / 'main_tmi.tex').read_text()
    assets = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', source)
    return [TMI / 'main_tmi.tex', TMI / 'build_tmi.py', *[TMI / x for x in assets]]


def prepare_plan(run_root):
    path = run_root / 'publication_plan.json'
    if path.exists():
        raise RuntimeError('Publication plan already exists; retain it for source-change protection.')
    plan = {
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in input_paths()},
        'scope': 'Replace proposed simulation numbers/figures and matched bridge ablation; preserve clinical and comparator results.',
        'apply_only_after': '60 completed validated jobs, 30 paired patients, figure audit and both successful PDF builds',
    }
    write_json(path, plan)
    print(json.dumps(plan, indent=2))


def unchanged(plan):
    for rel, expected in plan['source_sha256'].items():
        if sha(ROOT / rel) != expected:
            raise RuntimeError(f'Publication input changed during inference; preserve results for review: {rel}')


def run(command, log, *, env=None):
    with Path(log).open('w') as stream:
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


class InstallationError(RuntimeError):
    def __init__(self, cause, rollback_errors):
        self.rollback_errors = rollback_errors
        status = 'rollback incomplete' if rollback_errors else 'active files restored'
        super().__init__(f'Publication installation failed ({status}): {cause}')


def install_files(sources, archive, *, before_commit=None):
    """Stage every file, back up overwritten targets, and restore on failure.

    Staging is on the manuscript filesystem so every replacement is atomic.
    The set of files is a transaction with rollback, not an atomic directory
    swap: unrelated user files in docs/tmi remain in place.
    """
    targets = {Path(target): Path(source) for target, source in sources.items()}
    applied, existed, rollback_errors = [], {}, []
    try:
        with tempfile.TemporaryDirectory(prefix='.cq500_install_', dir=TMI) as temp:
            stage = Path(temp)
            staged = {}
            for target, source in targets.items():
                relative = target.relative_to(TMI)
                payload = stage / 'new' / relative
                payload.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, payload)
                if sha(source) != sha(payload):
                    raise RuntimeError(f'Installation staging changed: {source}')
                staged[target] = payload
            archive.mkdir(parents=True, exist_ok=False)
            for target in targets:
                existed[target] = target.exists()
                if existed[target]:
                    backup = archive / target.relative_to(TMI)
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup)
                    if sha(target) != sha(backup):
                        raise RuntimeError(f'Publication input changed while archiving: {target}')
            if before_commit is not None:
                before_commit()
            try:
                for target, payload in staged.items():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(payload, target)
                    applied.append(target)
                for target, source in targets.items():
                    if sha(target) != sha(source):
                        raise RuntimeError(f'Installed publication file differs: {target}')
            except BaseException:
                for target in reversed(applied):
                    try:
                        if existed[target]:
                            restore = stage / 'restore' / target.relative_to(TMI)
                            restore.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(archive / target.relative_to(TMI), restore)
                            os.replace(restore, target)
                        else:
                            target.unlink(missing_ok=True)
                    except BaseException as error:
                        rollback_errors.append({'path': str(target), 'error': str(error)})
                raise
    except BaseException as error:
        raise InstallationError(error, rollback_errors) from error


def finalize(run_root, preview_only=False):
    run_root = Path(run_root).resolve()
    try:
        display_run_root = str(run_root.relative_to(ROOT))
    except ValueError:
        display_run_root = str(run_root)
    receipt = json.loads((run_root / 'completion_receipt.json').read_text())
    if receipt.get('status') != 'complete' or receipt.get('completed_jobs') != 60 or receipt.get('paired_patients') != 30:
        raise RuntimeError('The full paired cohort has not completed.')
    if receipt['manifest_sha256'] != sha(run_root / 'manifest.json'):
        raise RuntimeError('Completion receipt no longer matches the manifest.')
    plan = json.loads((run_root / 'publication_plan.json').read_text())
    unchanged(plan)
    publication = run_root / 'publication'
    publication.mkdir(exist_ok=True)
    state_file = publication / 'integration_status.json'
    write_json(state_file, {'state': 'auditing', 'updated_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
    report = collect(run_root)
    write_json(publication / 'results.json', report)
    from update_cq500_clinical_hash_manuscript import update_source
    source, text_audit = update_source((TMI / 'main_tmi.tex').read_text(), report)
    write_json(publication / 'text_update_audit.json', text_audit)
    if text_audit.get('requires_editorial_review'):
        write_json(state_file, {'state': 'results_complete_editorial_review_required', 'audit': text_audit})
        return
    figures = publication / 'figures'
    figures.mkdir(exist_ok=True)
    figure_script = TMI / 'render_cq500_clinical_hash_figures.py'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    run([PYTHON, str(figure_script), '--run-root', str(run_root), '--output', str(figures),
         '--export-panels', '--device', 'cuda'], publication / 'export_panels.log', env=env)
    run([PYTHON, str(figure_script), '--run-root', str(run_root), '--output', str(figures)],
        publication / 'render_figures.log', env=env)
    for old, new in ASSET_MAP.items():
        if not (figures / new).exists():
            raise RuntimeError(f'Missing newly rendered figure {new}')
        if source.count('figures/' + old) != 1:
            raise RuntimeError(f'Expected one source reference for {old}')
        source = source.replace('figures/' + old, 'figures/' + new)
    candidate = publication / 'manuscript'
    (candidate / 'figures').mkdir(parents=True, exist_ok=True)
    (candidate / 'provenance').mkdir(exist_ok=True)
    for path in input_paths():
        if path.parent == TMI / 'figures':
            shutil.copy2(path, candidate / 'figures' / path.name)
    for filename in ASSET_MAP.values():
        shutil.copy2(figures / filename, candidate / 'figures' / filename)
    shutil.copy2(TMI / 'build_tmi.py', candidate / 'build_tmi.py')
    (candidate / 'main_tmi.tex').write_text(source)
    run([PYTHON, str(candidate / 'build_tmi.py')], publication / 'build.log', env=env)
    build = json.loads((candidate / 'provenance/build_audit.json').read_text())
    for stem in ('main_tmi', 'main_tmi_clean'):
        text = subprocess.check_output(['pdftotext', str(candidate / (stem + '.pdf')), '-'], text=True)
        if re.search(r'working\s+draft|publication details to be updated|\bTODO\b|\bTBD\b', text, re.I):
            raise RuntimeError('Reader-facing editorial placeholder in candidate PDF.')
    final_audit = {
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'run_root': str(run_root), 'completion_receipt_sha256': sha(run_root / 'completion_receipt.json'),
        'results_sha256': sha(publication / 'results.json'),
        'previous_source_sha256': plan['source_sha256']['docs/tmi/main_tmi.tex'],
        'new_source_sha256': sha(candidate / 'main_tmi.tex'),
        'figure_sha256': {name: sha(candidate / 'figures' / name) for name in ASSET_MAP.values()},
        'pose_regularization': report.get('pose_regularization'),
        'validation_selection': report.get('validation_selection'),
        'builds': build['builds'], 'text_audit': text_audit,
    }
    write_json(publication / 'integration_audit.json', final_audit)
    if preview_only:
        write_json(state_file, {'state': 'validated_candidate', 'candidate': str(candidate)})
        return
    # Prepare README and every installation payload before changing active files.
    readme = (TMI / 'README.md').read_text()
    g = report['arms']['geometry']
    weights = report.get('pose_regularization', {'relative_l1': 1.0, 'relative_smooth': 1e4})
    if report.get('validation_selection') is not None:
        estimator_description = (
            '임상 Hash-INR 구조와 손실 정규화, 검증용 3건의 평균 최종 RPE로 선택한 '
            f'L1 계수 {weights["relative_l1"]:g} 및 평활화 계수 {weights["relative_smooth"]:g}를 사용해 ')
    else:
        estimator_description = '임상 Hash-INR 구조·손실 정규화·정규화 계수를 그대로 사용해 '
    update = (f'## CQ500 임상 Hash-INR 재평가 완료\n\n'
              f'GPU 1에서 기존 CQ500 영상 prior를 유지하고 {estimator_description}테스트 30건 및 '
              f'image-linear 대조 30건을 완료했다. 본문의 제안 방법 수치와 그림 3–6은 이 실행을 따른다.\n'
              f'PSNR {g["summary"]["psnr"]["mean"]:.2f} dB, SSIM {g["summary"]["ssim"]["mean"]:.3f}, '
              f'RPE {g["summary"]["rpe"]["mean"]:.3f} mm. '
              f'두 PDF는 {build["builds"]["main_tmi"]["pages"]}쪽이며 분량 축약은 하지 않았다.\n'
              f'실행: `{display_run_root}`. '
              f'[통합 검증](provenance/cq500_clinical_hash_integration_20261111.json).\n'
              f'아래의 Akima 수치·작성 가정 설명은 이전 이력이다. 새 정량 결과는 실제 완료된 Hash-INR 실행이다.\n\n')
    first, _, rest = readme.partition('\n')
    (candidate / 'README.md').write_text(first + '\n\n' + update + rest.lstrip())
    sources = {TMI / 'figures' / name: candidate / 'figures' / name for name in ASSET_MAP.values()}
    for stem in ('main_tmi', 'main_tmi_clean'):
        for suffix in ('tex', 'pdf', 'aux', 'out', 'log'):
            src = candidate / f'{stem}.{suffix}'
            if src.exists():
                sources[TMI / src.name] = src
            elif suffix in ('tex', 'pdf'):
                raise RuntimeError(f'Missing built manuscript output: {src}')
    sources.update({
        TMI / 'README.md': candidate / 'README.md',
        TMI / 'provenance/build_audit.json': candidate / 'provenance/build_audit.json',
        TMI / 'provenance/cq500_clinical_hash_integration_20261111.json': publication / 'integration_audit.json',
        TMI / 'provenance/cq500_clinical_hash_results_20261111.json': publication / 'results.json',
    })
    archive = TMI / 'archive' / ('before_cq500_clinical_hash_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    write_json(state_file, {'state': 'installing', 'archive': str(archive),
                            'updated_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
    try:
        install_files(sources, archive, before_commit=lambda: unchanged(plan))
    except InstallationError as error:
        write_json(state_file, {
            'state': 'installation_failed_rollback_incomplete' if error.rollback_errors else 'installation_failed_rolled_back',
            'archive': str(archive), 'error': str(error), 'rollback_errors': error.rollback_errors,
            'updated_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        })
        raise
    write_json(state_file, {'state': 'applied', 'archive': str(archive),
                            'updated_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                            'builds': build['builds']})
    print(json.dumps({'state': 'applied', 'archive': str(archive), 'builds': build['builds']}, indent=2))


def terminate(signum, frame):
    """Let the installation transaction restore files on coordinator cancellation."""
    raise RuntimeError('Publication finalizer terminated by SIGTERM.')


def main():
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=ROOT / 'data/cq500_clinical_hash_20261111')
    parser.add_argument('--prepare-plan', action='store_true')
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if args.prepare_plan:
        prepare_plan(run_root)
    else:
        finalize(run_root, args.preview_only)


if __name__ == '__main__':
    main()
