"""Run validation selection, the paired test cohort, then guarded TMI integration.

The workflow is durable and resumable. Validation alone selects the coefficients;
the same selected pair is then frozen for both image priors on all test patients.
Publication inputs are recorded before validation starts, so later author edits
are never overwritten by unattended integration.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/mirlab/anaconda3/envs/flow_matching/bin/python'
DEFAULT = ROOT / 'data/cq500_clinical_hash_workflow_20261111'
VALIDATION = ROOT / 'data/cq500_clinical_hash_validation_20261111'
TEST = ROOT / 'data/cq500_clinical_hash_selected_20261111'
CODE = [
    'scripts/drive_cq500_clinical_hash_validation.py',
    'scripts/calibrate_cq500_clinical_hash.py',
    'scripts/queue_cq500_clinical_hash_20261111.py',
    'scripts/clinical_hash_estimator.py',
    'scripts/run_cq500_clinical_hash.py',
    'scripts/run_posterior3d.py',
    'scripts/run_motion_ablation.py',
    'scripts/report_cq500_clinical_hash.py',
    'scripts/update_cq500_clinical_hash_manuscript.py',
    'scripts/finalize_cq500_clinical_hash.py',
    'docs/tmi/render_cq500_clinical_hash_figures.py',
    'docs/tmi/build_tmi.py',
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def status(out, state, **fields):
    record = dict(state=state, updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  workflow_pid=os.getpid(), physical_gpu=1,
                  validation_status=str(VALIDATION / 'status.json'),
                  test_status=str(TEST / 'status.json'), **fields)
    write(out / 'status.json', record)
    print(json.dumps(record), flush=True)


def invoke(out, label, script, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', OMP_NUM_THREADS='8',
               MKL_NUM_THREADS='8', MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    command = [PYTHON, '-u', str(ROOT / script), *map(str, args)]
    with (out / (label + '.log')).open('a') as log:
        log.write(json.dumps({'command': command, 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat()}) + '\n')
        log.flush()
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            write(out / 'active_child.json', {'pid': child.pid, 'label': label, 'command': command})
            code = child.wait()
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            if child.poll() is None:
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
            raise
        finally:
            write(out / 'active_child.json', {'pid': child.pid, 'label': label,
                                             'command': command, 'returncode': child.poll()})
        if code:
            raise RuntimeError(f'{label} failed with exit {code}; see {out / (label + ".log")}')


def verify_sources(plan):
    for name, expected in plan['source_sha256'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f'Workflow source changed after preparation: {name}')


def prepare(out):
    if (out / 'workflow_plan.json').exists():
        raise RuntimeError('Workflow already prepared; retain its original publication inputs.')
    journal = out / 'preparation_plan.json'
    if journal.exists():
        plan = json.loads(journal.read_text())
        verify_sources(plan)
    else:
        if any(p.name != '.lock' for p in out.iterdir()):
            raise RuntimeError('Preparation requires a new workflow directory.')
        if (VALIDATION / 'manifest.json').exists() or (TEST / 'manifest.json').exists():
            raise RuntimeError('Fresh validation/test destinations required for this workflow.')
        code = CODE + [str(path.relative_to(ROOT)) for path in sorted((ROOT / 'fm3d').glob('*.py'))]
        source = (ROOT / 'docs/tmi/main_tmi.tex').read_text()
        assets = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', source)
        publication_inputs = ['docs/tmi/main_tmi.tex', 'docs/tmi/build_tmi.py',
                              *['docs/tmi/' + name for name in assets]]
        plan = dict(schema='cq500.clinical_hash.validation_workflow.v1',
                    created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    authorization='Author selected validation adjustment of regularization, followed by test evaluation; retain CQ500 image priors and clinical hash architecture/D0 normalization.',
                    source_sha256={name: sha(ROOT / name) for name in code},
                    publication_input_sha256={name: sha(ROOT / name) for name in publication_inputs},
                    validation_root=str(VALIDATION), test_root=str(TEST),
                    validation_jobs=36, test_jobs=60, physical_gpu=1)
        write(journal, plan)
    if not (out / 'publication_plan.json').exists():
        invoke(out, 'prepare_publication_plan', 'scripts/finalize_cq500_clinical_hash.py',
               '--prepare-plan', '--run-root', out)
    publication = json.loads((out / 'publication_plan.json').read_text())
    if publication['source_sha256'] != plan['publication_input_sha256']:
        raise RuntimeError('Publication inputs changed during preparation; retain the original journal for review.')
    plan['publication_plan_sha256'] = sha(out / 'publication_plan.json')
    write(journal, plan)
    if not (VALIDATION / 'manifest.json').exists():
        if VALIDATION.exists() and any(VALIDATION.iterdir()):
            if any(VALIDATION.glob('jobs/**/result.pt')):
                raise RuntimeError('Validation results without a manifest require review; no files moved.')
            archive = out / 'preparation_attempts' / dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            archive.parent.mkdir(exist_ok=True)
            shutil.move(str(VALIDATION), str(archive))
        invoke(out, 'prepare_validation', 'scripts/calibrate_cq500_clinical_hash.py', '--prepare', '--out', VALIDATION)
    sys.path.insert(0, str(ROOT / 'scripts'))
    from calibrate_cq500_clinical_hash import check_protocol
    check_protocol(VALIDATION, json.loads((VALIDATION / 'manifest.json').read_text()))
    plan['validation_manifest_sha256'] = sha(VALIDATION / 'manifest.json')
    verify_sources(plan)
    write(out / 'workflow_plan.json', plan)
    status(out, 'prepared', validation_jobs=36, test_jobs=60)


def wait_gpu_idle(out):
    while True:
        result = subprocess.check_output(['nvidia-smi', '-i', '1', '--query-compute-apps=pid',
                                          '--format=csv,noheader,nounits'], text=True)
        pids = [int(line.strip()) for line in result.splitlines() if line.strip().isdigit()]
        if not pids:
            return
        status(out, 'waiting_for_gpu1_before_publication', compute_pids=pids)
        time.sleep(15)


def execute(out, resume):
    if not (out / 'workflow_plan.json').exists() and resume:
        prepare(out)
    plan = json.loads((out / 'workflow_plan.json').read_text())
    if plan['validation_root'] != str(VALIDATION) or plan['test_root'] != str(TEST) or plan['physical_gpu'] != 1:
        raise RuntimeError('Unexpected workflow destinations or GPU.')
    if sha(out / 'publication_plan.json') != plan['publication_plan_sha256']:
        raise RuntimeError('Launch-time publication plan changed.')
    if sha(VALIDATION / 'manifest.json') != plan['validation_manifest_sha256']:
        raise RuntimeError('Prespecified validation manifest changed.')
    verify_sources(plan)
    integration_path = TEST / 'publication/integration_status.json'
    if integration_path.exists():
        integration = json.loads(integration_path.read_text())
        if integration.get('state') == 'applied':
            audit = json.loads((TEST / 'publication/integration_audit.json').read_text())
            publication = json.loads((out / 'publication_plan.json').read_text())
            if (audit['previous_source_sha256'] != publication['source_sha256']['docs/tmi/main_tmi.tex']
                    or audit['completion_receipt_sha256'] != sha(TEST / 'completion_receipt.json')):
                raise RuntimeError('Applied integration does not belong to this workflow.')
            status(out, 'complete', already_applied=True, integration=integration)
            return
    status(out, 'validation_running', validation_jobs=36, test_jobs=60)
    invoke(out, 'validation', 'scripts/calibrate_cq500_clinical_hash.py',
           '--resume' if resume else '--run', '--out', VALIDATION)
    selection = VALIDATION / 'selection.json'
    chosen = json.loads(selection.read_text())
    if chosen.get('status') != 'complete' or chosen.get('schema') != 'cq500.clinical_hash.validation_selection.v1':
        raise RuntimeError('Validation did not produce a complete selection receipt.')
    verify_sources(plan)
    status(out, 'validation_complete', selected=chosen['selected'], selection_sha256=sha(selection))
    if not (TEST / 'manifest.json').exists():
        invoke(out, 'prepare_test', 'scripts/queue_cq500_clinical_hash_20261111.py',
               '--prepare', '--out', TEST, '--selection', selection)
    target_plan = TEST / 'publication_plan.json'
    if target_plan.exists():
        if sha(target_plan) != plan['publication_plan_sha256']:
            raise RuntimeError('Selected-run publication inputs differ from original workflow inputs.')
    else:
        shutil.copy2(out / 'publication_plan.json', target_plan)
    status(out, 'test_running', selected=chosen['selected'], test_jobs=60)
    invoke(out, 'test', 'scripts/queue_cq500_clinical_hash_20261111.py',
           '--resume' if resume else '--run', '--out', TEST)
    receipt = json.loads((TEST / 'completion_receipt.json').read_text())
    if (receipt.get('status') != 'complete' or receipt.get('validated_jobs') != 60
            or receipt.get('completed_jobs') != 60 or receipt.get('paired_patients') != 30
            or receipt.get('manifest_sha256') != sha(TEST / 'manifest.json')):
        raise RuntimeError('The complete test cohort has not been validated.')
    verify_sources(plan)
    wait_gpu_idle(out)
    status(out, 'publication_running', selected=chosen['selected'])
    invoke(out, 'publication', 'scripts/finalize_cq500_clinical_hash.py', '--run-root', TEST)
    integration = json.loads((TEST / 'publication/integration_status.json').read_text())
    if integration.get('state') != 'applied':
        raise RuntimeError(f'Publication integration stopped at: {integration.get("state")}')
    status(out, 'complete', selected=chosen['selected'],
           validation_selection=str(selection), integration=integration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--run', action='store_true')
    action.add_argument('--resume', action='store_true')
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.prepare:
                prepare(out)
            else:
                execute(out, args.resume)
        except BaseException as error:
            status(out, 'stopped_on_error', error=repr(error))
            raise


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    main()
