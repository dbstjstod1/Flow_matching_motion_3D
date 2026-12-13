"""Wait for successful 300k training, then run the matched paper test30 on GPU 1."""
import argparse
from datetime import datetime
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
DEFAULT_RUN = ROOT / 'data/jrm_finetuned_300k_test30_20260911'
FLOW_PY = '/home/mirlab/anaconda3/envs/flow_matching/bin/python'
JRM_PY = '/home/mirlab/anaconda3/envs/jrm_adm/bin/python'


def now():
    return datetime.now().astimezone().isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def state(run, value, **kwargs):
    data = dict(state=value, updated=now(), coordinator_pid=os.getpid(), gpu=1, **kwargs)
    save(run / 'status.json', data)
    print(json.dumps(data), flush=True)


def load(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def prepare(run):
    import torch
    torch.set_num_threads(4)
    if (run / 'manifest.json').exists():
        raise RuntimeError('Manifest already exists; run without --prepare to resume.')
    run.mkdir(parents=True, exist_ok=True)
    runtime = run / 'runtime'; runtime.mkdir(exist_ok=False)
    for directory in ['scripts', 'fm3d']:
        dest = runtime / directory; dest.mkdir()
        for p in (ROOT / directory).glob('*.py'):
            shutil.copy2(p, dest / p.name)
    jrm = runtime / 'refs/jrm-adm'; jrm.mkdir(parents=True)
    shutil.copytree(ROOT / 'refs/jrm-adm/src', jrm / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT / 'refs/jrm-adm/config', jrm / 'config')
    for name in ['run_on_ours.py', 'paper_update_schedule.py']:
        shutil.copy2(ROOT / 'refs/jrm-adm' / name, jrm / name)
    for relative in ['data', 'logs', 'refs/jrm-adm/data', 'refs/LEAP']:
        (runtime / relative).symlink_to(ROOT / relative, target_is_directory=True)
    inputs = run / 'inputs'; inputs.mkdir(exist_ok=True)
    revision = ROOT / 'docs/arxiv/codex_review/arxiv_by_codex/akima_revision_20260909'
    for name in ['main_results.json', 'bridge_rpe.csv']:
        shutil.copy2(revision / name, inputs / name)
    shutil.copy2(ROOT / 'docs/arxiv/main.tex', inputs / 'main_at_queue.tex')
    reference = ROOT / 'data/motion_scheme_ablation_20260908/jobs/test/akima_gd_lr1000'
    reference_rows = {r['patient']: r for r in json.loads((inputs / 'main_results.json').read_text())['rows']}
    cases = {}
    for i in range(30):
        tag = f'p{i:02d}'
        casepath = ROOT / 'refs/jrm-adm/data/ours_cohort' / f'{tag}.pt'
        refpath = reference / tag / 'result.pt'
        afpath = ROOT / 'data/bench_thies_test30' / tag / 'result.pt'
        case, ref, af = load(casepath), load(refpath), load(afpath)
        assert case['spacing_mm'] == 1.0 and case['b'].shape == (1, 1, 360, 500, 700)
        assert case['yi'].shape == case['b'].shape and case['gt'].shape == (256, 256, 256)
        assert torch.equal(case['theta_true'], ref['theta_true']) and torch.equal(ref['theta_true'], af['theta_true'])
        assert case['angles'].shape == (360,)
        expected_angles = torch.remainder(torch.arange(360, dtype=torch.float64) * (2*torch.pi/360) + torch.pi/2, 2*torch.pi).float()
        assert torch.equal(case['angles'], expected_angles)
        assert abs(ref['final_xt']['psnr_aligned'] - reference_rows[tag]['psnr']) < 1e-6
        assert abs(ref['final_xt']['ssim_aligned'] - reference_rows[tag]['ssim']) < 1e-6
        assert 'out_vol' in af
        cases[tag] = {str(p): digest(p) for p in [casepath, refpath, afpath]}
        print(f'Preflight {tag}: matched motion, 360-view case, current manuscript reference; hashes recorded.', flush=True)
    sources = {}
    for directory in ['scripts', 'fm3d', 'refs/jrm-adm']:
        for p in (runtime / directory).rglob('*'):
            if p.is_file() and p.suffix in ['.py', '.yaml', '.yml'] and '/data/' not in str(p.relative_to(runtime)):
                sources[str(p.relative_to(runtime))] = digest(p)
    training_dir = ROOT / 'refs/jrm-adm/weights_finetune_released_300k_20260910'
    train_run = json.loads((training_dir / 'run.json').read_text())
    assert train_run['args']['iters'] == 300000 and len(train_run['train_files']) == 150
    assert train_run['init_weights_sha256'] == 'deb997208d37f805c21489e05b38f7ce3fee278c2dcdf0a65c359c448acc9ddc'
    manifest = dict(created=now(), project_root=str(ROOT), runtime_root=str(runtime), patients=list(range(30)),
        reference_dir=str(reference), cases=cases, source_sha256=sources,
        scoring_checkpoint=str(ROOT / 'logs/fm3d_databridge/ckpt_iter500000.pth'),
        scoring_checkpoint_sha256=digest(ROOT / 'logs/fm3d_databridge/ckpt_iter500000.pth'),
        input_sha256={p.name: digest(p) for p in inputs.iterdir()},
        training_dir=str(training_dir), training_log_dir=str(ROOT / 'logs/jrm_finetune_released_300k_20260910'),
        train_manifest_sha256=digest(training_dir / 'run.json'), target_steps=300000, gpu=1,
        inference_args=dict(vol=[224]*3, gamma=10000., prior_zflip=True, angle_batch=36, update_schedule='released', seed=42),
        protocol=dict(views=360, reconstruction_voxel_mm=1.0, scoring_grid=[256]*3,
                      simulation='Akima, 10 nodes per DoF, nominal 10mm/10deg full interval, zero-centered',
                      motion_seeds=list(range(1000, 1030)), added_noise=False,
                      image_alignment_iters=200, mask='measured region', prior_calls=100,
                      image_updates=[15]*10+[10]*90, motion_updates=[10]*10+[5]*90, motion_control_points=30),
        training_overlap='Fine-tuning uses our train150 only. Authors\' original CQ500 pretraining identities are unavailable; test overlap cannot be excluded.',
        output_policy='Separate new cohort. Final 300k EMA selected before test evaluation. No automatic manuscript rewrite.')
    save(run / 'manifest.json', manifest)
    state(run, 'prepared', validated_patients=30, next_action='Wait for successful 300k training completion.')


def verify(run, manifest, tag=None):
    runtime = Path(manifest['runtime_root'])
    for rel, expected in manifest['source_sha256'].items():
        if digest(runtime / rel) != expected:
            raise RuntimeError(f'Frozen source changed: {rel}')
    for name, expected in manifest['input_sha256'].items():
        assert digest(run / 'inputs' / name) == expected, name
    assert digest(manifest['scoring_checkpoint']) == manifest['scoring_checkpoint_sha256']
    if tag is not None:
        for path, expected in manifest['cases'][tag].items():
            assert digest(path) == expected, f'Case/reference changed: {path}'
    provenance = run / 'weights/provenance.json'
    if provenance.exists():
        assert digest(run / 'weights/model_state_dict.pth') == json.loads(provenance.read_text())['ema_sha256']
    diagnostic = manifest.get('soft_tissue_diagnostic')
    if diagnostic:
        assert digest(run / diagnostic['released_weights']) == diagnostic['released_sha256']
        assert digest(run / diagnostic['protocol_file']) == diagnostic['protocol_sha256']


def training_status(logdir, target):
    exitfile = logdir / 'exit_code.txt'
    logfile = logdir / 'train.log'
    with logfile.open('rb') as f:
        f.seek(max(0, logfile.stat().st_size-8192))
        tail = f.read().decode(errors='replace')
    steps = re.findall(r'^it\s+(\d+)\s+\|', tail, re.M)
    step = int(steps[-1]) if steps else None
    if exitfile.exists():
        code = int(exitfile.read_text().strip())
        if code != 0 or f'training complete at iter {target}' not in tail:
            raise RuntimeError(f'Training did not finish successfully: exit={code}, last_step={step}')
        return True, step
    pid = int((logdir / 'train.pid').read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        # A small grace interval covers the driver's final exit-status write.
        time.sleep(2)
        if exitfile.exists():
            return training_status(logdir, target)
        raise RuntimeError(f'Trainer {pid} stopped without a completion marker')
    return False, step


def freeze_weights(run, manifest):
    import torch
    torch.set_num_threads(4)
    source = Path(manifest['training_dir'])
    assert digest(source / 'run.json') == manifest['train_manifest_sha256']
    ck = load(source / 'ckpt_last.pth')
    assert ck['iter'] == manifest['target_steps'] == 300000
    assert ck['args']['iters'] == 300000 and ck['args']['init_weights']
    ema = torch.load(source / 'model_state_dict.pth', map_location='cpu', weights_only=True, mmap=True)
    assert ema.keys() == ck['ema'].keys()
    assert all(torch.equal(v, ck['ema'][k]) and torch.isfinite(v).all() for k, v in ema.items())
    out = run / 'weights'; out.mkdir(exist_ok=True)
    path = out / 'model_state_dict.pth'
    if path.exists():
        assert digest(path) == digest(source / path.name)
    else:
        shutil.copy2(source / path.name, path)
    save(out / 'provenance.json', dict(frozen_at=now(), iter=ck['iter'], ema_sha256=digest(path),
         source_ema=str(source / path.name), source_checkpoint=str(source / 'ckpt_last.pth'),
         source_checkpoint_sha256=digest(source / 'ckpt_last.pth'), args=ck['args'],
         ema_matches_full_checkpoint=True, training_overlap=manifest['training_overlap']))


def gpu_pids():
    output = subprocess.check_output(['nvidia-smi', '-i', '1', '--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'], text=True)
    return {int(s.strip()) for s in output.splitlines() if s.strip().isdigit()}


def measured(run, manifest, tag, phase, command):
    job = run / 'jobs' / tag / f'{phase}.json'
    if job.exists():
        old = json.loads(job.read_text())
        if old.get('returncode') == 0:
            return
        raise RuntimeError(f'Incomplete/failed previous job; preserve and inspect {job}')
    while True:
        ids = gpu_pids()
        if not ids:
            break
        state(run, 'waiting_for_gpu1', patient=tag, next_phase=phase, other_compute_pids=sorted(ids))
        time.sleep(30)
    verify(run, manifest, tag if tag.startswith('p') else None)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='1',
               MPLCONFIGDIR=str(run / 'mpl_cache'), PYTHONUNBUFFERED='1',
               PYTHONPATH=str(Path(manifest['runtime_root']) / 'refs/jrm-adm'))
    record = dict(command=command, start=now(), gpu=1, start_unix=time.time(),
                  extra_prior_image_tracing='--soft-tissue-trace' in command)
    extra = set()
    with (run / f'{tag}_{phase}.log').open('x') as log:
        proc = subprocess.Popen(command, cwd=manifest['runtime_root'], env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record['pid'] = proc.pid; save(job, record)
        last_observation = 0.
        try:
            while proc.poll() is None:
                if time.monotonic() - last_observation >= 30:
                    extra |= gpu_pids() - {proc.pid}
                    progress = run / 'traces' / tag / 'progress.json'
                    detail = json.loads(progress.read_text()) if phase == 'inference' and progress.exists() else {}
                    state(run, 'running', patient=tag, phase=phase, worker_pid=proc.pid,
                          completed_sampling_steps=detail.get('completed_steps'),
                          scored_patients=len(list((run / 'scores').glob('p*.json'))))
                    last_observation = time.monotonic()
                time.sleep(1)
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            raise
        finally:
            record.update(returncode=proc.poll(), end=now(), elapsed_seconds=time.time()-record['start_unix'],
                          isolated_gpu=not extra, concurrent_compute_pids=sorted(extra),
                          exit_poll_seconds=1, contention_poll_seconds=30)
            save(job, record)
    if proc.returncode != 0:
        raise RuntimeError(f'{tag} {phase} failed with exit {proc.returncode}; see its log.')


def run_queue(run):
    manifest = json.loads((run / 'manifest.json').read_text())
    verify(run, manifest)
    while True:
        ready, step = training_status(Path(manifest['training_log_dir']), manifest['target_steps'])
        if ready:
            break
        state(run, 'waiting_for_training', training_step=step, target_steps=300000)
        time.sleep(30)
    freeze_weights(run, manifest)
    runtime = Path(manifest['runtime_root'])
    case_script = runtime / 'scripts/run_jrm_released_case_20260909.py'
    reporter = runtime / 'scripts/report_jrm_finetuned_paper_20260911.py'
    diagnostic = manifest.get('soft_tissue_diagnostic')
    diagnostic_script = runtime / 'scripts/diagnose_jrm_finetuned_soft_tissue_20260911.py'
    if diagnostic:
        measured(run, manifest, 'cohort', 'prior_diagnostic', [JRM_PY, '-u', str(diagnostic_script), '--run-dir', str(run)])
        assert json.loads((run / 'diagnostics/soft_tissue/prior_only/complete.json').read_text())['patients'] == 30
    for i in manifest['patients']:
        tag = f'p{i:02d}'
        trace_args = ['--soft-tissue-trace'] if diagnostic and i in diagnostic['trace_patients'] else []
        measured(run, manifest, tag, 'inference', [JRM_PY, '-u', str(case_script), '--patient', str(i),
                 '--run-dir', str(run), '--model-path', str(run / 'weights/model_state_dict.pth'),
                 '--reference-dir', manifest['reference_dir']] + trace_args)
        result = run / 'recon' / f'{tag}_result.pt'
        assert result.exists() and json.loads((run / 'traces' / tag / 'progress.json').read_text())['complete']
        measured(run, manifest, tag, 'scoring', [FLOW_PY, '-u', str(reporter), '--run-dir', str(run), '--score', str(i)])
        assert (run / 'scores' / f'{tag}.json').exists()
        if trace_args:
            measured(run, manifest, tag, 'prior_trace_report', [JRM_PY, '-u', str(diagnostic_script),
                     '--run-dir', str(run), '--trace-report', str(i)])
        with (run / 'reporting.log').open('a') as log:
            env = dict(os.environ, MPLCONFIGDIR=str(run / 'mpl_cache'), OMP_NUM_THREADS='4')
            subprocess.run([FLOW_PY, str(reporter), '--run-dir', str(run), '--report'],
                           cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    measured(run, manifest, 'cohort', 'figures', [FLOW_PY, '-u', str(reporter), '--run-dir', str(run), '--figures'])
    assert json.loads((run / 'report.json').read_text())['complete']
    if diagnostic:
        for i in diagnostic['trace_patients']:
            assert json.loads((run / f'diagnostics/soft_tissue/trajectory/p{i:02d}/complete.json').read_text())['state'] == 'complete'
    state(run, 'complete', scored_patients=30, report=str(run / 'report.md'), figures=str(run / 'figures'),
          soft_tissue_diagnostic_complete=bool(diagnostic))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    ap.add_argument('--prepare', action='store_true')
    args = ap.parse_args(); run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(run)
        else:
            try:
                run_queue(run)
            except BaseException as error:
                state(run, 'stopped_on_error', reason=f'{type(error).__name__}: {error}')
                raise


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    main()
