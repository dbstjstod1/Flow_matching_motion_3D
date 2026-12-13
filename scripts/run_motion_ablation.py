"""Sequential, resumable independent-pose ablation; validation selects lr before test.

Launch with the flow_matching Python. Jobs wait for an idle GPU, never stop other jobs,
and preserve completed outputs. See docs/experiments/motion_parameterization_ablation.md.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/motion_ablation_20260908'
CKPT = ROOT / 'logs/fm3d_databridge/ckpt_iter500000.pth'
LRS = [.003, .001, .01, .03]  # pilot at the deployed lr first; every candidate gets all 3 cases
FIXED = ['--ckpt', str(CKPT), '--n_steps', '50', '--loss', 'l2',
         '--views_per_iter', '24', '--est_coarse', '2', '--est_coarse_until', '.5',
         '--per_sched', 'const', '--dc_op', 'cg', '--cg_iters', '5', '--cg_lam', '0',
         '--kappa', '.3', '--tv_step', '.015', '--tv_iters', '5', '--pnp_k', '1',
         '--dc_views', '0', '--alpha', '.02', '--alpha_p', '2', '--theta_avg', '1',
         '--passes', '1', '--context', 'global', '--blend', 'uniform',
         '--patch_offsets', '2', '--prior_batch', '64', '--prior_amp', '--compile',
         '--metric_mode', 'defer', '--metric_every', '5', '--motion_kind', 'akima',
         '--trans_mm', '10', '--rot_deg', '10']


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def status(state, **kw):
    value = dict(state=state, updated=time.strftime('%Y-%m-%d %H:%M:%S %z'), **kw)
    save(OUT / 'status.json', value)
    print(json.dumps(value), flush=True)


def gpu_processes(gpu):
    p = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                        '--format=csv,noheader,nounits'], check=True,
                       capture_output=True, text=True)
    return {int(s.strip()) for s in p.stdout.splitlines() if s.strip().isdigit()}


def idle_gpu(gpus, job):
    while True:
        for gpu in gpus:
            if not gpu_processes(gpu):
                time.sleep(10)
                if not gpu_processes(gpu):
                    return gpu
        status('waiting_for_idle_gpu', job=job, gpus=gpus)
        time.sleep(30)


def metrics(path):
    import torch
    from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
    from fm3d.rigid_motion import reprojection_error, zero_centre_gauge, motion_error, trajectory_roughness
    torch.set_num_threads(4)
    r = torch.load(path / 'result.pt', map_location='cpu', weights_only=False)
    th, tt = r['theta'].double(), r['theta_true'].double()
    if not torch.isfinite(th).all() or not torch.isfinite(r['x_t']).all():
        raise RuntimeError(f'Nonfinite result: {path}')
    cfg = ConeBeam3DConfig.thies(n_views=len(th))
    P = build_conebeam_orbit(cfg, device='cpu', dtype=torch.float64)
    raw = reprojection_error(th, tt, P)['rpe_mm']
    zc = reprojection_error(zero_centre_gauge(th), tt, P)['rpe_mm']
    row = dict(psnr=r['final_xt']['psnr_aligned'], ssim=r['final_xt']['ssim_aligned'],
               fdk_psnr=r['final']['psnr_aligned'], fdk_ssim=r['final']['ssim_aligned'],
               rpe_mm=zc, rpe_raw_mm=raw, **motion_error(th, tt, cfg=cfg),
               **trajectory_roughness(th, tt))
    if not all(math.isfinite(v) for v in row.values()):
        raise RuntimeError(f'Nonfinite metric: {path}')
    save(path / 'metrics.json', row)
    return row


def run_job(stage, arm, i, estimator, lr, per, manifest, gpus):
    path = OUT / stage / arm / f'p{i:02d}'
    seed = (2000 if stage == 'val' else 1000) + i
    command = [sys.executable, '-u', str(ROOT / 'scripts/run_posterior3d.py'), *FIXED,
               '--split', stage, '--run', str(i), '--seed', str(seed),
               '--estimator', estimator, '--lr', str(lr), '--per', str(per), '--out', str(path)]
    record = path / 'job.json'
    if record.exists():
        old = json.loads(record.read_text())
        if old['command'] != command:
            raise RuntimeError(f'Refusing to reuse a different configuration: {path}')
        if old.get('returncode') == 0 and (path / 'result.pt').exists():
            return json.loads((path / 'metrics.json').read_text()) if (path / 'metrics.json').exists() else metrics(path)
        raise RuntimeError(f'Incomplete prior attempt requires inspection; preserving it: {path}')
    for name, expected in manifest['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f'Source changed during the experiment: {name}')
    gpu = idle_gpu(gpus, str(path.relative_to(OUT)))
    if shutil.disk_usage(OUT).free < 8 * 1024**3:
        raise RuntimeError('Less than 8 GiB free; stopping before the next case')
    path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    start = time.time()
    info = dict(command=command, gpu=gpu, start_unix=start, estimator=estimator,
                lr=lr, per=per, split=stage, patient_index=i, seed=seed)
    save(record, info)
    status('running', job=str(path.relative_to(OUT)), gpu=gpu)
    concurrent = set()
    with (path / 'run.log').open('w') as log:
        p = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        info['pid'] = p.pid
        save(record, info)
        while True:
            try:
                rc = p.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                concurrent.update(gpu_processes(gpu) - {p.pid})
    info.update(returncode=rc, end_unix=time.time(), elapsed_seconds=time.time()-start,
                concurrent_compute_pids=sorted(concurrent), isolated_gpu=not concurrent)
    save(record, info)
    if rc != 0 or not (path / 'result.pt').exists():
        raise RuntimeError(f'Failed job (rc={rc}): {path}; see run.log')
    return metrics(path)


def report(selection):
    rows = []
    for m in sorted(OUT.glob('*/*/p*/metrics.json')):
        row = json.loads(m.read_text())
        job = json.loads((m.parent / 'job.json').read_text())
        rows.append(dict(stage=job['split'], arm=m.parent.parent.name, patient=job['patient_index'],
                         **row, seconds=job['elapsed_seconds'],
                         isolated_gpu=job['isolated_gpu']))
    # Archived hash-MLP controls use the exact same patient/seed pairs. Compare all available pairs.
    import torch
    for row in list(rows):
        if row['stage'] != 'test':
            continue
        i = row['patient']
        ref = ROOT / 'data/fm3d_test30_databridge' / f'p{i:02d}'
        test = OUT / 'test' / row['arm'] / f'p{i:02d}'
        a = torch.load(test / 'result.pt', map_location='cpu', weights_only=False)
        b = torch.load(ref / 'result.pt', map_location='cpu', weights_only=False)
        if not torch.equal(a['theta_true'], b['theta_true']):
            raise RuntimeError(f'Motion pairing mismatch at test p{i:02d}')
        ref_meta = torch.load(ref / 'snaps/meta.pt', map_location='cpu', weights_only=False)['args']
        if ref_meta['seed'] != 1000+i or ref_meta['split'] != 'test' or ref_meta['run'] != i:
            raise RuntimeError(f'Patient/seed mismatch at {ref}')
        expected = dict(n_steps=50, per=200, loss='l2', views_per_iter=24,
                        est_coarse=2, est_coarse_until=.5, dc_op='cg', cg_iters=5,
                        tv_iters=5, tv_step=.015, kappa=.3, theta_avg=1,
                        blend='uniform', patch_offsets=2, trans_mm=10., rot_deg=10.)
        if any(ref_meta.get(k) != v for k,v in expected.items()):
            raise RuntimeError(f'Archived inference protocol mismatch at {ref}')
        if (ROOT / ref_meta['ckpt']).resolve() != CKPT.resolve():
            raise RuntimeError(f'Archived prior mismatch at {ref}')
        cache = OUT / 'reference_metrics' / f'p{i:02d}.json'
        if cache.exists():
            control = json.loads(cache.read_text())
        else:
            # Compute in an output-local scratch directory; never write into the archived cohort.
            scratch = OUT / 'reference_metrics' / f'p{i:02d}'
            scratch.mkdir(parents=True, exist_ok=True)
            link = scratch / 'result.pt'
            if not link.exists():
                link.symlink_to(ref / 'result.pt')
            control = metrics(scratch)
            save(cache, control)
        rows.append(dict(stage='test', arm='hash_mlp_archived', patient=i, **control,
                         seconds=None, isolated_gpu=None))
    paired = []
    controls = {r['patient']: r for r in rows if r['stage']=='test' and r['arm']=='hash_mlp_archived'}
    for r in rows:
        if r['stage']=='test' and r['arm']=='direct' and r['patient'] in controls:
            c = controls[r['patient']]
            paired.append(dict(patient=r['patient'], **{k:r[k]-c[k] for k in
                               ['psnr','ssim','rpe_mm','fdk_psnr','fdk_ssim']}))
    save(OUT / 'results.json', dict(selection=selection, rows=rows, paired_direct_minus_hash=paired))
    if rows:
        with (OUT / 'results.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ['# Motion-parameterization ablation', '',
             'Preliminary until all 30 paired test cases finish. Values are mean ± sample SD; no p-values.', '',
             '| Split | Arm | n | Final PSNR | Final SSIM | RPE (mm) | FDK PSNR | Process min |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for stage, arm in sorted({(r['stage'], r['arm']) for r in rows}):
        group = [r for r in rows if r['stage'] == stage and r['arm'] == arm]
        def fmt(k):
            vals = [r[k] for r in group]
            return f'{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}' if len(vals)>1 else f'{vals[0]:.4f}'
        times = [r['seconds']/60 for r in group if r['seconds'] is not None and r['isolated_gpu']]
        timing = f'{statistics.mean(times):.2f} (n={len(times)})' if times else '—'
        lines.append(f'| {stage} | {arm} | {len(group)} | '+ ' | '.join(fmt(k) for k in ['psnr','ssim','rpe_mm','fdk_psnr'])+f' | {timing} |')
    if paired:
        lines += ['', f'Paired test differences (direct minus hash, n={len(paired)}): '+
                  ', '.join(f'{k} {statistics.mean(r[k] for r in paired):+.4f}' for k in
                            ['psnr','ssim','rpe_mm','fdk_psnr'])+'.']
    lines += ['', 'RPE removes the mean pose offset, matching the manuscript; raw RPE and trajectory roughness are in CSV.',
              'PER400 is a separate doubled-motion-budget sensitivity analysis, not the matched-budget ablation.',
              'Archived test controls have no new timing measurements; use fresh validation controls for runtime comparisons.',
              'See job.json for process timing, GPU isolation, commands, and seeds.']
    (OUT / 'report.md').write_text('\n'.join(lines)+'\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', default='1,0')
    ap.add_argument('--summarize', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.summarize:
            sel = OUT / 'selection.json'
            report(json.loads(sel.read_text()) if sel.exists() else None)
            return
        paths = sorted((ROOT / 'fm3d').glob('*.py')) + [ROOT / 'scripts/run_posterior3d.py', Path(__file__).resolve()]
        manifest_path = OUT / 'manifest.json'
        manifest = dict(source_sha256={str(p.relative_to(ROOT)): digest(p) for p in paths},
                        checkpoint=str(CKPT), checkpoint_sha256=digest(CKPT), fixed_args=FIXED,
                        learning_rates=LRS, validation_cases=[0,1,2], validation_seeds=[2000,2001,2002],
                        test_cases=list(range(30)), test_seeds=list(range(1000,1030)),
                        selection_rule='minimum mean validation RPE after mean-pose removal; smaller lr breaks ties')
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError('Manifest mismatch; refusing to mix experiment versions')
        save(manifest_path, manifest)
        gpus = [int(x) for x in args.gpus.split(',')]
        validation = {}
        # First complete the direct pilot, then its hash control, before the larger sweep.
        for i in range(3):
            for lr in LRS:
                arm = f'direct_lr{lr:g}'
                validation.setdefault(lr, []).append(run_job('val', arm, i, 'direct_bounded', lr, 200, manifest, gpus))
                report(None)
                if lr == LRS[0]:
                    run_job('val', 'hash_mlp', i, 'net', .003, 200, manifest, gpus)
                    report(None)
        ranks = sorted((statistics.mean(r['rpe_mm'] for r in values), lr) for lr, values in validation.items())
        selection = dict(lr=ranks[0][1], mean_validation_rpe=ranks[0][0], ranking=ranks,
                         selected_before_test=True, timestamp=time.time())
        sel_path = OUT / 'selection.json'
        if sel_path.exists():
            selection = json.loads(sel_path.read_text())
            if selection['lr'] != ranks[0][1]:
                raise RuntimeError('Frozen selection disagrees with validation')
        else:
            save(sel_path, selection)
        report(selection)
        for i in range(3):
            run_job('val', 'direct_per400', i, 'direct_bounded', selection['lr'], 400, manifest, gpus)
            report(selection)
        for i in range(30):
            run_job('test', 'direct', i, 'direct_bounded', selection['lr'], 200, manifest, gpus)
            report(selection)
        status('complete', test_cases=30, selected_lr=selection['lr'])


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        status('stopped_on_error', error=repr(e))
        raise
