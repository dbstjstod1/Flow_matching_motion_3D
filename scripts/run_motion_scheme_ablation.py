"""GPU-1 queue: validate two spline schemes, freeze LR choices, evaluate paired test30.

Waits for the p14 JRM diagnostic (including scoring), then an otherwise idle GPU.
Existing outputs are preserved. No manuscript results are edited automatically.
"""
from pathlib import Path
import csv
import fcntl
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_motion_ablation as common
OUT=ROOT/'data/motion_scheme_ablation_20260908'
PY='/home/mirlab/anaconda3/envs/flow_matching/bin/python'
SCHEMES=['hash_mlp','akima_gd','bspline_rmsprop']
GRIDS={'akima_gd':[1.,10.,100.,1000.], 'bspline_rmsprop':[.001,.01,.1,1.]}
LABELS={'hash_mlp':'Hash MLP + Adam','akima_gd':'Akima + GD','bspline_rmsprop':'B-spline + RMSprop'}
save=common.save
digest=common.digest


def status(state,**kw):
    record=dict(state=state,updated=time.strftime('%Y-%m-%d %H:%M:%S %z'),gpu=1,**kw)
    save(OUT/'status.json',record)
    print(json.dumps(record),flush=True)


def check_sources(manifest):
    for name,sha in manifest['source_sha256'].items():
        if digest(ROOT/name)!=sha: raise RuntimeError(f'Frozen source changed: {name}')
    if digest(common.CKPT)!=manifest['checkpoint_sha256']: raise RuntimeError('Checkpoint changed')


def wait_idle(job):
    while True:
        pilot=ROOT/'data/jrm_released_paper_p14_20260908/status.json'
        state=json.loads(pilot.read_text())['state'] if pilot.exists() else 'complete'
        busy=common.gpu_processes(1)
        if state in ['complete','complete_with_contended_timing','stopped_on_error'] and not busy:
            time.sleep(10)
            if not common.gpu_processes(1): return
        status('waiting_for_gpu1',job=job,predecessor_state=state,compute_pids=sorted(busy))
        time.sleep(20)


def report(selection=None):
    rows=[]
    for p in sorted(OUT.glob('jobs/*/*/p*/metrics.json')):
        m=json.loads(p.read_text())
        j=json.loads((p.parent/'job.json').read_text())
        rows.append(dict(stage=j['stage'],scheme=j['scheme'],lr=j['lr'],patient=j['patient'],
                         process_minutes=j['elapsed_seconds']/60,isolated_gpu=j['isolated_gpu'],**m))
    summary=[]
    for stage,scheme,lr in sorted({(r['stage'],r['scheme'],r['lr']) for r in rows}):
        g=[r for r in rows if (r['stage'],r['scheme'],r['lr'])==(stage,scheme,lr)]
        item=dict(stage=stage,scheme=scheme,lr=lr,n=len(g))
        for key in ['psnr','ssim','rpe_mm','fdk_psnr','fdk_ssim']:
            values=[r[key] for r in g]
            item[key]=dict(mean=statistics.mean(values),sd=statistics.stdev(values) if len(values)>1 else None)
        times=[r['process_minutes'] for r in g if r['isolated_gpu']]
        item['runtime_n']=len(times)
        item['process_minutes']=statistics.mean(times) if times else None
        summary.append(item)
    save(OUT/'results.json',dict(selection=selection,rows=rows,summary=summary))
    if rows:
        with (OUT/'results.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# Motion estimation scheme ablation','',
           'Preliminary until all paired test cases finish. This compares complete motion-estimation schemes, including their representation, optimizer, bounds and state schedules. No p-values.','',
           '| Split | Scheme | LR | n | PSNR | SSIM | RPE (mm) | Process min (isolated n) |',
           '|---|---|---:|---:|---:|---:|---:|---|']
    for r in summary:
        runtime='—' if r['process_minutes'] is None else f"{r['process_minutes']:.2f} ({r['runtime_n']})"
        lines.append(f"| {r['stage']} | {LABELS[r['scheme']]} | {r['lr']:g} | {r['n']} | {r['psnr']['mean']:.3f} | {r['ssim']['mean']:.4f} | {r['rpe_mm']['mean']:.4f} | {runtime} |")
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def run_job(stage,scheme,lr,i,manifest):
    path=OUT/'jobs'/stage/f'{scheme}_lr{lr:g}'/f'p{i:02d}'
    record=path/'job.json'
    command=[PY,'-u',str(ROOT/'scripts/run_motion_scheme_case.py'),'--scheme',scheme,
             *common.FIXED,'--split',stage,'--run',str(i),'--seed',str((2000 if stage=='val' else 1000)+i),
             '--lr',str(lr),'--per','200','--out',str(path)]
    if record.exists():
        j=json.loads(record.read_text())
        if j['command']!=command: raise RuntimeError(f'Configuration mismatch: {path}')
        if j.get('invalid_numerics'): return None
        if j.get('returncode')==0 and (path/'result.pt').exists():
            return json.loads((path/'metrics.json').read_text()) if (path/'metrics.json').exists() else common.metrics(path)
        raise RuntimeError(f'Incomplete prior attempt preserved: {path}')
    check_sources(manifest)
    wait_idle(str(path.relative_to(OUT)))
    path.mkdir(parents=True,exist_ok=True)
    import shutil
    if shutil.disk_usage(OUT).free<8*1024**3: raise RuntimeError('Less than 8 GiB free')
    info=dict(command=command,stage=stage,scheme=scheme,lr=lr,patient=i,gpu=1,start_unix=time.time())
    save(record,info)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    extra=set()
    with (path/'run.log').open('w') as log:
        start=time.perf_counter()
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        info['pid']=child.pid;save(record,info)
        status('running',job=str(path.relative_to(OUT)),scheme=scheme,patient=i,pid=child.pid)
        try:
            while child.poll() is None:
                extra.update(common.gpu_processes(1)-{child.pid})
                time.sleep(2)
        except BaseException:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
        finally:
            info.update(returncode=child.poll(),end_unix=time.time(),elapsed_seconds=time.perf_counter()-start,
                        isolated_gpu=not extra,concurrent_compute_pids=sorted(extra))
            save(record,info)
    check_sources(manifest)
    if child.returncode:
        if stage=='val' and 'Nonfinite optimization in' in (path/'run.log').read_text(errors='replace'):
            info['invalid_numerics']=True;save(record,info);return None
        raise RuntimeError(f'Failed job: {path}')
    # Assert pairing and preserve actual scheme names in the saved posterior arguments.
    import torch
    r=torch.load(path/'result.pt',map_location='cpu',weights_only=False)
    if stage=='test':
        ref=torch.load(ROOT/'data/fm3d_test30_databridge'/f'p{i:02d}'/'result.pt',map_location='cpu',weights_only=False)
        if not torch.equal(r['theta_true'],ref['theta_true']): raise RuntimeError('Test motion pairing failed')
    return common.metrics(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        paths=list((ROOT/'fm3d').glob('*.py'))+[ROOT/'scripts'/name for name in
            ['run_motion_scheme_ablation.py','run_motion_scheme_case.py','motion_scheme_estimators.py',
             'run_motion_ablation.py','run_posterior3d.py']]+[ROOT/'bench/thies/vendor/moco_diff_likelihood/akima_spline.py',
             OUT/'assets/jrm_cubic_bspline_V360_C20.npy']
        manifest=dict(source_sha256={str(p.relative_to(ROOT)):digest(p) for p in paths},
            checkpoint_sha256=digest(common.CKPT),fixed_args=common.FIXED,
            validation_cases=[0,1,2],validation_seeds=[2000,2001,2002],test_cases=list(range(30)),
            test_seeds=list(range(1000,1030)),initial_lr_grids=GRIDS,hash_mlp_lr=.003,
            selection='minimum mean validation RPE after mean-pose removal; smaller lr breaks ties',
            boundary_extension='up to two extra decades at a selected grid boundary, before test data',
            scheme_contract='30-node Akima + GD (decay .97 per inner iteration, reset each fit); 20-control-point released cubic B-spline + RMSprop (moments reset each fit); deployed hash MLP + Adam (persistent moments). Common mm/axis-angle output, common projection MSE and view seed 0. Spline coefficients unbounded in mm/degrees; deployed hash output bounded.')
        mp=OUT/'manifest.json'
        if mp.exists() and json.loads(mp.read_text())!=manifest: raise RuntimeError('Manifest mismatch')
        save(mp,manifest)
        status('scheduled',schemes=SCHEMES)
        report()
        selection={'hash_mlp':dict(lr=.003,rule='fixed deployed setting')}
        for i in range(3):
            run_job('val','hash_mlp',.003,i,manifest)
            report()
        for scheme,grid0 in GRIDS.items():
            grid=list(grid0);scores={}
            for round_idx in range(3):
                for lr in sorted(grid):
                    if lr in scores:continue
                    group=[]
                    for i in range(3):
                        row=run_job('val',scheme,lr,i,manifest)
                        report()
                        if row is None:break
                        group.append(row)
                    scores[lr]=statistics.mean(r['rpe_mm'] for r in group) if len(group)==3 else None
                ranking=sorted((score,lr) for lr,score in scores.items() if score is not None)
                if not ranking:raise RuntimeError(f'No valid validation setting: {scheme}')
                best=ranking[0][1]
                if best not in [min(grid),max(grid)] or round_idx==2:break
                grid.append(best/10 if best==min(grid) else best*10)
            selection[scheme]=dict(lr=best,validation_rpe=ranking[0][0],scores=scores,
                boundary_after_search=best in [min(grid),max(grid)])
        # JSON round trip normalizes numeric dict keys for reliable restart comparison.
        selection=json.loads(json.dumps(selection))
        sp=OUT/'selection.json'
        if sp.exists() and json.loads(sp.read_text())!=selection:raise RuntimeError('Frozen LR selection mismatch')
        save(sp,selection)
        report(selection)
        for i in range(30):
            for scheme in SCHEMES:
                run_job('test',scheme,selection[scheme]['lr'],i,manifest)
                report(selection)
        status('complete',test_cases=30,schemes=SCHEMES,report=str(OUT/'report.md'))


if __name__=='__main__':
    def stop(signum,frame):raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    try:main()
    except BaseException as e:
        OUT.mkdir(parents=True,exist_ok=True)
        status('stopped_on_error',error=repr(e))
        raise
