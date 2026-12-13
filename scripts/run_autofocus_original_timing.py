"""Remeasure full-patient autofocus runtime with original kernels on idle GPU 1.

Preserves previous accelerated outputs, retries contended timings in new directories,
updates the manuscript after a complete verified cohort, then resumes the paused ablation.
"""
from __future__ import annotations
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/autofocus_original_timing_20260908'
PYTHON = '/home/mirlab/anaconda3/envs/flow_matching/bin/python'
GPU = 1
RUN_OWNER = False


def save(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def status(state, **kw):
    record=dict(state=state,updated=time.strftime('%Y-%m-%d %H:%M:%S %z'),gpu=GPU,**kw)
    save(OUT/'status.json',record);print(json.dumps(record),flush=True)


def busy():
    p=subprocess.run(['nvidia-smi','-i',str(GPU),'--query-compute-apps=pid',
                      '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    return {int(s.strip()) for s in p.stdout.splitlines() if s.strip().isdigit()}


def wait_idle(patient):
    while True:
        ids=busy()
        if not ids:
            time.sleep(10)
            if not busy(): return
        status('waiting_for_gpu1',patient=patient,compute_pids=sorted(ids))
        time.sleep(30)


def command_for(i, out):
    ref=ROOT/'data/bench_thies_test30'/f'p{i:02d}'/'result.json'
    args=json.loads(ref.read_text())['args']
    assert args['split']=='test' and args['run']==i and args['seed']==1000+i
    assert args['iters']==100 and args['est_shape']==128 and args['out_shape']==256
    assert args['trans_mm']==10 and args['rot_deg']==10
    cmd=[PYTHON,'-u',str(ROOT/'scripts/bench_thies_original.py')]
    for key,value in args.items():
        if key=='out': value=str(out)
        if value is None or value is False: continue
        cmd.append('--'+key)
        if value is not True: cmd.append(str(value))
    return cmd


def validate(i, path):
    import torch
    torch.set_num_threads(4)
    old=ROOT/'data/bench_thies_test30'/f'p{i:02d}'
    result=json.loads((path/'result.json').read_text())
    baseline=json.loads((old/'result.json').read_text())
    backend=json.loads((path/'backend.json').read_text())
    assert backend['backend']=='authors_released_kernels' and not backend['accelerated']
    assert backend['CUDA_VISIBLE_DEVICES']=='1'
    for key,value in baseline['args'].items():
        if key!='out': assert result['args'][key]==value,(i,key)
    a=torch.load(path/'result.pt',map_location='cpu',weights_only=False)
    b=torch.load(old/'result.pt',map_location='cpu',weights_only=False)
    assert torch.equal(a['theta_true'],b['theta_true']),f'Motion pairing failed: p{i:02d}'
    assert torch.isfinite(a['theta_hat']).all() and torch.isfinite(a['out_vol']).all()
    metric=lambda r,k:r['vs_gt']['output'][k]
    row=dict(patient=i,path=str(path.relative_to(ROOT)),
             estimation_seconds=result['est_seconds'],
             psnr=metric(result,'psnr_aligned'),ssim=metric(result,'ssim_aligned'),
             rpe_mm=result['rpe_zero_centred']['rpe_mm'],
             delta_psnr=metric(result,'psnr_aligned')-metric(baseline,'psnr_aligned'),
             delta_ssim=metric(result,'ssim_aligned')-metric(baseline,'ssim_aligned'),
             delta_rpe_mm=result['rpe_zero_centred']['rpe_mm']-baseline['rpe_zero_centred']['rpe_mm'],
             theta_max_abs_delta=float((a['theta_hat']-b['theta_hat']).abs().max()))
    assert all(math.isfinite(v) for v in row.values() if isinstance(v,(float,int)))
    save(path/'comparison.json',row)
    return row


def measured_case(i,manifest):
    case=OUT/f'p{i:02d}';case.mkdir(exist_ok=True)
    for attempt in range(1,4):
        path=case/f'attempt{attempt:02d}'
        job=path/'timing.json'
        if job.exists():
            meta=json.loads(job.read_text())
            if meta.get('returncode')==0 and meta.get('isolated_gpu'):
                assert meta['command']==command_for(i,path)
                row=validate(i,path)
                return dict(**row,process_seconds=meta['process_seconds'],attempt=attempt)
            if meta.get('returncode')!=0:
                raise RuntimeError(f'Failed/incomplete attempt preserved for inspection: {path}')
            continue  # completed but contended; keep it and try again after the GPU is idle
        for name,sha in {**manifest['source_sha256'], **manifest['checkpoint_sha256']}.items():
            if digest(ROOT/name)!=sha: raise RuntimeError(f'Source changed: {name}')
        if shutil.disk_usage(OUT).free<8*1024**3: raise RuntimeError('Less than 8 GiB free')
        wait_idle(i)
        path.mkdir(exist_ok=False)
        command=command_for(i,path)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',FM3D_THIES_VENDOR_BP='1',PYTHONUNBUFFERED='1')
        info=dict(patient=i,attempt=attempt,command=command,gpu=GPU,
                  backend='authors_released_kernels',start_unix=time.time())
        save(job,info);status('running',patient=i,attempt=attempt,output=str(path))
        extra=set()
        with (path/'run.log').open('w') as log:
            t0=time.perf_counter()
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            info['pid']=p.pid;save(job,info)
            while True:
                try:
                    rc=p.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    extra.update(busy()-{p.pid})
            elapsed=time.perf_counter()-t0
        info.update(returncode=rc,end_unix=time.time(),process_seconds=elapsed,
                    isolated_gpu=not extra,concurrent_compute_pids=sorted(extra))
        save(job,info)
        if rc!=0: raise RuntimeError(f'Original-kernel run failed: {path}')
        for name,sha in {**manifest['source_sha256'], **manifest['checkpoint_sha256']}.items():
            if digest(ROOT/name)!=sha: raise RuntimeError(f'Source changed during measurement: {name}')
        if extra:
            status('excluded_contended_timing',patient=i,attempt=attempt,concurrent_pids=sorted(extra))
            continue
        row=validate(i,path)
        return dict(**row,process_seconds=elapsed,attempt=attempt)
    raise RuntimeError(f'Three contended attempts at p{i:02d}; no isolated measurement available')


def summarize(rows):
    times=[r['process_seconds'] for r in rows]
    summary=dict(status='complete' if len(rows)==30 else 'partial',
                 backend='authors_released_kernels',gpu=GPU,patients=len(rows),
                 timing_scope='Complete per-patient process from launch to exit, including initialization, input simulation, model loading, filtering, 100 motion updates, final reconstruction, evaluation, plots and output saving; excludes training and queue time.',
                 mean_seconds=statistics.mean(times),mean_minutes=statistics.mean(times)/60,
                 std_seconds=statistics.stdev(times) if len(times)>1 else None,
                 reported_minutes=round(statistics.mean(times)/60,1),
                 per_patient_seconds={f'p{r["patient"]:02d}':r['process_seconds'] for r in rows},
                 accuracy_review_required=any(abs(r['delta_psnr'])>.1 or abs(r['delta_ssim'])>.001 or abs(r['delta_rpe_mm'])>.02 for r in rows),
                 accuracy_review_thresholds=dict(psnr_db=.1,ssim=.001,rpe_mm=.02),rows=rows)
    save(OUT/'summary.json',summary)
    with (OUT/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'report.md').write_text(
        '# Autofocus runtime with original released kernels\n\n'
        f'Status: {summary["status"]}; {len(rows)}/30 isolated GPU 1 measurements.\n\n'
        f'Mean total process time: {summary["mean_minutes"]:.3f} minutes per patient. '
        'Partial-cohort averages are provisional.\n\n'
        '| Patient | Total minutes | Estimation minutes | PSNR delta | SSIM delta | RPE delta (mm) |\n'
        '|---|---:|---:|---:|---:|---:|\n'+
        ''.join(f'| p{r["patient"]:02d} | {r["process_seconds"]/60:.3f} | {r["estimation_seconds"]/60:.3f} | {r["delta_psnr"]:+.5f} | {r["delta_ssim"]:+.6f} | {r["delta_rpe_mm"]:+.6f} |\n' for r in rows)+
        '\nDeltas compare original kernels with the archived accelerated-kernel accuracy results. '
        'No accuracy tables are overwritten automatically.\n')
    return summary


def resume_ablation():
    p=OUT/'paused_ablation.json'
    if not p.exists():return
    meta=json.loads(p.read_text());pid=meta['pid']
    proc=Path(f'/proc/{pid}')
    if not proc.exists():return
    st=(proc/'stat').read_text();ticks=st[st.rfind(')')+2:].split()[19]
    if ticks!=meta['proc_start_ticks']:raise RuntimeError('Refusing to signal a reused PID')
    if 'scripts/run_motion_ablation.py' not in (proc/'cmdline').read_bytes().replace(b'\0',b' ').decode():
        raise RuntimeError('Paused PID is not the ablation driver')
    os.kill(pid,signal.SIGCONT)
    meta['resumed_unix']=time.time();save(p,meta)
    print(f'Resumed ablation driver {pid}',flush=True)


def main():
    global RUN_OWNER
    os.chdir(ROOT);sys.path.insert(0,str(ROOT));OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        RUN_OWNER = True
        paths=list((ROOT/'bench/thies').rglob('*.py'))+list((ROOT/'fm3d').glob('*.py'))
        paths += [ROOT/'scripts'/n for n in ['bench_thies_estimate.py','bench_thies_original.py','run_posterior3d.py']]
        refs=[ROOT/'data/bench_thies_test30'/f'p{i:02d}'/'result.json' for i in range(30)]
        paths += refs
        ckpts={ROOT/json.loads(p.read_text())['args'][k] for p in refs for k in ['qm','ckpt']}
        manifest=dict(gpu=1,patients=list(range(30)),seeds=list(range(1000,1030)),
                      source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sorted(set(paths))},
                      checkpoint_sha256={str(p.relative_to(ROOT)):digest(p) for p in sorted(ckpts)},
                      backend='authors_released_kernels')
        dest=OUT/'manifest.json'
        if dest.exists() and json.loads(dest.read_text())!=manifest:
            raise RuntimeError('Manifest mismatch; refusing to mix experiment versions')
        save(dest,manifest)
        rows=[]
        for i in range(30):
            rows.append(measured_case(i,manifest));summary=summarize(rows)
            status('case_complete',patient=i,completed=len(rows),mean_minutes=summary['mean_minutes'])
        if summary['accuracy_review_required']:
            status('measurement_complete_accuracy_review_required',completed=30,
                   mean_minutes=summary['mean_minutes'])
        else:
            status('updating_manuscript',completed=30)
            subprocess.run([PYTHON,str(ROOT/'scripts/update_autofocus_original_timing.py')],cwd=ROOT,check=True)
            status('complete',completed=30,mean_minutes=summary['mean_minutes'],manuscript_updated=True)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status('stopped_on_error',error=repr(e))
        raise
    finally:
        if RUN_OWNER:
            resume_ablation()
