"""One p14 public-weight/paper-update run on isolated GPU 1, followed by scoring.

Temporarily pauses the motion-ablation dispatcher; its current GPU job finishes normally.
Always resumes that same dispatcher on exit. Does not edit manuscript results.
"""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
JRM = ROOT/'refs/jrm-adm'
OUT = ROOT/'data/jrm_released_paper_p14_20260908'
JRM_PY = '/home/mirlab/anaconda3/envs/jrm_adm/bin/python'
FLOW_PY = '/home/mirlab/anaconda3/envs/flow_matching/bin/python'


def save(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def status(state, **kw):
    value=dict(state=state,patient='p14',gpu=1,updated=time.strftime('%Y-%m-%d %H:%M:%S %z'),**kw)
    save(OUT/'status.json',value)
    print(json.dumps(value),flush=True)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()


def identity(pid):
    s=Path(f'/proc/{pid}/stat').read_text()
    return s[s.rfind(')')+2:].split()[19]


def gpu_pids():
    p=subprocess.run(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                     check=True,capture_output=True,text=True)
    return {int(s.strip()) for s in p.stdout.splitlines() if s.strip().isdigit()}


def measured(command, cwd, label):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',PYTHONUNBUFFERED='1')
    info=dict(command=command,cwd=str(cwd),start_unix=time.time())
    extra=set()
    with (OUT/f'{label}.log').open('w') as log:
        start=time.perf_counter()
        child=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                               stdout=log,stderr=subprocess.STDOUT)
        info['pid']=child.pid
        save(OUT/f'{label}_timing.json',info)
        status(label,pid=child.pid)
        try:
            while child.poll() is None:
                extra.update(gpu_pids()-{child.pid})
                time.sleep(2)
        except BaseException:
            child.terminate()
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill();child.wait()
            raise
        finally:
            info.update(end_unix=time.time(),elapsed_seconds=time.perf_counter()-start,
                        returncode=child.poll(),concurrent_compute_pids=sorted(extra),isolated_gpu=not extra)
            save(OUT/f'{label}_timing.json',info)
    if child.returncode: raise RuntimeError(f'{label} failed; inspect {label}.log')
    return info


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'inference_timing.json').exists():
            raise RuntimeError('Prior attempt exists; preserve and inspect before rerunning.')
        paths=list((JRM/'src').rglob('*.py'))+[JRM/'run_on_ours.py',JRM/'paper_update_schedule.py',
              JRM/'config/adm_jrm.yaml',JRM/'weights/model_state_dict.pth',JRM/'data/ours_cohort/p14.pt',
              ROOT/'scripts/score_jrm_released_pilot.py',ROOT/'scripts/score_jrm_native.py',
              ROOT/'scripts/fig_paper_arxiv.py',ROOT/'scripts/run_posterior3d.py',
              ROOT/'scripts/jrm_theta_convert.py',Path(__file__).resolve()]+list((ROOT/'fm3d').glob('*.py'))
        hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
        save(OUT/'manifest.json',dict(source_and_input_sha256=hashes,patient='p14',seed=42,
             checkpoint='authors released',updates=dict(image=[15]*10+[5]*90,motion=[15]*10+[5]*90),
             views=360,volume=[224]*3,gamma=33000,angle_batch=36,prior_zflip=True,
             scope='One diagnostic; checkpoint and update schedule both differ from the manuscript cohort.'))
        paused=[]
        try:
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit(): continue
                try:
                    argv=(proc/'cmdline').read_bytes().split(b'\0')
                    if not any(a.endswith(b'/scripts/run_motion_ablation.py') or a==b'scripts/run_motion_ablation.py' for a in argv): continue
                    pid=int(proc.name)
                    st=(proc/'stat').read_text().split(') ')[1].split()[0]
                    if st in ('T','t'): raise RuntimeError('Ablation dispatcher already paused; inspect ownership.')
                    meta=dict(pid=pid,start_ticks=identity(pid))
                    paused.append(meta)
                    save(OUT/'paused_ablation.json',paused)
                    os.kill(pid,signal.SIGSTOP)
                except (FileNotFoundError,ProcessLookupError): continue
            while True:
                ids=gpu_pids()
                status('waiting_for_gpu1',compute_pids=sorted(ids))
                if not ids:
                    time.sleep(10)
                    if not gpu_pids(): break
                time.sleep(20)
            for name,sha in hashes.items():
                if digest(ROOT/name)!=sha: raise RuntimeError(f'Source/input changed: {name}')
            inference=measured([JRM_PY,'-u','run_on_ours.py','--case','data/ours_cohort/p14.pt',
                '--out',str(OUT/'recon'),'--vol','224','224','224','--gamma','3.3e4','--prior_zflip',
                '--model_path',str(JRM/'weights/model_state_dict.pth'),'--update_schedule','paper','--seed','42'],JRM,'inference')
            for name,sha in hashes.items():
                if digest(ROOT/name)!=sha: raise RuntimeError(f'Source/input changed during inference: {name}')
            measured([FLOW_PY,'-u',str(ROOT/'scripts/score_jrm_released_pilot.py')],ROOT,'scoring')
            summary=json.loads((OUT/'comparison.json').read_text())
            summary['inference_process_minutes']=inference['elapsed_seconds']/60
            summary['timing_valid']=inference['isolated_gpu']
            save(OUT/'summary.json',summary)
            status('complete' if inference['isolated_gpu'] else 'complete_with_contended_timing',
                   process_minutes=inference['elapsed_seconds']/60,report=str(OUT/'report.md'))
        except BaseException as e:
            status('stopped_on_error',error=repr(e))
            raise
        finally:
            for meta in paused:
                try:
                    if identity(meta['pid'])==meta['start_ticks']:
                        os.kill(meta['pid'],signal.SIGCONT)
                        meta['resumed_unix']=time.time()
                except (FileNotFoundError,ProcessLookupError): pass
            if paused: save(OUT/'paused_ablation.json',paused)


if __name__=='__main__':
    def stop(signum,frame): raise SystemExit(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    main()
