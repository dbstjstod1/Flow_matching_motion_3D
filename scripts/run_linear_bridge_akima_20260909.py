"""Complete the matched image-linear/Akima bridge ablation on idle GPU 0 only.

Reuse every successful case. Preserve incomplete/failed cases for inspection.
Only the prior checkpoint differs from each completed geometry/Akima command.
"""
from concurrent.futures import ThreadPoolExecutor
import datetime
import fcntl
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import run_motion_ablation as common

OUT = ROOT/'data/linbridge_akima_test30_20260909'
GEO = ROOT/'data/motion_scheme_ablation_20260908/jobs/test/akima_gd_lr1000'
LINEAR = ROOT/'logs/fm3d_linbridge/ckpt_iter500000.pth'
PY = '/home/mirlab/anaconda3/envs/flow_matching/bin/python'
mutex = threading.Lock()
halt = threading.Event()
active = {}
completed = []

def state(kind, **extra):
    with mutex:
        common.save(OUT/'status.json', dict(state=kind, updated=datetime.datetime.now().astimezone().isoformat(),
            coordinator_pid=os.getpid(), completed_patients=sorted(completed), n=len(completed),
            active=dict(active), allowed_gpus=[0], **extra))

def check(manifest):
    for name,value in manifest['source_sha256'].items():
        if common.digest(ROOT/name) != value: raise RuntimeError('Frozen source changed: '+name)

def score(i,path):
    import torch
    r=torch.load(path/'result.pt',map_location='cpu',weights_only=False,mmap=True)
    ref=torch.load(GEO/f'p{i:02d}'/'result.pt',map_location='cpu',weights_only=False,mmap=True)
    assert torch.equal(r['theta_true'],ref['theta_true'])
    assert len(r['theta_hist'])==50 and torch.equal(r['theta'],r['theta_hist'][-1])
    common.metrics(path)

def worker(gpu,jobs,manifest):
    try:
        while not halt.is_set():
            try:i=jobs.get_nowait()
            except queue.Empty:return
            path=OUT/f'p{i:02d}';record=path/'job.json';command=manifest['commands'][str(i)]
            if record.exists():
                old=json.loads(record.read_text())
                assert old['command']==command
                if old.get('returncode')==0 and (path/'result.pt').exists():
                    score(i,path)
                    with mutex: completed.append(i)
                    state('running');continue
                raise RuntimeError('Incomplete prior attempt preserved: '+str(path))
            while not halt.is_set():
                if not common.gpu_processes(gpu):
                    if halt.wait(8):return
                    if not common.gpu_processes(gpu):break
                if halt.wait(15):return
            if halt.is_set():return
            check(manifest)
            path.mkdir(parents=True,exist_ok=True)
            info=dict(command=command,patient=i,gpu=gpu,start_unix=time.time())
            extra=set()
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
            with (path/'run.log').open('w') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                info['pid']=child.pid;common.save(record,info)
                with mutex:active[str(gpu)]=dict(patient=i,pid=child.pid)
                state('running')
                while child.poll() is None:
                    if halt.wait(2):
                        child.terminate()
                        try:child.wait(timeout=30)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        break
                    extra.update(common.gpu_processes(gpu)-{child.pid})
                info.update(returncode=child.returncode,end_unix=time.time(),elapsed_seconds=time.time()-info['start_unix'],
                    isolated_gpu=not extra,concurrent_compute_pids=sorted(extra))
                common.save(record,info)
            with mutex:active.pop(str(gpu),None)
            if child.returncode:raise RuntimeError('Failed case '+str(path))
            check(manifest);score(i,path)
            with mutex:completed.append(i)
            state('running')
    except BaseException:
        import traceback
        traceback.print_exc()
        halt.set();raise

def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=json.loads((ROOT/'data/motion_scheme_ablation_20260908/manifest.json').read_text())
        sources=dict(old['source_sha256']);sources[str(Path(__file__).relative_to(ROOT))]=common.digest(Path(__file__))
        commands={}
        for i in range(30):
            j=json.loads((GEO/f'p{i:02d}'/'job.json').read_text());assert j['returncode']==0
            cmd=list(j['command']);cmd[cmd.index('--ckpt')+1]=str(LINEAR);cmd[cmd.index('--out')+1]=str(OUT/f'p{i:02d}')
            commands[str(i)]=cmd
        manifest=dict(source_sha256=sources,linear_checkpoint_sha256=common.digest(LINEAR),
            geometry_checkpoint_sha256=common.digest(common.CKPT),commands=commands,
            contrast='Only the prior checkpoint changes relative to matched geometry-bridge Akima+GD cases.',
            patients=list(range(30)),gpus=[0])
        mp=OUT/'manifest.json'
        if mp.exists():assert json.loads(mp.read_text())==manifest
        else:common.save(mp,manifest)
        check(manifest)
        import torch
        torch.set_num_threads(4)
        jobs=queue.Queue()
        for i in range(30):jobs.put(i)
        state('running')
        with ThreadPoolExecutor(max_workers=1) as pool:
            futures=[pool.submit(worker,gpu,jobs,manifest) for gpu in [0]]
            for f in futures:f.result()
        assert sorted(completed)==list(range(30))
        assert common.digest(LINEAR)==manifest['linear_checkpoint_sha256']
        check(manifest);state('complete')

if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:halt.set())
    try:main()
    except BaseException as e:
        state('stopped_on_error',error=repr(e));raise
