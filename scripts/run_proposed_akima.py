"""Run the paper's adopted geometry-bridge/Akima configuration for one test patient.

Example: python scripts/run_proposed_akima.py --patient 0 --gpu 1 --out /path/to/new/p00
Existing main results are already available; this entry point does not rerun them automatically.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--patient',type=int,required=True,choices=range(30))
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--print-command',action='store_true')
    a=p.parse_args()
    source=ROOT/f'data/motion_scheme_ablation_20260908/jobs/test/akima_gd_lr1000/p{a.patient:02d}/job.json'
    job=json.loads(source.read_text());assert job['returncode']==0
    command=list(job['command']);command[command.index('--out')+1]=str(a.out.resolve())
    if a.print_command:
        print('CUDA_VISIBLE_DEVICES='+str(a.gpu)+' '+shlex.join(command));return
    assert not a.out.exists() or not any(a.out.iterdir()), 'Choose an empty output directory.'
    subprocess.run(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8'),check=True)

if __name__=='__main__':main()
