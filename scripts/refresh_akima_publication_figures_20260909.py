"""Refresh the adopted Akima figures from saved results and reviewed slice exports."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ACTIVE=ROOT/'docs/arxiv/codex_review/arxiv_by_codex'
WORK=ACTIVE/'akima_revision_20260909'
PY='/home/mirlab/anaconda3/envs/flow_matching/bin/python'

def main():
    complete = (WORK/'integration_receipt.json').exists()
    assert complete or (WORK/'active_preview_receipt.json').exists(), 'Akima revision has not been adopted.'
    subprocess.run([PY,str(ROOT/'scripts/prepare_akima_results_20260909.py')],cwd=ROOT,check=True)
    # This interpreter provides PyMuPDF; use it for lossless panel replacement.
    subprocess.run([sys.executable,str(ROOT/'scripts/render_akima_panels_20260909.py')],cwd=ROOT,check=True)
    sys.path.insert(0,str(ROOT/'scripts'))
    import finalize_akima_manuscript_20260909 as finalizer
    if complete:
        finalizer.bridge()
    subprocess.run([PY,str(ACTIVE/'fig_method_by_codex.py'),'--outdir',str(ACTIVE)],cwd=ROOT,check=True)
    names = ['fig_ours_qual','fig4_bench','fig3_quant','fig_motion']
    if complete:
        names.append('fig_bridge_convergence')
    for name in names:
        for ext in ['pdf','png']:shutil.copy2(WORK/'stage'/f'{name}.{ext}',ACTIVE/f'{name}.{ext}')

if __name__=='__main__':main()
