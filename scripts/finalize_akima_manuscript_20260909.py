"""Publish the complete Akima manuscript only after its matched bridge test30 finishes.

--preview builds a visibly marked working PDF/Word with bridge results omitted.
--watch validates the completed bridge and publishes all manuscript assets together.
Inputs and the active manuscript are pinned before starting the completion worker.
"""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from xml.etree import ElementTree
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
ACTIVE=ROOT/'docs/arxiv/codex_review/arxiv_by_codex'
WORK=ACTIVE/'akima_revision_20260909'
STAGE=WORK/'stage'
DATA=ROOT/'data/linbridge_akima_test30_20260909'
GEO=ROOT/'data/motion_scheme_ablation_20260908/jobs/test/akima_gd_lr1000'
PY='/home/mirlab/anaconda3/envs/flow_matching/bin/python'
ASSETS=['fig1_method','fig_ours_qual','fig3_quant','fig4_bench','fig_motion','fig_bridge_convergence']
OUTPUTS=['main_by_codex.tex','main_by_codex.pdf','main_by_codex.docx','main_by_codex_raw.docx',
         '_by_codex_docx.tex','main_by_codex.log','make_docx_by_codex.py','proof/main_by_codex.pdf',
         'fig_method_by_codex.py','fig1_method.svg','refresh_result_figure_labels.py',
         'runtime_scope_audit.json']+[f'{name}.{ext}' for name in ASSETS for ext in ['pdf','png']]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def state(value,**extra):save(WORK/'status.json',dict(state=value,pid=os.getpid(),updated=datetime.datetime.now().astimezone().isoformat(),**extra))
def pins(config):
    for name,digest in config['active_sha256'].items():assert sha(ACTIVE/name)==digest,'Active manuscript changed: '+name
    for name,digest in config['input_sha256'].items():assert sha(ROOT/name)==digest,'Reviewed input changed: '+name

def bridge():
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from fm3d.geometry_3d import ConeBeam3DConfig,build_conebeam_orbit
    from fm3d.rigid_motion import sphere_points,_project_points,apply_rigid_motion,rigid_motion_matrices
    from plot_method_convergence_20260909 import metric
    torch.set_num_threads(4)
    manifest=read(DATA/'manifest.json')
    assert read(DATA/'status.json')['state']=='complete'
    for path,digest in manifest['source_sha256'].items():assert sha(ROOT/path)==digest
    assert sha(ROOT/'logs/fm3d_linbridge/ckpt_iter500000.pth')==manifest['linear_checkpoint_sha256']
    P=build_conebeam_orbit(ConeBeam3DConfig.thies(n_views=360),device='cpu',dtype=torch.float64)
    pts=sphere_points(device='cpu',dtype=torch.float64)
    curves={'Geometry bridge':[],'Image-linear bridge':[]};values={k:[] for k in curves};sources={}
    for i in range(30):
        tag=f'p{i:02d}';geo=torch.load(GEO/tag/'result.pt',map_location='cpu',weights_only=False,mmap=True)
        job=read(DATA/tag/'job.json');assert job['returncode']==0 and job['command']==manifest['commands'][str(i)]
        prior_cmd=list(read(GEO/tag/'job.json')['command']);prior_cmd[prior_cmd.index('--ckpt')+1]=str(ROOT/'logs/fm3d_linbridge/ckpt_iter500000.pth');prior_cmd[prior_cmd.index('--out')+1]=str(DATA/tag)
        assert prior_cmd==job['command']
        for name,folder in [('Geometry bridge',GEO),('Image-linear bridge',DATA)]:
            p=folder/tag/'result.pt';r=geo if folder==GEO else torch.load(p,map_location='cpu',weights_only=False,mmap=True)
            meta=torch.load(folder/tag/'snaps/meta.pt',map_location='cpu',weights_only=False)['args']
            assert meta['estimator']=='akima_gd' and meta['lr']==1000 and meta['per']==200 and meta['n_steps']==50
            assert torch.equal(r['theta_true'],geo['theta_true']) and r['theta_hist'].shape==(50,360,6)
            assert torch.equal(r['theta'],r['theta_hist'][-1]) and torch.isfinite(r['x_t']).all()
            tt=r['theta_true'].double();uv=_project_points(apply_rigid_motion(P,rigid_motion_matrices(tt)),pts)
            cv=[metric(torch.zeros_like(tt),uv,P,pts,True)]+[metric(th,uv,P,pts,True) for th in r['theta_hist']]
            m=read(folder/tag/'metrics.json')
            assert abs(cv[-1]-m['rpe_mm'])<1e-10
            assert m['psnr']==r['final_xt']['psnr_aligned'] and m['ssim']==r['final_xt']['ssim_aligned']
            curves[name].append(cv);values[name].append([m['psnr'],m['ssim'],cv[-1]])
            sources[str(p.relative_to(ROOT))]=sha(p)
    stats={name:dict(mean=np.mean(v,axis=0).tolist(),sd=np.std(v,axis=0,ddof=0).tolist()) for name,v in values.items()}
    means={name:np.mean(v,axis=0) for name,v in curves.items()}
    crossing={name:(int(np.flatnonzero(v<=.5)[0]) if np.any(v<=.5) else None) for name,v in means.items()}
    with (WORK/'bridge_rpe.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['bridge','patient','completed_updates','rpe_mm'])
        for name,C in curves.items():
            for i,cv in enumerate(C):
                for k,v in enumerate(cv):w.writerow([name,f'p{i:02d}',k,v])
    report=dict(n=30,statistics=stats,crossing_0_5_mm=crossing,source_sha256=sources,
                late_stage_mean_rpe={name:float(cv[30:].mean()) for name,cv in means.items()},
                control='Both bridges use the same Akima+GD motion estimator, settings, patients and motion draws.')
    save(WORK/'bridge_results.json',report)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6,3.4));steps=np.arange(51)
    for name,color in [('Geometry bridge','#2468A0'),('Image-linear bridge','#D48232')]:
        mean=means[name];sd=np.std(curves[name],axis=0,ddof=0)
        ax.plot(steps,mean,label=name,color=color,lw=1.8)
        ax.fill_between(steps,np.maximum(mean-sd,.01),mean+sd,color=color,alpha=.14,linewidth=0)
    ax.set(xlabel='Completed outer correction steps',ylabel='RPE (mm)',xlim=(0,50),ylim=(.1,9),yscale='log')
    ax.set_xticks(np.arange(0,51,10));ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([.1,.2,.5,1,2,5]));ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator());ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_:f'{v:g}'))
    ax.grid(axis='y',color='#E7E7E7',linewidth=.55);ax.legend(loc='upper right',frameon=False);fig.tight_layout(pad=.7)
    for ext in ['pdf','png']:fig.savefig(STAGE/f'fig_bridge_convergence.{ext}',dpi=260)
    plt.close(fig)
    g,l=stats['Geometry bridge']['mean'],stats['Image-linear bridge']['mean']
    first=(rf'The image-linear bridge achieved {l[0]:.2f}\,dB PSNR, {l[1]:.3f} SSIM and '
           rf'{l[2]:.2f}\,mm RPE, compared with {g[0]:.2f}\,dB, {g[1]:.3f} and {g[2]:.2f}\,mm '
           r'for the geometry bridge (Table~\ref{tab:bridge}). Both priors use the same '
           r'Akima-spline motion estimator and inference settings.')
    table=[]
    for name in ['Image-linear bridge','Geometry bridge']:
        row=[]
        for j,precision in enumerate([2,3,2]):
            v=stats[name]['mean'][j];sd=stats[name]['sd'][j]
            cell=f'{v:.{precision}f} $\\pm$ {sd:.{precision}f}'
            best=(max if j<2 else min)(round(stats[k]['mean'][j],precision) for k in stats)
            if round(v,precision)==best:cell=r'\textbf{'+cell+'}'
            row.append(cell)
        table.append(name+' & '+' & '.join(row)+r' \\')
    text=r'''\begin{table}[H]
\centering
\caption{Effect of the training bridge on the same 30 test patients. The network,
Akima-spline motion estimator and inference settings are identical. Values are
mean $\pm$ standard deviation. Bold values denote column optima at the reported precision.}
\label{tab:bridge}
\begin{tabular}{lccc}
\toprule
Training bridge & PSNR (dB) & SSIM & RPE (mm) \\
\midrule
'''+ '\n'.join(table)+r'''
\bottomrule
\end{tabular}
\end{table}

Figure~\ref{fig:bridge-convergence} tracks motion estimation within the same
50-update inference loop. '''
    if all(v is not None for v in crossing.values()):
        text+=rf'The cohort-mean RPE first reached 0.5\,mm or below after {crossing["Geometry bridge"]} updates with the geometry bridge and {crossing["Image-linear bridge"]} with the image-linear bridge.'
    text+=r'''

\begin{figure}[H]
\centering
\includegraphics[width=0.76\textwidth]{fig_bridge_convergence.pdf}
\caption{Motion-estimation trajectories for the bridge ablation on the same
30 patients with identical Akima-spline motion estimation and inference settings.
Lines show cohort-mean RPE after zero-mean gauge normalization; shading indicates
one standard deviation across patients. The vertical axis is logarithmic. Update
zero denotes the initial zero-motion estimate; each subsequent update is one
complete prior, pose-fitting and image-refinement cycle.}
\label{fig:bridge-convergence}
\end{figure}

The geometry bridge traces the image changes induced by progressively reducing
motion in the acquisition geometry, providing physically grounded intermediate
states and velocity targets that voxel-wise interpolation between the same
endpoints does not encode. This supervision aligns the learned image updates
with the motion-reduction task performed during inference. '''
    if g[2]<l[2] and means['Geometry bridge'][30:].mean()<means['Image-linear bridge'][30:].mean():
        text+=r'''The lower RPE in the
later stages of Fig.~\ref{fig:bridge-convergence} supports the interpretation that
this alignment helps the flow-matching prior guide image refinement toward the
subtle corrections needed for more accurate pose estimation as residual motion
decreases.'''
    else:
        text+=r'''The paired endpoint and trajectory comparisons assess the effect of
this supervision within the same correction loop; they do not directly measure
the direction of individual learned image updates.'''
    return first+'\n\n'+text+'\n'

def build(section,preview=False):
    source=(WORK/'main_template.tex').read_text();assert source.count('@@BRIDGE_SECTION@@')==1
    source=source.replace('@@BRIDGE_SECTION@@',section)
    if preview:source=source.replace(r'\maketitle',r'\maketitle'+'\n'+r'\noindent\textit{Working revision: the matched image-linear/Akima evaluation is ongoing; its results are not yet included.}\par')
    (STAGE/'main_by_codex.tex').write_text(source)
    builder=(WORK/'make_docx_template.py').read_text()
    if preview:
        builder=builder.replace('"tab:motion-schemes": "5"','"tab:motion-schemes": "4"')
        builder=builder.replace('"tab:cost": "6"','"tab:cost": "5"')
    (STAGE/'make_docx_by_codex.py').write_text(builder)
    commands=[['/home/mirlab/anaconda3/envs/texbuild/bin/tectonic','main_by_codex.tex','--keep-logs'],
              [PY,'make_docx_by_codex.py'],
              ['libreoffice','-env:UserInstallation=file:///tmp/lo_akima_final_'+str(os.getpid()),'--headless','--convert-to','pdf','--outdir','proof','main_by_codex.docx']]
    with (WORK/('preview_build.log' if preview else 'final_build.log')).open('w') as log:
        for command in commands:subprocess.run(command,cwd=STAGE,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    log=(STAGE/'main_by_codex.log').read_text()
    assert 'Overfull' not in log and 'undefined' not in log.lower()
    assert '@@' not in source and 'hash' not in source.lower()
    assert source.count(r'\label{tab:motion-schemes}')==1
    assert len(re.findall(r'\\bibitem\{',source))==14
    counts=(6,5) if preview else (7,6)
    assert len(re.findall(r'\\begin\{figure\}',source))==counts[0]
    assert len(re.findall(r'\\begin\{table\}',source))==counts[1]
    with zipfile.ZipFile(STAGE/'main_by_codex.docx') as z:
        xml=ElementTree.fromstring(z.read('word/document.xml'))
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        assert len(xml.findall('.//w:tbl',ns))==counts[1]+1
        assert len(xml.findall('.//w:drawing',ns))==counts[0]
    for path in [STAGE/'main_by_codex.pdf',STAGE/'proof/main_by_codex.pdf']:
        text=subprocess.check_output(['pdftotext',str(path),'-'],text=True)
        assert '37.12' in text and 'Akima' in text and 'Hash MLP' not in text
        assert 'same two patients and slices' in text

def finish(config):
    pins(config)
    for path,digest in read(WORK/'main_results.json')['source_sha256'].items():
        assert sha(ROOT/path)==digest, 'Prepared main result changed: '+path
    section=bridge();build(section);pins(config)
    for name in OUTPUTS:assert (STAGE/name).exists(),name
    # Keep the preceding complete manuscript and all old result assets in before/.
    promoted=[]
    try:
        for name in OUTPUTS:
            dest=ACTIVE/name
            assert sha(dest)==config['active_sha256'][name], 'Concurrent edit before publication: '+name
            tmp=dest.with_name('.akima_'+dest.name);shutil.copy2(STAGE/name,tmp);os.replace(tmp,dest)
            promoted.append(name)
    except BaseException:
        for name in reversed(promoted):
            dest=ACTIVE/name
            if sha(dest)==sha(STAGE/name):shutil.copy2(WORK/'before'/name,dest)
        raise
    receipt=dict(completed=datetime.datetime.now().astimezone().isoformat(),paired_bridge_patients=30,
        published_sha256={name:sha(ACTIVE/name) for name in OUTPUTS},bridge_audit_sha256=sha(WORK/'bridge_results.json'),
        main_audit_sha256=sha(WORK/'main_results.json'),config_sha256=sha(WORK/'integration_config.json'))
    save(WORK/'integration_receipt.json',receipt)
    with (ACTIVE/'revision_notes.md').open('a') as f:f.write('\n\n2026-09-09: At the author\'s request, adopted 30-node Akima+GD as the proposed motion estimator and retained the author-requested two-scheme Akima/B-spline ablation. Reused the completed geometry/Akima test30; completed a matched image-linear/Akima test30 with only the prior checkpoint changed. Updated abstract, contributions, Methods, algorithm, Tables 1–6, Figures 2–7, Results, runtime and Discussion/Conclusion. Figure 3/5 retain identical p00/p16 patients and slices. Runtime is 9.1 minutes from 29 isolated records. Removed the two now-unused hash/neural-calibration references. Preserved all prior experiments and manuscript versions in akima_revision_20260909/before/. Corrected inherited uncorrected PSNR/RPE and autofocus PSNR SD rounding/conventions to cohort SD (0.92 dB, 0.64 mm, 1.09 dB). Audits, commands, result provenance and the final publication receipt are in akima_revision_20260909/.\n')
    state('completed',receipt=str(WORK/'integration_receipt.json'),paired_n=30)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preview',action='store_true');ap.add_argument('--watch',action='store_true');args=ap.parse_args()
    if args.preview:
        build(r'The matched image-linear bridge evaluation using Akima-spline motion estimation is in progress. Its results and convergence figure will be inserted after all 30 patients finish.',preview=True)
        print('Working preview built at',STAGE/'main_by_codex.pdf');return
    assert args.watch
    config=read(WORK/'integration_config.json')
    with (WORK/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (WORK/'integration_receipt.json').exists():
            r=read(WORK/'integration_receipt.json');assert all(sha(ACTIVE/n)==v for n,v in r['published_sha256'].items());return
        while True:
            pins(config);s=read(DATA/'status.json')
            if s['state']=='complete':finish(config);return
            if s['state']=='stopped_on_error':raise RuntimeError('Matched bridge evaluation failed: '+str(s))
            state('waiting_for_matched_bridge',completed_patients=s.get('n',0),required_patients=30,preview=str(STAGE/'main_by_codex.pdf'))
            time.sleep(30)

if __name__=='__main__':
    try:main()
    except BaseException as e:state('stopped_on_error',error=repr(e));raise
