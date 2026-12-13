"""Audit all main Akima results and regenerate quantitative/pose figures on CPU."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from plot_method_convergence_20260909 import metric
from fm3d.geometry_3d import ConeBeam3DConfig,build_conebeam_orbit
from fm3d.rigid_motion import _project_points,apply_rigid_motion,rigid_motion_matrices,sphere_points,zero_centre_gauge,reprojection_error
import fig_motion_arxiv as motion_figure

OUT=ROOT/'docs/arxiv/codex_review/arxiv_by_codex/akima_revision_20260909'
GEO=ROOT/'data/motion_scheme_ablation_20260908/jobs/test/akima_gd_lr1000'
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def stat(v):
    v=np.asarray(v);return dict(mean=float(v.mean()),sd=float(v.std(ddof=0)))

def main():
    torch.set_num_threads(4)
    stage=OUT/'stage'
    ref_path=Path('/tmp/claude-1000/-home-mirlab-Desktop-Flow-matching-motion-3D/0937fa35-43bc-41b0-b04f-f146d2fefdb1/scratchpad/decomp30.json')
    cold={r['tag']:{'psnr':r['cold_p'],'ssim':r['cold_s']} for r in json.loads(ref_path.read_text())}
    (OUT/'uncorrected_reference.json').write_text(json.dumps(cold,indent=2)+'\n')
    roi={r['tag']:r for r in json.loads((ROOT/'data/roi_body_metrics.json').read_text())}
    jrm={r['tag']:r for r in json.loads((ROOT/'data/jrm_native_test30/scores.json').read_text())}
    P=build_conebeam_orbit(ConeBeam3DConfig.thies(n_views=360),device='cpu',dtype=torch.float64)
    pts=sphere_points(device='cpu',dtype=torch.float64)
    rows=[]; curves=[]; provenance={}
    for i in range(30):
        tag=f'p{i:02d}';p=GEO/tag/'result.pt';r=load(p);old=load(ROOT/'data/fm3d_test30_databridge'/tag/'result.pt')
        af=load(ROOT/'data/bench_thies_test30'/tag/'result.pt')
        assert torch.equal(r['theta_true'],old['theta_true']) and torch.equal(r['theta_true'],af['theta_true'])
        tt=r['theta_true'].double();th=zero_centre_gauge(r['theta'].double())
        assert r['theta_hist'].shape==(50,360,6) and torch.equal(r['theta_hist'][-1],r['theta'])
        uv=_project_points(apply_rigid_motion(P,rigid_motion_matrices(tt)),pts)
        curve=[metric(torch.zeros_like(tt),uv,P,pts,True)]+[metric(t,uv,P,pts,True) for t in r['theta_hist']]
        assert abs(curve[-1]-reprojection_error(th,tt,P)['rpe_mm'])<1e-12
        errors=(th-tt).abs().mean(0).numpy();errors[3:]=np.degrees(errors[3:])
        af_th=zero_centre_gauge(af['theta_hat'].double());ae=(af_th-tt).abs().mean(0).numpy();ae[3:]=np.degrees(ae[3:])
        row=dict(patient=tag,psnr=r['final_xt']['psnr_aligned'],ssim=r['final_xt']['ssim_aligned'],
             fdk_psnr=r['final']['psnr_aligned'],fdk_ssim=r['final']['ssim_aligned'],rpe=curve[-1],mae=errors.tolist(),
             static_psnr=r['sfdk_vs_gt']['psnr_aligned'],static_ssim=r['sfdk_vs_gt']['ssim_aligned'],cold=cold[tag],
             af_psnr=roi[tag]['thies']['psnr_meas'],af_ssim=roi[tag]['thies']['ssim_meas'],af_mae=ae.tolist(),
             af_rpe=metric(af_th,uv,P,pts,False),jrm=jrm[tag])
        rows.append(row);curves.append(curve)
        provenance[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    summary={k:stat([r[k] for r in rows]) for k in ['psnr','ssim','fdk_psnr','fdk_ssim','rpe','static_psnr','static_ssim','af_psnr','af_ssim']}
    summary['mae']=np.mean([r['mae'] for r in rows],axis=0).tolist()
    wins={}
    for name,ours,theirs in [('jrm_psnr','psnr','out_psnr'),('jrm_ssim','ssim','out_ssim'),('jrm_fdk_psnr','fdk_psnr','fdk_psnr')]:
        d=np.array([r[ours]-r['jrm'][theirs] for r in rows]);wins[name]=dict(wins=int((d>0).sum()),delta=float(d.mean()))
    for name,a,b,direction in [('af_psnr','psnr','af_psnr',1),('af_ssim','ssim','af_ssim',1),('af_fdk_psnr','fdk_psnr','af_psnr',1),('af_fdk_ssim','fdk_ssim','af_ssim',1),('af_rpe','rpe','af_rpe',-1)]:
        d=np.array([r[a]-r[b] for r in rows]);wins[name]=dict(wins=int((direction*d>0).sum()),delta=float(d.mean()))
    jobs=[json.loads((GEO/f'p{i:02d}'/'job.json').read_text()) for i in range(30)]
    times=[j['elapsed_seconds']/60 for j in jobs if j['isolated_gpu']]
    report=dict(rows=rows,summary=summary,comparisons=wins,source_sha256=provenance,
        runtime=dict(n=len(times),**stat(times),scope='Complete process; isolated GPU records only'),
        uncorrected_source=str(ref_path),uncorrected_source_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        cold_psnr=stat([r['cold']['psnr'] for r in rows]),cold_ssim=stat([r['cold']['ssim'] for r in rows]))
    (OUT/'main_results.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'geometry_rpe.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['patient','completed_updates','rpe_mm'])
        for row,curve in zip(rows,curves):
            for k,value in enumerate(curve):w.writerow([row['patient'],k,value])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.5,2.8),gridspec_kw={'wspace':.3})
    c=np.array([r['cold']['ssim'] for r in rows]);v=np.array([r['ssim'] for r in rows]);ref=np.array([r['static_ssim'] for r in rows]);order=np.argsort(c);xx=np.arange(30)
    for k in xx:ax.plot([k,k],[c[order][k],v[order][k]],color='#d8d8d4',lw=.6)
    ax.plot(xx,v[order],'o',ms=3,color='#eb6834',label=f'Proposed, final iterate   {v.mean():.3f}')
    ax.plot(xx,ref[order],'_',ms=6,color='#1baf7a',label=f'Motion-free FDK (reference)   {ref.mean():.3f}')
    ax.plot(xx,c[order],'o',ms=3,color='#2a78d6',label=f'Uncorrected FDK   {c.mean():.3f}')
    ax.set(xlabel='Patient (sorted by uncorrected SSIM)',ylabel='SSIM vs. ground truth',ylim=(.4,1.03),xticks=[])
    ax.set_title('(a)  Per-patient SSIM',loc='left',fontsize=8)
    C=np.array(curves);t=np.arange(51)/50
    for cv in C:bx.plot(t,cv,color='#eb6834',lw=.5,alpha=.22)
    bx.plot(t,C.mean(0),color='#eb6834',lw=1.8,label='Proposed (cohort mean)')
    bx.axhline(C[:,0].mean(),color='#2a78d6',lw=1.2,ls='--',label='Uncorrected')
    bx.set(xlabel='Flow time t',ylabel='RPE (mm)',yscale='log',ylim=(min(.08,float(C.min())*.9),9),xlim=(0,1))
    bx.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([.1,.2,.5,1,2,5]));bx.yaxis.set_minor_locator(matplotlib.ticker.NullLocator());bx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_:f'{v:g}'))
    bx.set_title('(b)  RPE over flow time',loc='left',fontsize=8)
    for a in [ax,bx]:
        a.grid(axis='y',color='#ececea',lw=.5);a.legend(loc='upper left',bbox_to_anchor=(-.03,-.27),frameon=False,fontsize=6.2)
    fig.subplots_adjust(bottom=.32,top=.88,left=.08,right=.99)
    for ext in ['pdf','png']:fig.savefig(stage/f'fig3_quant.{ext}',dpi=400,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
    motion_figure.ARMS=[(n,str(GEO) if n=='Proposed' else path,key,col) for n,path,key,col in motion_figure.ARMS]
    motion_figure.figure('p14',str(stage))
    print(json.dumps(dict(summary=summary,comparisons=wins,runtime=report['runtime']),indent=2))

if __name__=='__main__':main()
