"""CPU-only old/new JRM Wang comparison on fixed saved-image planes.

The optional normal-case screen checks a prespecified overlap-ring contrast,
not anatomical accuracy. The common nominal FDK is a reference for detecting
an induced artifact, never clinical ground truth. No registration/resampling.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

from clinical.data import load_case, close_case
from clinical.native_reference import native_filter_config
from clinical.tests.probe_jrm_halfbeam_arc import radial_summary


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_report(path):
    path = Path(path).resolve()
    report = json.loads(path.read_text())
    if report.get('status') != 'completed':
        raise ValueError(f'Comparison requires completed full inference: {path}')
    return path, report


def load_output(report_path, report, key):
    record = report['outputs'][key]
    path = report_path.parent/record['file']
    if path.resolve().parent != report_path.parent:
        raise ValueError('Output must remain inside its inference directory')
    observed = sha(path)
    if observed != record['sha256']:
        raise ValueError(f'Changed inference output: {path}')
    image = np.load(path, mmap_mode='r', allow_pickle=False)
    if image.shape != (256,256,256) or image.dtype != np.float32:
        raise ValueError('Expected matched float32 network256³ outputs')
    for start in range(0,256,8):
        if not np.isfinite(image[start:start+8]).all():
            raise ValueError('Nonfinite reconstruction')
    return image, {'path':str(path),'sha256':observed}


def baseline(case_id, manifest, explicit=None):
    is_normal = case_id in manifest['normal_ids']
    if explicit:
        path = Path(explicit).resolve()
    elif is_normal:
        path = Path(manifest['run_dir'])/'training/jrm/normal_fdk_cache'/f'{case_id}.pt'
    else:
        comparison = json.loads((ROOT/'data/clinical_comparators/20261109_normal8_gpu1/comparison/report.json').read_text())
        case = next(c for c in comparison['cases'] if c['case_id']==case_id)
        record = case['volumes']['uncorrected_fdk'];path=Path(record['path'])
        if sha(path) != record['sha256']:
            raise ValueError('NominalFDK differs from the frozen comparison report')
    if path.suffix == '.pt':
        entry = torch.load(path,map_location='cpu',weights_only=False)
        if entry['case_id'] != case_id:
            raise ValueError('Normal cache belongs to another acquisition')
        image = entry['mu'].detach().cpu().numpy()
    else:
        image = np.load(path,mmap_mode='r',allow_pickle=False)
    if image.shape != (256,256,256) or not np.isfinite(image).all():
        raise ValueError('Invalid common nominalFDK reference')
    return image, {'path':str(path),'sha256':sha(path),'role':'Common nominalFDK artifact reference, not clinical ground truth'},is_normal


def contrast(profile):
    return {key:profile['posterior'][key] for key in ('ring_peak_change_mu','boundary_jump_change_mu')}


def reduction_screen(scores, required, floor):
    checks=[]
    for stage in ('dc','prior'):
        old=abs(scores[f'old_{stage}']['ring_peak_change_mu'])
        new=abs(scores[f'new_{stage}']['ring_peak_change_mu'])
        limit=max(floor,(1-required)*old)
        checks.append({'stage':stage,'old_absolute_ring_contrast_mu':old,
                       'new_absolute_ring_contrast_mu':new,'limit_mu':limit,
                       'old_above_floor':old>floor,'passed':new<=limit})
    return {'passed':all(c['passed'] for c in checks),'required_fractional_reduction':required,
            'absolute_floor_mu':floor,'checks':checks,
            'interpretation':'Fixed normal-case artifact screen only; use alongside gross stability and visual review. Changed poses/anatomy can affect the descriptive contrast.'}


def validate_existing(output, request):
    """Reuse a completed comparison only with matching inputs/options/artifacts."""
    output=Path(output)
    result=json.loads((output/'report.json').read_text())
    if result.get('request')!=request:
        raise ValueError('Existing comparison has different inputs, options or reporter code')
    if result.get('status') not in ('passed','failed','comparison_completed'):
        raise ValueError('Existing comparison is not a finished result')
    for record in result['source_volumes'].values():
        if sha(record['path'])!=record['sha256']:
            raise ValueError('An existing comparison source changed')
    for name,expected in result['outputs'].items():
        path=(output/name).resolve()
        if path.parent!=output.resolve() or sha(path)!=expected:
            raise ValueError('An existing comparison figure changed')
    required=request['require_reduction']
    if required is not None:
        screen=reduction_screen(result['scores'],required,request['contrast_floor'])
        if screen!=result['normal_artifact_screen']:
            raise ValueError('Existing artifact-screen result is inconsistent')
        expected_status='passed' if screen['passed'] else 'failed'
    else:
        expected_status='comparison_completed'
    if result['status']!=expected_status:
        raise ValueError('Existing comparison status is inconsistent')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-report',required=True)
    parser.add_argument('--new-report',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--baseline',help='Optional common nominalFDK .npy or normal cache .pt')
    parser.add_argument('--axial-z',type=int,default=128)
    parser.add_argument('--coronal-y',type=int,default=128)
    parser.add_argument('--require-reduction',type=float,default=None)
    parser.add_argument('--contrast-floor',type=float,default=1e-5)
    args=parser.parse_args()
    if not 0<=args.axial_z<256 or not 0<=args.coronal_y<256:
        parser.error('Indices must be zero-based0–255')
    if args.require_reduction is not None and not 0<=args.require_reduction<=1:
        parser.error('Required reduction must lie in[0,1]')
    if not np.isfinite(args.contrast_floor) or args.contrast_floor<=0:
        parser.error('Contrast floor must be finite and positive')
    old_path,old=load_report(args.old_report);new_path,new=load_report(args.new_report)
    case_id=old['case_id']
    if new['case_id']!=case_id or old['prior_domain']!=new['prior_domain']:
        raise ValueError('Cases and physical network ROI contracts must match')
    if old['provenance']['checkpoint_sha256']!=new['provenance']['checkpoint_sha256']:
        raise ValueError('The learned-prior checkpoint changed')
    mode=new.get('data_weighting',new['provenance']['config'].get('data_weighting','uniform'))
    if mode!='wang':
        raise ValueError('The new run must explicitly report Wang weighting')
    manifest_path=Path(new['provenance']['config']['manifest'])
    manifest=json.loads(manifest_path.read_text())
    reference,reference_record,is_normal=baseline(case_id,manifest,args.baseline)
    if args.require_reduction is not None and not is_normal:
        raise ValueError('The optional reduction screen is restricted to normal validation cases')
    out=Path(args.output).resolve()
    request={'old_report':str(old_path),'old_report_sha256':sha(old_path),
             'new_report':str(new_path),'new_report_sha256':sha(new_path),
             'baseline':reference_record,'axial_z':args.axial_z,'coronal_y':args.coronal_y,
             'require_reduction':args.require_reduction,'contrast_floor':args.contrast_floor,
             'reporter_sha256':sha(__file__)}
    if (out/'report.json').exists():
        existing=validate_existing(out,request)
        print(json.dumps({'status':existing['status'],'report':str(out/'report.json'),
                          'reused_verified_result':True,'scores':existing['scores']}),flush=True)
        if existing['status']=='failed':
            raise SystemExit(2)
        return
    sample=load_case(manifest['package'],case_id)
    try:cfg=native_filter_config(sample['metadata'])
    finally:close_case(sample)
    spacing=float(new['prior_domain']['spacing_xyz_mm'][0])
    near=(.5-cfg.center_u)*cfg.du
    radius_mm=cfg.sod*abs(near)/np.hypot(cfg.sdd,near)
    radius_px=radius_mm/spacing
    images={'reference':reference};sources={'reference':reference_record}
    for prefix,path,report in [('old',old_path,old),('new',new_path,new)]:
        for stage,key in [('dc','dc_volume_mu'),('prior','volume_mu')]:
            images[prefix+'_'+stage],sources[prefix+'_'+stage]=load_output(path,report,key)
    profiles={key:radial_summary(image[args.axial_z],reference[args.axial_z],radius_px)
              for key,image in images.items() if key!='reference'}
    scores={key:contrast(profile) for key,profile in profiles.items()}
    screen=(reduction_screen(scores,args.require_reduction,args.contrast_floor)
            if args.require_reduction is not None else None)
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(out/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order=['reference','old_dc','new_dc','old_prior','new_prior']
    labels=['Nominal FDK','Uniform DC','Wang DC','Uniform prior','Wang prior']
    fig,axes=plt.subplots(2,5,figsize=(15,6.4),layout='constrained')
    plane_hashes={}
    for col,(key,label) in enumerate(zip(order,labels)):
        for row,(plane,index) in enumerate([('axial',args.axial_z),('coronal',args.coronal_y)]):
            value=images[key][index,:,:] if plane=='axial' else images[key][:,index,:]
            axes[row,col].imshow(value,cmap='gray',vmin=0,vmax=.06,interpolation='nearest',origin='upper')
            axes[row,col].set_title(f'{label}\n{plane}{index}',fontsize=9);axes[row,col].axis('off')
            plane_hashes[f'{key}_{plane}']=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    fig.suptitle(f'{case_id}: same fixed planes and window0–0.06; overlap radius{radius_mm:.2f}mm')
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for key,p in profiles.items():
        p=p['posterior'];x=np.asarray(p['radius_pixels'])*spacing;valid=np.asarray(p['count'])>0
        axes[0].plot(x[valid],np.asarray(p['mean_mu'])[valid],label=key)
        axes[1].plot(x[valid],np.asarray(p['change_from_reference_mu'])[valid],label=key)
    for ax in axes:
        ax.axvline(radius_mm,color='black',ls='--');ax.set_xlim(max(0,radius_mm-12),radius_mm+12)
        ax.set_xlabel('Radius from nominal grid center(mm)');ax.legend(fontsize=8)
    axes[0].set_ylabel('Posterior-sector mean attenuation')
    axes[1].set_ylabel('Difference from common nominalFDK')
    fig.savefig(out/'profiles.png',dpi=180);plt.close(fig)
    result={'schema':'clinical-jrm-wang-arc-comparison.v1','status':('passed' if screen['passed'] else 'failed') if screen else 'comparison_completed',
        'created_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'case_id':case_id,'normal_case':is_normal,
        'request':request,
        'old_report':{'path':str(old_path),'sha256':sha(old_path)},'new_report':{'path':str(new_path),'sha256':sha(new_path)},
        'new_data_weighting':mode,'learned_checkpoint_unchanged':True,'source_volumes':sources,
        'display':{'axial_z':args.axial_z,'coronal_y':args.coronal_y,'window_mu':[0,.06],'full_planes':True,'registration':'none'},
        'geometry':{'center_u':cfg.center_u,'du_mm':cfg.du,'near_detector_sample_mm':near,'sod_mm':cfg.sod,'sdd_mm':cfg.sdd,'spacing_mm':spacing,'predicted_overlap_radius_mm':float(radius_mm),'predicted_overlap_radius_pixels':float(radius_px)},
        'arc_metric':'Posterior sector y-cy>=abs(x-cx)/sqrt(3), centered at127.5px. Mean of image-minus-commonFDK on R±0.75px minus half the means on R−4:R−2 and R+2:R+4px. Fixed before new results; no case-specific fitting.',
        'scores':scores,'normal_artifact_screen':screen,'profiles':profiles,'plane_sha256':plane_hashes,
        'outputs':{name:sha(out/name) for name in ['comparison.png','profiles.png']},
        'limitations':['Descriptive artifact contrast; nominalFDK is not independent ground truth.','A lower ring score does not certify anatomical accuracy, absence of other artifacts, or comparator superiority.','Changed estimated poses can shift anatomy and ring location; review fixed full planes alongside this screen.','Use an optional normal screen together with the existing gross-stability gate, not as a stand-alone clinical quality gate.']}
    temporary=out/'report.json.tmp'
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temporary.replace(out/'report.json')
    print(json.dumps({'status':result['status'],'report':str(out/'report.json'),'scores':scores,'normal_artifact_screen':screen}),flush=True)
    if screen and not screen['passed']:
        raise SystemExit(2)


if __name__=='__main__':
    main()
