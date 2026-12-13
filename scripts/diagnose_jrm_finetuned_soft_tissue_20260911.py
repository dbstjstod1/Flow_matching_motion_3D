"""Paired denoising/known-signal probes and actual prior/proximal trajectory summaries."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'refs/jrm-adm')]
from queue_jrm_finetuned_paper_20260911 import digest, save

TIMES = (1, 11, 101)
ILLUSTRATED = (0, 14, 16)
SEEDS = (0, 1, 2)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def roi(gt):
    center = np.array(gt.shape) // 2
    block = tuple(slice(int(c-r), int(c+r)) for c, r in zip(center, (40, 54, 54)))
    g = gt[block].astype(np.float32)
    z, y, x = np.ogrid[:g.shape[0], :g.shape[1], :g.shape[2]]
    ellipsoid = ((z-40)/32)**2 + ((y-54)/45)**2 + ((x-54)/45)**2 < 1
    mask = binary_erosion(ellipsoid & (g > -5) & (g < 100), iterations=2)
    if mask.sum() < 1000:
        raise RuntimeError('Insufficient GT-defined central soft-tissue voxels')
    smooth = gaussian_filter(g, 1)
    # Fixed percentile ranks accommodate patient-to-patient CT intensity shifts.
    # The grouping uses GT only and is never selected from model predictions.
    q20, q40, q60, q80 = np.quantile(smooth[mask], [.2, .4, .6, .8])
    low = mask & (smooth >= q20) & (smooth < q40)
    high = mask & (smooth >= q60) & (smooth < q80)
    if min(low.sum(), high.sum()) < 100:
        raise RuntimeError('Insufficient voxels in GT percentile contrast groups')
    return dict(block=block, gt=g, smooth_gt=smooth, mask=mask, low=low, high=high)


def measure(volume, context):
    v = np.asarray(volume[context['block']], dtype=np.float32)
    gt, mask = context['gt'], context['mask']
    a = gaussian_filter(v, 1)
    ac = a[mask].astype(float); bc = context['smooth_gt'][mask].astype(float)
    ac -= ac.mean(); bc -= bc.mean()
    slope = float(ac @ bc / (bc @ bc)) if bc @ bc > 1e-12 else None
    contrast = float(a[context['high']].mean() - a[context['low']].mean())
    contrast_gt = float(context['smooth_gt'][context['high']].mean() - context['smooth_gt'][context['low']].mean())
    gradient = sum(d*d for d in np.gradient(a))
    gradient_gt = sum(d*d for d in np.gradient(context['smooth_gt']))
    grad = float(np.sqrt(gradient[mask].mean()))
    grad_gt = float(np.sqrt(gradient_gt[mask].mean()))
    return dict(rmse_hu=float(np.sqrt(((v[mask]-gt[mask])**2).mean())),
                bias_hu=float((v[mask]-gt[mask]).mean()),
                smoothed_contrast_slope_vs_gt=slope, contrast_hu=contrast,
                contrast_retention=contrast/contrast_gt, smoothed_gradient_rms=grad,
                gradient_retention=grad/grad_gt if grad_gt > 1e-12 else None,
                smoothed_std_hu=float(a[mask].std()), mask_voxels=int(mask.sum()))


def signal_probe(gt, context):
    # Known low-contrast signal, independent of the unknown CT acquisition noise.
    local_center = np.array(np.unravel_index(distance_transform_edt(context['mask']).argmax(), context['mask'].shape))
    center = local_center + np.array([s.start for s in context['block']])
    coords = np.ogrid[tuple(slice(0, n) for n in gt.shape)]
    radius2 = sum((axis-c)**2 for axis, c in zip(coords, center))
    signal = (10*np.exp(-radius2/(2*3.**2))).astype(np.float32)
    return signal, radius2, center.tolist()


def response_metrics(response, signal, radius2):
    mask = radius2 <= 12**2
    a, b = response[mask].astype(float), signal[mask].astype(float)
    positive = np.maximum(a, 0)
    return dict(known_signal_gain=float(a @ b/(b @ b)),
                response_rmse_hu=float(np.sqrt(np.mean((a-b)**2))),
                response_positive_rms_radius_mm=float(np.sqrt(positive @ radius2[mask]/positive.sum())) if positive.sum() > 1e-12 else None,
                target_rms_radius_mm=float(np.sqrt(b @ radius2[mask]/b.sum())),
                peak_response_hu=float(a.max()), target_peak_hu=float(b.max()))


def panel(path, arrays, titles, patient, t, shape):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(arrays), figsize=(3*len(arrays), 6))
    for j, (v, title) in enumerate(zip(arrays, titles)):
        axes[0, j].imshow(v[v.shape[0]//2], cmap='gray', vmin=0, vmax=80, origin='lower')
        axes[1, j].imshow(v[:, v.shape[1]//2], cmap='gray', vmin=0, vmax=80, origin='lower')
        axes[0, j].set_title(title, fontsize=9)
        for ax in axes[:, j]:
            ax.axis('off')
    fig.suptitle(f'p{patient:02d}, t={t}, shape={shape}: fixed [0, 80] HU window')
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(path.with_suffix('.'+ext), dpi=180)
    plt.close(fig)


def summarize(out, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    grouped = []
    for shape in sorted(set(r['shape'] for r in records)):
        for t in TIMES:
            for method in ['input', 'released', 'finetuned']:
                selected = [r for r in records if r['shape']==shape and r['t']==t and r['method']==method]
                if not selected:
                    continue
                # First average noise replicates within a patient; patients are the unit of analysis.
                for key in ['contrast_retention', 'smoothed_contrast_slope_vs_gt', 'gradient_retention', 'rmse_hu',
                            'known_signal_gain', 'response_positive_rms_radius_mm', 'target_rms_radius_mm']:
                    valid = [r for r in selected if r.get(key) is not None]
                    if not valid:
                        continue
                    values = [np.mean([r[key] for r in valid if r['patient']==p]) for p in sorted(set(r['patient'] for r in valid))]
                    grouped.append(dict(shape=shape, t=t, method=method, metric=key, n_patients=len(values),
                                        mean=float(np.mean(values)), patient_sd=float(np.std(values))))
    save(out/'metrics.json', records)
    save(out/'summary.json', grouped)
    with (out/'metrics.csv').open('w') as f:
        keys = sorted(set(k for row in records for k in row))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(records)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key in zip(axes, ['contrast_retention', 'gradient_retention']):
        for method in ['input', 'released', 'finetuned']:
            rows = [r for r in grouped if r['shape']=='224x224x224' and r['method']==method and r['metric']==key]
            ax.errorbar([r['t'] for r in rows], [r['mean'] for r in rows], yerr=[r['patient_sd'] for r in rows],
                        marker='o', capsize=3, label=method)
        ax.axhline(1, color='gray', linestyle='--', lw=1)
        ax.set(xlabel='Diffusion timestep', ylabel=key.replace('_', ' '), xscale='symlog')
        ax.legend()
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(out/f'contrast_retention.{ext}',dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key in zip(axes, ['known_signal_gain', 'response_positive_rms_radius_mm']):
        for method in ['released', 'finetuned']:
            rows = [r for r in grouped if r['shape']=='224x224x224' and r['method']==method and r['metric']==key]
            ax.errorbar([r['t'] for r in rows], [r['mean'] for r in rows], yerr=[r['patient_sd'] for r in rows],
                        marker='o', capsize=3, label=method)
        if key == 'known_signal_gain':
            ax.axhline(1, color='gray', linestyle='--', lw=1)
        else:
            target = next(r['mean'] for r in grouped if r['metric']=='target_rms_radius_mm')
            ax.axhline(target, color='gray', linestyle='--', lw=1, label='Known signal')
        ax.set(xlabel='Diffusion timestep', ylabel=key.replace('_', ' '), xscale='symlog')
        ax.legend()
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(out/f'known_signal_response.{ext}',dpi=220)
    plt.close(fig)
    lines = ['# Paired prior-only soft-tissue diagnostic', '',
        'Released and final 300k fine-tuned x0 predictors receive exactly the same GT and Gaussian noise.',
        '30 fixed test patients × 3 noise seeds × t=1/11/101, on 224³ at 1 mm. '
        'A shape control uses 160×192×192 on p00/p14/p16 with matched global-coordinate noise.', '',
        'Masks and intensity groups are defined from GT before inference. Groups are the 20–40th and 60–80th percentiles of 1-mm-smoothed GT within the mask; these are not gray/white-matter segmentation.',
        'Smoothing sigma is 1 mm. Contrast retention <1 denotes attenuation of the predefined GT-group mean difference; '
        'gradient retention also changes when noise is removed and is not sufficient evidence of blur on its own.',
        'The paired +10 HU Gaussian signal (sigma=3 mm) has known amplitude and spatial extent. '
        'Its output difference uses identical noise, so known-signal gain and response width distinguish signal attenuation from simple noise removal.',
        'Patient means average the three noise replicates first. These descriptive diagnostics do not select a checkpoint or tune test-set hyperparameters.', '',
        'Raw predictions and known-signal responses are retained for fixed p00/p14/p16; all-patient metrics and seeds are recorded.',
        'Actual reconstruction prior/proximal traces are generated separately during the scheduled cohort.', '',
        '![Contrast and gradient retention](contrast_retention.png)', '',
        '![Known weak-signal response](known_signal_response.png)', '',
        'No conclusion about blur is predetermined. Inspect contrast, known-signal response and matched images jointly.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def probe(run):
    from src.physics.physics import Wavelet
    from src.utils.creator_utils import create_model
    out=run/'diagnostics/soft_tissue/prior_only'; out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        raise RuntimeError('Prior diagnostic already has results; preserve them.')
    expected='deb997208d37f805c21489e05b38f7ce3fee278c2dcdf0a65c359c448acc9ddc'
    weights={'released':run/'diagnostics/soft_tissue/released_model_state_dict.pth',
             'finetuned':run/'weights/model_state_dict.pth'}
    assert digest(weights['released'])==expected
    assert digest(weights['finetuned'])==json.loads((run/'weights/provenance.json').read_text())['ema_sha256']
    models={}
    for name,path in weights.items():
        model=create_model(); model.to(torch.device('cuda')); model.eval()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        models[name]=model
    wavelet=Wavelet(); abar=torch.cumprod(1-torch.linspace(.0001,.02,1000,device='cuda'),0)
    manifest=dict(patients=list(range(30)),times=TIMES,replicates=SEEDS,
        seed_rule='170000 + 100*patient + replicate',weights={k:dict(path=str(v),sha256=digest(v)) for k,v in weights.items()},
        input='Forward-corrupted clean image; prediction of x0, not an unconditional sample.',
        grids=['224x224x224','160x192x192 (p00/p14/p16 only)'],voxel_mm=1.,illustrated_patients=ILLUSTRATED,
        known_signal='10 HU Gaussian, sigma 3 mm, GT-only center; identical noise in baseline and perturbed calls',
        checkpoint_selection='Final 300k fixed before test evaluation; no diagnostic-driven tuning.')
    save(out/'manifest.json',manifest); records=[]
    for patient in range(30):
        casepath=ROOT/f'refs/jrm-adm/data/ours_cohort/p{patient:02d}.pt'
        parent_manifest=json.loads((run/'manifest.json').read_text())
        expected_case=parent_manifest['cases'][f'p{patient:02d}'][str(casepath.resolve())]
        assert digest(casepath)==expected_case
        case=load(casepath)
        gt_full=(case['gt'].float().numpy()/.02-1)*1000
        for shape in [(224,224,224)]+([(160,192,192)] if patient in ILLUSTRATED else []):
            shape_key='x'.join(map(str,shape))
            crop=tuple(slice((n-s)//2,(n-s)//2+s) for n,s in zip(gt_full.shape,shape))
            gt=gt_full[crop].copy(); context=roi(gt)
            x=torch.from_numpy((np.clip(gt,-1000,2000)+1000)/1500-1)[None,None].cuda().flip(2).contiguous()
            with torch.inference_mode():
                roundtrip_error=float((wavelet.transposed_transform(wavelet.transform(x))-x).abs().max()*1500)
            assert roundtrip_error < .01
            signal,radius2,center=signal_probe(gt,context)
            delta=torch.from_numpy(signal/1500)[None,None].cuda().flip(2).contiguous()
            for rep in SEEDS:
                seed=170000+100*patient+rep
                generator=torch.Generator(device='cpu').manual_seed(seed)
                noise=torch.randn(tuple(gt_full.shape),generator=generator)[crop][None,None].cuda().flip(2).contiguous()
                for t in TIMES:
                    start=time.monotonic()
                    with torch.inference_mode():
                        a=abar[t]; noisy=a.sqrt()*x+(1-a).sqrt()*noise
                        input_hu=((noisy/a.sqrt()).flip(2)[0,0]+1).mul(1500).sub(1000).cpu().numpy()
                        meta=dict(patient=patient,shape=shape_key,replicate=rep,seed=seed,t=t,
                                  equivalent_noise_sd_hu=float(1500*((1-a)/a).sqrt()),
                                  wavelet_roundtrip_max_hu=roundtrip_error)
                        records.append(dict(**meta,method='input',**measure(input_hu,context)))
                        illustrated=[]
                        for name,model in models.items():
                            tw=torch.tensor([t],device='cuda',dtype=torch.long)
                            pred=wavelet.transposed_transform(model(wavelet.transform(noisy),tw)).clamp(-1,1)
                            pred_hu=(pred.flip(2)[0,0]+1).mul(1500).sub(1000).cpu().numpy()
                            row=dict(**meta,method=name,**measure(pred_hu,context))
                            plus=wavelet.transposed_transform(model(wavelet.transform(noisy+a.sqrt()*delta),tw)).clamp(-1,1)
                            response=((plus-pred).flip(2)[0,0]*1500).cpu().numpy()
                            row.update(response_metrics(response,signal,radius2)); records.append(row)
                            if patient in ILLUSTRATED:
                                file=out/f'p{patient:02d}_{shape_key}_s{rep}_t{t:03d}_{name}.pt'
                                torch.save(dict(prediction_hu=torch.from_numpy(pred_hu.copy()),
                                                signal_response_hu=torch.from_numpy(response.copy()),
                                                signal_center_voxels=center,record=row),file)
                                if rep==0:
                                    illustrated.append(pred_hu.copy())
                        if patient in ILLUSTRATED and rep==0:
                            panel(out/f'p{patient:02d}_{shape_key}_t{t:03d}',[gt,input_hu]+illustrated,
                                  ['GT','Matched noisy input','Released x0','Fine-tuned x0'],patient,t,shape_key)
                    save(out/'progress.json',dict(patient=patient,shape=shape_key,replicate=rep,t=t,records=len(records),seconds=time.monotonic()-start))
                    print(json.dumps(dict(patient=patient,shape=shape_key,replicate=rep,t=t,records=len(records))),flush=True)
            if patient in ILLUSTRATED:
                torch.save(dict(gt_hu=torch.from_numpy(gt),signal_hu=torch.from_numpy(signal),
                                crop=[(s.start,s.stop) for s in crop]),out/f'p{patient:02d}_{shape_key}_reference.pt')
        save(out/'partial_metrics.json',records)
    summarize(out,records)
    save(out/'complete.json',dict(state='complete',patients=30,records=len(records),model_forwards=2*2*(30+3)*3*3))


def trace_report(run, patient):
    out=run/f'diagnostics/soft_tissue/trajectory/p{patient:02d}'
    paths=sorted(out.glob('step_*.pt'))
    assert len(paths)==8
    case=load(ROOT/f'refs/jrm-adm/data/ours_cohort/p{patient:02d}.pt')
    gt=(case['gt'][16:240,16:240,16:240].float().numpy()/.02-1)*1000
    context=roi(gt); records=[]
    for path in paths:
        r=load(path); arrays=[gt];titles=['GT (unaligned)']
        for key,label in [('previous_proximal_normalized','Previous DC image'),
                          ('prior_prediction_normalized','Current prior x0'),('proximal_normalized','Current DC image')]:
            if key.startswith('previous') and not r['previous_proximal_valid']:
                continue
            v=(r[key][0,0].numpy()+1)*1500-1000
            arrays.append(v);titles.append(label)
            records.append(dict(step=r['step'],t=r['diffusion_time'],stage=label,**measure(v,context)))
        panel(out/f'step_{r["step"]:03d}_comparison',arrays,titles,patient,r['diffusion_time'],'224x224x224')
    save(out/'metrics.json',records)
    (out/'README.md').write_text(
        '# Observed prior and data-consistency images\n\n'
        'Selected actual reconstruction states, recorded passively. Previous DC is the prior iteration\'s '
        'clipped image; current prior and current DC share the same sampling iteration. The transition '
        'and timestep change lie between previous DC and current prior.\n\n'
        'All images use the fixed measurement frame and a common [0,80] HU window. No additional alignment '
        'is applied. GT-based descriptive metrics are sensitive to residual motion/gauge mismatch here; '
        'use the motion-free paired probe to assess isolated denoising contrast preservation. '
        'These trajectory observations alone do not establish a causal performance loss.\n')
    save(out/'complete.json',dict(state='complete',saved_steps=8,patient=patient))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--trace-report',type=int)
    args=ap.parse_args();torch.set_num_threads(4)
    if args.trace_report is None:
        probe(args.run_dir.resolve())
    else:
        trace_report(args.run_dir.resolve(),args.trace_report)


if __name__=='__main__':main()
