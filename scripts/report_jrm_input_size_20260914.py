"""Aggregate matched size/crop controls and draw identical physical-coordinate views."""
from pathlib import Path
import csv
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/jrm_input_size_control_20260914'
OLD = ROOT / 'data/jrm_finetuned_300k_test30_20260911/diagnostics/soft_tissue/prior_only'
SHAPES = ['160x192x192', '192x192x192', '224x224x224', '256x256x256', '160x192x192_training_crop']
LABELS = ['160×192×192\ncenter crop', '192³\ncenter crop', '224³\ncurrent size', '256³\nfull input', '160×192×192\ntraining crop']
KEYS = ['contrast_retention', 'known_signal_gain', 'response_positive_rms_radius_mm',
        'gradient_retention', 'rmse_hu', 'bias_hu']


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def main():
    assert json.loads((OUT/'complete.json').read_text())['state'] == 'complete'
    assert json.loads((OUT/'training_crop/complete.json').read_text())['state'] == 'complete'
    records = json.loads((OUT/'metrics.json').read_text()) + json.loads((OUT/'training_crop/metrics.json').read_text())
    assert len(records) == 90
    summary = []
    for shape in SHAPES:
        for method in ['released', 'finetuned']:
            rows = [r for r in records if r['shape']==shape and r['method']==method]
            assert len(rows) == 9
            values = {key: {str(p): float(np.mean([r[key] for r in rows if r['patient']==p]))
                           for p in [0,14,16]} for key in KEYS}
            for key, patients in values.items():
                summary.append(dict(shape=shape,method=method,metric=key,n_patients=3,
                    mean=float(np.mean(list(patients.values()))),
                    patient_sample_sd=float(np.std(list(patients.values()),ddof=1)),
                    patient_means=patients))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (OUT/'combined_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in records))))
        writer.writeheader();writer.writerows(records)

    def get(shape,method,key):
        return next(r for r in summary if r['shape']==shape and r['method']==method and r['metric']==key)

    fig,axes=plt.subplots(1,3,figsize=(15,4.6))
    for ax,key,title,factor,baseline in zip(axes,KEYS[:3],
        ['GT-defined soft-tissue contrast','Known +10 HU signal response','Positive response RMS radius'],
        [100,100,1],[100,100,5.180556767255329]):
        for method,color,offset in [('released','#888888',-.06),('finetuned','#1565c0',.06)]:
            values=[get(s,method,key) for s in SHAPES]
            ax.errorbar(np.arange(5)+offset,[r['mean']*factor for r in values],
                yerr=[r['patient_sample_sd']*factor for r in values],marker='o',capsize=3,color=color,label=method)
        ax.axhline(baseline,color='black',linestyle=':',lw=1,label='GT / ideal response')
        ax.set_xticks(range(5),LABELS,fontsize=8)
        ax.set_title(title,fontsize=10)
        ax.set_ylabel('Retention (%)' if factor==100 else 'Radius (mm)')
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Same 3 patients × 3 noise seeds; fixed physical ROI; t=1, 1 mm voxels\nMean ± patient sample SD after averaging seeds',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'size_control_summary.{ext}',dpi=180)
    plt.close(fig)

    crop_manifest=json.loads((OUT/'training_crop/manifest.json').read_text())
    for method in ['released','finetuned']:
        fig,axes=plt.subplots(3,6,figsize=(15,8))
        for row,patient in enumerate([0,14,16]):
            gt=(load(ROOT/f'refs/jrm-adm/data/ours_cohort/p{patient:02d}.pt')['gt'].float().numpy()/.02-1)*1000
            arrays=[gt[128,74:182,74:182]]
            for shape in SHAPES:
                if shape.endswith('training_crop'):
                    path=OUT/f'training_crop/p{patient:02d}_s0_{method}.pt'
                    origin=crop_manifest['crop_origins'][f'p{patient:02d}']
                else:
                    dims=tuple(map(int,shape.split('x')))
                    origin=[(256-s)//2 for s in dims]
                    if shape in ['160x192x192','224x224x224']:
                        path=OLD/f'p{patient:02d}_{shape}_s0_t001_{method}.pt'
                    else:path=OUT/f'p{patient:02d}_{shape}_s0_{method}.pt'
                pred=load(path)['prediction_hu'].numpy()
                z,y,x=origin
                view=pred[128-z,74-y:182-y,74-x:182-x]
                assert view.shape==(108,108)
                arrays.append(view)
            for col,view in enumerate(arrays):
                ax=axes[row,col]
                ax.imshow(view,cmap='gray',vmin=0,vmax=80,origin='lower',interpolation='nearest')
                ax.set_xticks([]);ax.set_yticks([])
                if row==0:ax.set_title((['GT']+LABELS)[col],fontsize=10)
                if col==0:ax.set_ylabel(f'p{patient:02d}',fontsize=11)
        fig.suptitle(f'{method} x0: identical global z=128, y/x=74:182; [0,80] HU; seed replicate 0',fontsize=12)
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(OUT/f'{method}_matched_axial.{ext}',dpi=180)
        plt.close(fig)

    lines=['# JRM-ADM x0 input-size and crop control — 2026-09-14','',
        'Input size/context changes the fine-tuned x0 prediction substantially, but restoring both the training shape and crop policy does not eliminate weak-signal attenuation or response broadening. This diagnostic does not establish what fraction of final reconstruction blur is caused by size.','',
        '## Matched protocol','',
        '- Fixed test patients p00/p14/p16, three paired noise seeds each, released and final 300k EMA weights. Patients, not seeds, are the unit of aggregation.',
        '- All volumes remain on the same 1 mm grid. Four center crops: 160×192×192, 192³, 224³, 256³. No interpolation, spatial tiling, or resampling.',
        '- An additional 160×192×192 control executes the exact training-export crop_origin function (vertex-anchored z, bone-COM x/y). All conditions use superior-first z at the model input.',
        '- Identical global-coordinate Gaussian noise, t=1 (zero-based schedule index; equivalent noise SD 22.248 HU), normalization, model settings, and fixed ROI [88:168,74:182,74:182]. The ROI CT values and physical signal center are asserted equal.',
        '- Contrast uses GT-defined low/high percentile groups after 1 mm Gaussian smoothing; these are descriptive intensity groups, not segmented white/gray matter.',
        '- Signal is +10 HU Gaussian, sigma=3 mm; perturbed and baseline calls share noise. Gain is the projection of their output difference onto the known input signal inside radius 12 mm. 100% is ideal; this is a local response metric, not a percentage of all anatomical detail.',
        '- Response width is positive-response RMS radius within the 12 mm support; input radius 5.181 mm. With strongly attenuated responses, interpret width alongside gain.',
        '- fp32; wavelet round-trip error <0.01 HU. Frozen weights and source hashes are recorded in manifests. 36 pre-existing rows reused, 108 new model forwards, 90 total result rows.',
        '- New short probes ran on shared GPU0 with a 25% per-process memory cap. Main GPU1 cohort was left running. No timing comparison is made.','',
        '## Results','',
        'Values are patient means after averaging the three seeds. Summary JSON also contains per-patient values and sample SD.','',
        '| Input / crop | Weights | Contrast retention (%) | Signal gain (%) | Response radius (mm) |',
        '|---|---|---:|---:|---:|']
    for shape in SHAPES:
        for method in ['released','finetuned']:
            v=[get(shape,method,key)['mean'] for key in KEYS[:3]]
            lines.append(f'| {shape} | {method} | {100*v[0]:.2f} | {100*v[1]:.2f} | {v[2]:.3f} |')
    lines += ['', '![Quantitative comparison](size_control_summary.png)','',
        '![Fine-tuned predictions at identical physical positions](finetuned_matched_axial.png)','',
        '![Released predictions at identical physical positions](released_matched_axial.png)','',
        '## Interpretation and limits','',
        'Changing the input shape/FOV while preserving the measured physical region changes the prediction. Thus applying the trained prior to a larger context is a real sensitivity, rather than simply a display magnification effect. Shape and surrounding anatomy/air/boundaries vary together here; this is not an isolation of tensor size alone.',
        'The native-size and exact-export-crop conditions still strongly attenuate a known weak signal and broaden its positive response. Therefore size/crop mismatch is insufficient as the sole explanation of the observed x0 blur. The residual cause (learned prior response, data-domain effects, etc.) is not isolated by this experiment.',
        'The code uses spatial GroupNorm, so changing the amount of anatomy/background can change normalization statistics; boundary/context and downsampling phase can also change. These are candidate mechanisms, not mechanisms proven by an intervention.',
        'This is a motion-free forward-noised GT, single-call x0 diagnostic at t=1, on three fixed patients. It is not a rerun of the iterative reconstruction with data consistency, nor a full-cohort size comparison. It cannot prove an optimum inference size, justify test-set hyperparameter tuning, or directly quantify a final PSNR change.',
        'The current main JRM reconstruction uses a 224³ prior input and pads the result to 256³ for common scoring. The 256³ condition above is a new direct prior-input control; it should not be confused with that scoring padding.','',
        '## Artifacts','',
        '- `manifest.json`, `metrics.json`, `complete.json`: four-size experiment and reused-source hashes.',
        '- `training_crop/manifest.json`, `training_crop/metrics.json`, `training_crop/complete.json`: exact export-crop control.',
        '- `summary.json`, `combined_metrics.csv`: aggregate and all 90 paired records.',
        '- PNG/PDF figures and raw prediction/signal-response `.pt` files are retained.',
        '- Scripts: `scripts/probe_jrm_input_size_20260914.py`, `scripts/probe_jrm_training_crop_20260914.py`, `scripts/report_jrm_input_size_20260914.py`.','']
    report='\n'.join(lines)
    (OUT/'report.md').write_text(report)
    docs=ROOT/'docs/experiments/jrm_input_size_control_20260914.md'
    for name in ['size_control_summary.png','finetuned_matched_axial.png','released_matched_axial.png']:
        report=report.replace(f']({name})',f'](../../data/jrm_input_size_control_20260914/{name})')
    docs.write_text(report)
    print('\n'.join(lines[lines.index('| Input / crop | Weights | Contrast retention (%) | Signal gain (%) | Response radius (mm) |'):][:12]))


if __name__=='__main__':main()
