"""CPU diagnostic figures and descriptive metrics, independent of paper metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion
import torch

ROOT = Path(__file__).resolve().parents[1]


def measure(v, gt, mask):
    # Smooth both identically to reduce the contribution of acquisition/noise
    # texture. This is not an anatomical segmentation or a clinical metric.
    a, b = gaussian_filter(v, 1)[mask].astype(float), gaussian_filter(gt, 1)[mask].astype(float)
    ac, bc = a-a.mean(), b-b.mean()
    return {'rmse_hu': float(np.sqrt(np.mean((v[mask]-gt[mask])**2))),
            'bias_hu': float(np.mean(v[mask]-gt[mask])),
            'smoothed_std_hu': float(a.std()),
            'smoothed_contrast_slope_vs_gt': float(ac @ bc / (bc @ bc)),
            'smoothed_correlation_vs_gt': float(ac @ bc / np.sqrt((ac @ ac)*(bc @ bc))),
            'mask_voxels': int(mask.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/jrm_prior_soft_tissue_20260909')
    args = ap.parse_args()
    out = ROOT/args.data
    manifest = json.loads((out/'manifest.json').read_text())
    all_metrics = []
    for patient in manifest['arguments']['patients']:
        ref = torch.load(out/f'p{patient:02d}_reference.pt', map_location='cpu', weights_only=False)
        gt = ref['gt_hu'].numpy()
        offsets = np.array([s[0] for s in ref['global_slices']])
        z,y,x = np.ogrid[:gt.shape[0], :gt.shape[1], :gt.shape[2]]
        mask = (((z+offsets[0]-128)/32)**2 + ((y+offsets[1]-128)/45)**2 +
                ((x+offsets[2]-128)/45)**2 < 1) & (gt > -5) & (gt < 100)
        mask = binary_erosion(mask, iterations=2)
        arrays = [gt]
        titles = ['Ground truth']
        records = [{'method': 'GT', **measure(gt, gt, mask)}]
        for t in manifest['arguments']['times']:
            result = torch.load(out/f'p{patient:02d}_t{t:03d}.pt', map_location='cpu', weights_only=False)
            pred = result['prediction_hu'].numpy()
            if t == manifest['arguments']['times'][0]:
                arrays.append(result['noisy_debiased_hu'].numpy())
                titles.append(f"Noisy input, t={t}\nSD {result['record']['equivalent_input_noise_sd_hu']:.1f} HU")
            arrays.append(pred)
            titles.append(f"Prior x0, t={t}\nInput noise SD {result['record']['equivalent_input_noise_sd_hu']:.1f} HU")
            records.append({'method': f'prior_t{t}', **measure(pred, gt, mask)})
            records.append({'method': f'input_t{t}', **measure(result['noisy_debiased_hu'].numpy(), gt, mask)})
        fig, axes = plt.subplots(3, len(arrays), figsize=(3.5*len(arrays), 10))
        iz, iy = 128-offsets[:2]
        for col, (a,title) in enumerate(zip(arrays, titles)):
            axes[0,col].imshow(a[iz], cmap='gray', vmin=0, vmax=80, origin='lower')
            axes[0,col].set_title(title, fontsize=11)
            axes[1,col].imshow(a[:,iy,:], cmap='gray', vmin=0, vmax=80, origin='lower')
            axes[2,col].imshow(a[iz, 73-offsets[1]:183-offsets[1], 78-offsets[2]:178-offsets[2]],
                              cmap='gray', vmin=0, vmax=80, origin='lower', interpolation='nearest')
            for row in range(3): axes[row,col].axis('off')
        fig.suptitle(f'p{patient:02d}: released prior applied to motion-free CT + Gaussian noise\n'
                     'Matched slices; brain window [0, 80] HU; no motion optimization', fontsize=12)
        fig.tight_layout(rect=[0,0,1,.95])
        fig.savefig(out/f'p{patient:02d}_prior_only.png', dpi=180, bbox_inches='tight')
        fig.savefig(out/f'p{patient:02d}_prior_only.pdf', bbox_inches='tight')
        plt.close(fig)
        all_metrics.append({'patient': patient, 'records': records,
                            'mask': 'central ellipsoid in global voxel coordinates: center(128,128,128), radii(32,45,45); GT -5..100 HU; erosion 2 voxels',
                            'smoothing_sigma_mm': 1,
                            'caveat': 'Descriptive spatial contrast; not gray/white segmentation, no diagnostic interpretation. Denoising also removes genuine noise.'})
    (out/'metrics.json').write_text(json.dumps(all_metrics, indent=2))
    print(json.dumps(all_metrics, indent=2))


if __name__ == '__main__':
    main()
