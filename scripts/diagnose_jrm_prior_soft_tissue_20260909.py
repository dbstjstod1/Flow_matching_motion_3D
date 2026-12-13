"""Prior-only Gaussian denoising controls; never changes the reconstruction solver.

Uses CPU to leave ongoing GPU experiments undisturbed. Exact released model,
wavelet, normalization and image-space noise convention. These are x0 predictions
from forward-corrupted GT, not unconditional samples or traced JRM iterates.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'refs/jrm-adm'))
from src.physics.physics import Wavelet
from src.utils.creator_utils import create_model


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patients', type=int, nargs='+', default=[14])
    ap.add_argument('--times', type=int, nargs='+', default=[1, 11, 101])
    ap.add_argument('--shape', type=int, nargs=3, default=[224, 224, 224])
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default='data/jrm_prior_soft_tissue_20260909')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    weights = ROOT / 'refs/jrm-adm/weights/model_state_dict.pth'
    weight_sha = sha(weights)
    assert weight_sha == 'deb997208d37f805c21489e05b38f7ce3fee278c2dcdf0a65c359c448acc9ddc'
    model = create_model()
    model.to(torch.device('cpu'))
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval()
    wavelet = Wavelet()
    wavelet.dwt.device = 'cpu'
    wavelet.idwt.device = 'cpu'
    abar = torch.cumprod(1 - torch.linspace(.0001, .02, 1000), 0)
    manifest = {'arguments': vars(args), 'checkpoint_sha256': weight_sha,
                'script_sha256': sha(Path(__file__)), 'device': 'cpu',
                'purpose': 'Forward-corrupted clean GT -> single released x0 prediction; no projections, motion or data consistency.',
                'mu_water_gt': .02, 'HU_range': [-1000, 2000],
                'orientation': 'z flipped to superior-first before wavelet; restored after inference',
                'records': []}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    for patient in args.patients:
        case_path = ROOT / f'refs/jrm-adm/data/ours_cohort/p{patient:02d}.pt'
        case = torch.load(case_path, map_location='cpu', weights_only=False, mmap=True)
        gt_full = case['gt'].float()
        slices = tuple(slice((n-s)//2, (n-s)//2+s) for n, s in zip(gt_full.shape, args.shape))
        gt_hu = (gt_full[slices].clone() / .02 - 1) * 1000
        x = (gt_hu.clamp(-1000, 2000) + 1000) / 1500 - 1
        x = x[None, None].flip(2).contiguous()
        with torch.inference_mode():
            roundtrip = wavelet.transposed_transform(wavelet.transform(x))
            roundtrip_max_hu = float((roundtrip - x).abs().max() * 1500)
        torch.save({'gt_hu': gt_hu, 'global_slices': [(s.start, s.stop) for s in slices],
                    'wavelet_roundtrip_max_hu': roundtrip_max_hu}, out / f'p{patient:02d}_reference.pt')
        generator = torch.Generator().manual_seed(9014 + patient)
        noise = torch.randn(x.shape, generator=generator)
        for t in args.times:
            path = out / f'p{patient:02d}_t{t:03d}.pt'
            if path.exists():
                raise FileExistsError(path)
            tic = time.monotonic()
            with torch.inference_mode():
                noisy = abar[t].sqrt() * x + (1-abar[t]).sqrt() * noise
                pred_w = model(wavelet.transform(noisy), torch.tensor([t], dtype=torch.long))
                pred = wavelet.transposed_transform(pred_w).clamp(-1, 1)
                pred_hu = (pred.flip(2)[0, 0] + 1) * 1500 - 1000
                noisy_hu = (noisy.flip(2)[0, 0] / abar[t].sqrt() + 1) * 1500 - 1000
            record = {'patient': patient, 't': t, 'alpha_bar': float(abar[t]),
                      'equivalent_input_noise_sd_hu': float(1500 * ((1-abar[t])/abar[t]).sqrt()),
                      'wall_seconds': time.monotonic()-tic,
                      'wavelet_roundtrip_max_hu': roundtrip_max_hu}
            assert torch.isfinite(pred_hu).all()
            torch.save({'prediction_hu': pred_hu, 'noisy_debiased_hu': noisy_hu,
                        'record': record}, path)
            manifest['records'].append(record)
            (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
            print(json.dumps(record), flush=True)
    assert sha(weights) == weight_sha
    (out / 'complete.json').write_text(json.dumps({'state': 'complete', 'records': manifest['records']}, indent=2))


if __name__ == '__main__':
    main()
