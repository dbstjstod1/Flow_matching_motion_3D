"""Isolate clinical denoiser behavior on a known normal-FDK noise experiment."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from clinical.comparators import jrm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    device = jrm.device_guard('cuda:0')
    torch.manual_seed(731)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    entry = torch.load(args.cache, map_location='cpu', weights_only=False)
    mu = entry['mu'].to(device)
    mask = entry['mask'].to(device).bool()
    clean = jrm.mu_to_prior(mu, zflip=False)
    model = jrm.create_model(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model.eval().requires_grad_(False)
    wt = jrm.wavelet(device)
    abar = torch.cumprod(1-torch.linspace(1e-4, .02, 1000, device=device), 0)
    rows = []
    panels = [('Normal FDK', mu.cpu().numpy())]
    started = time.time()
    with torch.no_grad():
        for step in [1, 51, 201, 501, 901]:
            t = torch.tensor([step], device=device)
            noisy = abar[t].sqrt().reshape(1,1,1,1,1)*clean + (1-abar[t]).sqrt().reshape(1,1,1,1,1)*torch.randn_like(clean)
            with torch.autocast('cuda', dtype=torch.float16):
                predicted_w = model(wt.transform(noisy), t).float()
            predicted = wt.transposed_transform(predicted_w).clamp(-1,1)
            pred_mu = jrm.prior_to_mu(predicted, zflip=False)
            baseline = jrm.prior_to_mu(noisy, zflip=False)
            rows.append(dict(t=step, denoised_mse_roi=float((pred_mu[mask]-mu[mask].clamp(0,jrm.MU_MAX)).square().mean()),
                             noisy_mse_roi=float((baseline[mask]-mu[mask].clamp(0,jrm.MU_MAX)).square().mean()),
                             denoised_outside_mu_mean=float(pred_mu[~mask].mean()),
                             denoised_outside_mu_max=float(pred_mu[~mask].max())))
            arr=pred_mu.cpu().numpy(); np.save(out/f'denoised_t{step}.npy',arr)
            panels.append((f'Denoised t={step}',arr))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,len(panels),figsize=(3*len(panels),6))
    for col,(title,arr) in enumerate(panels):
        for row,img in enumerate([arr[164],arr[:,:,128]]):
            axes[row,col].imshow(img,cmap='gray',vmin=0,vmax=.06,interpolation='nearest')
            axes[row,col].axis('off')
        axes[0,col].set_title(title)
    fig.tight_layout();fig.savefig(out/'normal_denoising.png',dpi=130);plt.close(fig)
    report=dict(status='completed',purpose='Known-noise normal-FDK denoising diagnostic; not clinical accuracy evaluation',
                case_id=entry['case_id'],checkpoint=args.checkpoint,checkpoint_sha256=jrm.file_hash(args.checkpoint),
                cache=args.cache,rows=rows,elapsed_s=time.time()-started)
    jrm.atomic_json(out/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
