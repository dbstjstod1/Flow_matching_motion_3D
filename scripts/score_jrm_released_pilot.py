"""Score and visualize the p14 public-weight/paper-update diagnostic independently."""
from pathlib import Path
import json
import os
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / 'data/jrm_released_paper_p14_20260908'


def main():
    import score_jrm_native as scoring
    import fig_paper_arxiv as figures
    scoring.JRM = str(OUT / 'recon')
    result = torch.load(OUT / 'recon/p14_result.pt', map_location='cpu', weights_only=False)
    assert result['port_args']['update_schedule'] == 'paper'
    assert Path(result['model_path']).resolve() == (ROOT/'refs/jrm-adm/weights/model_state_dict.pth').resolve()
    assert torch.isfinite(result['x_est']).all() and torch.isfinite(result['thetas_est']).all()
    row = scoring.score_one(14, 'cuda')
    old = next(r for r in json.loads((ROOT/'data/jrm_native_test30/scores.json').read_text()) if r['tag']=='p14')
    comparison = dict(patient='p14', released_weights_paper_updates=row,
                      retrained_weights_released_updates=old,
                      delta_new_minus_old={k:row[k]-old[k] for k in
                          ['out_psnr','out_ssim','fdk_psnr','fdk_ssim','rpe_zc']},
                      note='Both checkpoint and update schedule change; this is not a single-factor ablation. Public-checkpoint training/test overlap is unknown. Scoring and figure time are recorded separately from inference.')
    (OUT/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    world = figures.load_world('p14', 'cuda')
    panels = []
    for title, path in [
        ('JRM-ADM\nRetrained / released updates',ROOT/'refs/jrm-adm/data/recon_ours_v2/p14_result.pt'),
        ('JRM-ADM\nPublic / paper updates',OUT/'recon/p14_result.pt')]:
        r = torch.load(path, map_location='cpu', weights_only=False)
        assert (r['theta_true'].cpu()-world['theta_true'].cpu()).abs().max()<1e-5
        v = scoring.pad_center(r['x_est'][0,0].float().cuda()*scoring.MU_RATIO)
        panels.append((title,*figures.score_and_align(v,world)))
    ours = torch.load(ROOT/'data/fm3d_test30_databridge/p14/result.pt',map_location='cpu',weights_only=False)
    panels.append(('Proposed',*figures.score_and_align(ours['x_t'].cuda(),world,ours['final_xt'])))
    panels.append(('Ground truth',world['gt3'].float().cpu().numpy(),None))
    figures.draw([panels],str(OUT/'p14_comparison'),panel_w=2.5)
    lines = ['# p14: public weights with paper update counts','',
             '| Setting | PSNR (dB) | SSIM | RPE (mm) | Sampler (min) |',
             '|---|---:|---:|---:|---:|']
    for name,r in [('Public weights / paper updates',row),('Retrained weights / released updates',old)]:
        lines.append(f"| {name} | {r['out_psnr']:.3f} | {r['out_ssim']:.4f} | {r['rpe_zc']:.4f} | {r['runtime_min']:.2f} |")
    lines += ['',comparison['note'],'','![Aligned axial and coronal comparison](p14_comparison.png)']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(comparison,indent=2),flush=True)


if __name__ == '__main__':
    main()
