"""Re-render only the proposed p00/p16 panels from completed Akima results."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fig_paper_arxiv import load_world, score_and_align

OUT = ROOT / "docs/arxiv/codex_review/arxiv_by_codex/akima_revision_20260909"
DATA = ROOT / "data/motion_scheme_ablation_20260908/jobs/test/akima_gd_lr1000"

def main():
    torch.set_num_threads(4)
    for tag in ['p00', 'p16']:
        dest = OUT / (tag + '_panels.npz')
        if dest.exists():
            assert (OUT / (tag + '_panels.json')).exists()
            continue
        w = load_world(tag, 'cuda')
        path = DATA / tag / 'result.pt'
        r = torch.load(path, map_location='cuda', weights_only=False)
        assert torch.equal(r['theta_true'], w['theta_true'])
        arrays = {}; labels = {}
        for arm, key, score in [('fdk','x_final','final'), ('final','x_t','final_xt')]:
            v, label = score_and_align(r[key], w, r[score])
            arrays[arm+'_axial'] = v[128]
            arrays[arm+'_coronal'] = v[:,128][::-1]
            labels[arm] = label
        arrays['gt_axial'] = w['gt3'][128].cpu().numpy()
        arrays['gt_coronal'] = w['gt3'][:,128].cpu().numpy()[::-1]
        np.savez_compressed(dest, **arrays)
        (OUT / (tag + '_panels.json')).write_text(json.dumps(dict(patient=tag, axial_z=128,coronal_y=128,
            labels=labels, result_path=str(path.relative_to(ROOT)), result_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+'\n')
        print(tag, labels, flush=True)
        del r,w
        torch.cuda.empty_cache()

if __name__ == '__main__': main()
