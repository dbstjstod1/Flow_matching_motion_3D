"""Export display slices from existing p00 baselines; no motion inference/training.

Uses the original figure's 200-iteration rigid alignment and central slices.
Run on an available GPU with the flow_matching environment.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fig_paper_arxiv import build_case, load_world


def main():
    out = ROOT / "docs/arxiv/codex_review/arxiv_by_codex/figure5_matched_20260909"
    out.mkdir(exist_ok=True)
    assert not (out / "p00_baseline_slices.npz").exists(), "Reuse the existing export."
    torch.set_num_threads(4)
    w = load_world("p00", "cuda")
    sources = [ROOT / "data/bench_thies_test30/p00/result.pt",
               ROOT / "refs/jrm-adm/data/recon_ours_v2/p00_result.pt",
               ROOT / "data/fm3d_test30_databridge/p00/result.pt"]
    for source in sources:
        r = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
        assert torch.allclose(r["theta_true"].cpu(), w["theta_true"].cpu(), atol=1e-5, rtol=0)
    arrays = {"gt_axial": w["gt3"][128].cpu().numpy(),
              "gt_coronal": w["gt3"][:, 128].cpu().numpy()[::-1]}
    labels = {}
    for key, title, src in [("autofocus", "Learned autofocus", "data/bench_thies_test30"),
                             ("jrm", "JRM-ADM", "jrm")]:
        _, vol, label = build_case("p00", w, [(title, src)], "cuda")[0]
        assert vol.shape == (256, 256, 256)
        arrays[key + "_axial"] = vol[128]
        arrays[key + "_coronal"] = vol[:, 128][::-1]
        labels[key] = label
        print(key, label, flush=True)
    np.savez_compressed(out / "p00_baseline_slices.npz", **arrays)
    audit = dict(patient="p00", seed=1000, axial_z=128, coronal_y=128,
                 alignment="200-step masked rigid alignment to the same ground truth",
                 labels=labels, window_level_hu=40, window_width_hu=420,
                 source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sources},
                 note="Existing baseline reconstructions only; no new correction or training.")
    (out / "panel_export.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
