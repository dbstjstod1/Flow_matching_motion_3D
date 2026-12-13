"""Diagnostic only: measured-data support mismatch at nominal, fixed geometry.

Compares the existing full-native FDK domain to a source-native FDK on the
larger physical grid used by the clinical solver. This changes neither stored
results nor JRM weights. The ROI row rule depends only on nominal geometry.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from clinical.comparators.common import load_case_context, save_json
from clinical.comparators.jrm import device_guard


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--case-id", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ext-z", type=int, default=92)
    p.add_argument("--ext-xy", type=int, default=32)
    args = p.parse_args()
    dev = device_guard(args.device)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    ctx = load_case_context(args.case_id, args.manifest, dev)
    try:
        op = ctx.op
        mask = ctx.projection_mask.float()
        base_pred = op.project(ctx.initial_mu)
        native_error = (base_pred-ctx.y).square()*mask
        row_count = mask.sum((0, 2)).clamp_min(1)
        native_rows = native_error.sum((0, 2))/row_count
        # Shallow copy is safe for this read-only reconstruction-grid diagnostic:
        # only shape changes, while source-native scanner geometry/filter stays fixed.
        ext = copy.copy(op)
        shape = op.volume_shape_zyx
        ext.volume_shape_zyx = (shape[0]+2*args.ext_z,
                               shape[1]+2*args.ext_xy, shape[2]+2*args.ext_xy)
        region = (slice(args.ext_z, args.ext_z+shape[0]),
                  slice(args.ext_xy, args.ext_xy+shape[1]),
                  slice(args.ext_xy, args.ext_xy+shape[2]))
        extended_mu = ext.fdk(ctx.y)
        central_error = float((extended_mu[region]-ctx.initial_mu).norm()/ctx.initial_mu.norm())
        extended_mu[region] = ctx.initial_mu
        ext_pred = ext.project(extended_mu)
        ext_error = (ext_pred-ctx.y).square()*mask
        ext_rows = ext_error.sum((0, 2))/row_count

        # Same nominal support fraction rule as the validated clinical estimator,
        # here on the original measured panel (no synthetic detector rows).
        viewed = op.project(ctx.roi.lift_delta(ctx.network_mask.float()))
        box = op.project(torch.ones_like(ctx.initial_mu))
        inside = (viewed/box.clamp_min(1e-6) >= .5) & (box > .5*op.spacing_xyz_mm[0]) & mask.bool()
        row_fraction = inside.float().sum((0,2))/row_count
        selected = torch.nonzero(row_fraction >= .5).flatten()
        if len(selected) == 0:
            raise RuntimeError("Nominal ROI-supported row band is empty")
        lo, hi = int(selected.min()), int(selected.max())+1
        band_count = mask[:,lo:hi].sum()
        def scale_diagnostic(prediction, rows):
            a, b, w = prediction[:,rows], ctx.y[:,rows], mask[:,rows]
            gain = (a*b*w).sum()/(a.square()*w).sum().clamp_min(1e-12)
            return {"gain":float(gain),
                    "mse_after_diagnostic_fit":float(((gain*a-b).square()*w).sum()/w.sum()),
                    "unscaled_mse":float(((a-b).square()*w).sum()/w.sum())}
        report = dict(status="completed", case_id=args.case_id,
            purpose="Fixed-geometry diagnostic; not a reconstruction-quality metric or final comparator",
            native_shape=list(shape), extended_shape=list(ext.volume_shape_zyx),
            spacing_xyz_mm=list(op.spacing_xyz_mm), nominal_pmat_unchanged=True,
            source_native_center_relative_error=central_error,
            nominal_fdk_mse_all=float(native_error.sum()/mask.sum()),
            extended_fdk_mse_all=float(ext_error.sum()/mask.sum()),
            nominal_fdk_mse_roi_rows=float(native_error[:,lo:hi].sum()/band_count),
            extended_fdk_mse_roi_rows=float(ext_error[:,lo:hi].sum()/band_count),
            nominal_roi_rows=[lo,hi], native_panel_rows=ctx.y.shape[1],
            scale_diagnostic_not_applied={
                "native_all":scale_diagnostic(base_pred,slice(None)),
                "native_roi_rows":scale_diagnostic(base_pred,slice(lo,hi)),
                "extended_all":scale_diagnostic(ext_pred,slice(None)),
                "extended_roi_rows":scale_diagnostic(ext_pred,slice(lo,hi))},
            roi_row_rule="At least half of valid rays in a row have >=50% path in viewed ROI inside native box",
            elapsed_s=time.time()-start)
        save_json(out/'report.json', report)
        np.savez_compressed(out/'row_residuals.npz', native=native_rows.cpu().numpy(),
                            extended=ext_rows.cpu().numpy(), roi_fraction=row_fraction.cpu().numpy())
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,2,figsize=(10,3.2))
        axes[0].plot(native_rows.cpu().numpy(),label='Native FDK support')
        axes[0].plot(ext_rows.cpu().numpy(),label='Extended FDK support')
        axes[0].set(xlabel='Measured detector row',ylabel='Mean squared projection residual')
        axes[0].legend()
        axes[1].plot(row_fraction.cpu().numpy()); axes[1].axhline(.5,color='gray',ls='--')
        axes[1].set(xlabel='Measured detector row',ylabel='Fraction of ROI-supported rays')
        for ax in axes:
            ax.axvspan(lo,hi,color='green',alpha=.12)
        fig.tight_layout();fig.savefig(out/'row_residuals.png',dpi=170);plt.close(fig)
        print(json.dumps(report),flush=True)
    finally:
        ctx.close()


if __name__ == '__main__':
    main()
