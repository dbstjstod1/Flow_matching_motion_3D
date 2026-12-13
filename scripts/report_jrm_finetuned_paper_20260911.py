"""Score and export the frozen 300k fine-tuned JRM-ADM paper cohort."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
LABEL = 'JRM-ADM (released + 300k fine-tuning)'


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def load(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def use_archived_measurements():
    """Use the exact exported projections for FDK; validate regenerated anatomy/motion."""
    import torch
    import run_posterior3d
    original = run_posterior3d.build_world

    def build(**kwargs):
        world = original(**kwargs)
        case = load(ROOT / 'refs/jrm-adm/data/ours_cohort' / f"p{kwargs['run']:02d}.pt")
        assert torch.allclose(world['theta_true'].cpu(), case['theta_true'], atol=1e-6, rtol=0)
        assert torch.allclose(world['gt3'].cpu(), case['gt'], atol=1e-6, rtol=0)
        world['y'] = case['b'][0].to(world['y'].device)
        return world
    run_posterior3d.build_world = build


def score(run, patient, manifest):
    import torch
    import score_jrm_native as scoring
    tag = f'p{patient:02d}'
    result = load(run / 'recon' / f'{tag}_result.pt')
    trace = load(run / 'traces' / tag / 'motion_history.pt')
    assert trace['complete'] and trace['completed_steps'] == list(range(101))
    assert torch.equal(trace['thetas_hist'][-1], result['thetas_est'])
    assert Path(result['model_path']).resolve() == run / 'weights/model_state_dict.pth'
    assert result['port_args'] == manifest['inference_args']
    assert torch.isfinite(result['x_est']).all() and torch.isfinite(result['thetas_est']).all()
    use_archived_measurements()
    scoring.JRM = str(run / 'recon')
    scoring.OURS = manifest['reference_dir']
    row = scoring.score_one(patient, 'cuda')
    direct = trace['observations'][-1]
    assert abs(row['rpe_zc'] - direct['rpe_zero_mean_mm']) < 1e-4
    assert abs(row['rpe_raw'] - direct['rpe_raw_mm']) < 1e-4
    row.update(checkpoint_source='authors_released_then_our_train150_finetune300k',
               checkpoint_sha256=json.loads((run / 'weights/provenance.json').read_text())['ema_sha256'],
               rpe_zc=direct['rpe_zero_mean_mm'], rpe_raw=direct['rpe_raw_mm'],
               trace_steps=100, inference_seed=42)
    dest = run / 'scores' / f'{tag}.json'
    if dest.exists():
        raise RuntimeError(f'Score already exists: {dest}')
    save(dest, row)
    print(json.dumps(row), flush=True)


def report(run, manifest):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    rows = [json.loads(p.read_text()) for p in sorted((run / 'scores').glob('p*.json'))]
    if not rows:
        save(run / 'report.json', {'state': 'waiting_for_scores', 'scored_patients': 0})
        return
    references = {r['patient']: r for r in json.loads((run / 'inputs/main_results.json').read_text())['rows']}
    tags = [r['tag'] for r in rows]
    assert len(set(tags)) == len(tags)
    complete = len(rows) == 30
    stats = lambda vals: dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=0)))
    keys = ['out_psnr', 'out_ssim', 'fdk_psnr', 'fdk_ssim', 'rpe_zc', 'rpe_raw', 'runtime_min']
    summary = {key: stats([r[key] for r in rows]) for key in keys}
    mae = np.array([r['mae_t_mm'] + r['mae_r_deg'] for r in rows])
    comparisons = {}
    for refkey, key, higher in [('psnr', 'out_psnr', True), ('ssim', 'out_ssim', True),
                               ('rpe', 'rpe_zc', False), ('fdk_psnr', 'fdk_psnr', True),
                               ('fdk_ssim', 'fdk_ssim', True)]:
        delta = np.array([references[r['tag']][refkey] - r[key] for r in rows])
        comparisons[key] = dict(proposed_minus_jrm=stats(delta),
            proposed_wins=int(((delta > 0) if higher else (delta < 0)).sum()),
            paired_wilcoxon_two_sided_p=float(wilcoxon(delta).pvalue) if np.any(delta) else 1.)
    times = [json.loads((run / 'jobs' / tag / 'inference.json').read_text()) for tag in tags]
    isolated = [r['elapsed_seconds'] / 60 for r in times if r['isolated_gpu']]
    runtime = dict(isolated_n=len(isolated), total_n=len(times),
                   full_process_minutes=stats(isolated) if isolated else None,
                   scope='Inference process including initialization and passive tracing; scoring excluded.')
    payload = dict(complete=complete, scored_patients=len(rows), label=LABEL, summary=summary,
        mae_mean=mae.mean(0).tolist(), mae_sd=mae.std(0).tolist(), comparisons=comparisons,
        runtime=runtime, rows=rows, training_overlap=manifest['training_overlap'])
    save(run / 'report.json', payload)
    save(run / 'scores.json', rows)
    flat = [{k: v for k, v in row.items() if not isinstance(v, (list, dict))} for row in rows]
    with (run / 'scores.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    curve_rows = []
    with (run / 'inputs/bridge_rpe.csv').open() as f:
        for r in csv.DictReader(f):
            if r['patient'] in tags:
                curve_rows.append(dict(method=r['bridge'], patient=r['patient'],
                                       step=int(r['completed_updates']), rpe=float(r['rpe_mm'])))
    for tag in tags:
        with (run / 'traces' / tag / 'rpe.csv').open() as f:
            for r in csv.DictReader(f):
                curve_rows.append(dict(method=LABEL, patient=tag, step=int(r['completed_steps']),
                                       rpe=float(r['rpe_zero_mean_mm'])))
    with (run / 'cohort_rpe.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0])); writer.writeheader(); writer.writerows(curve_rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in dict.fromkeys(r['method'] for r in curve_rows):
        selected = [r for r in curve_rows if r['method'] == method]
        steps = sorted(set(r['step'] for r in selected))
        values = [np.array([r['rpe'] for r in selected if r['step'] == s]) for s in steps]
        assert all(len(v) == len(tags) for v in values)
        means = np.array([v.mean() for v in values]); sd = np.array([v.std() for v in values])
        line, = ax.plot(steps, means, label=method)
        ax.fill_between(steps, np.maximum(means-sd, .001), means+sd, alpha=.12, color=line.get_color())
    ax.set(xlabel='Completed prior / sampling updates', ylabel='Zero-mean-gauge RPE (mm)',
           yscale='log', title=f"{'Final' if complete else 'Preliminary'} matched cohort: {len(rows)}/30")
    ax.legend(fontsize=8); fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(run / f'convergence.{ext}', dpi=250)
    plt.close(fig)
    metrics = [('PSNR (dB)', 'out_psnr'), ('SSIM', 'out_ssim'), ('RPE (mm)', 'rpe_zc')]
    lines = [f'# {LABEL}', '', f"{'Complete' if complete else 'Preliminary'}: {len(rows)}/30 scored patients.", '',
             'Frozen author-pretrained prior fine-tuned on our 150 training patients for 300,000 additional steps.',
             manifest['training_overlap'], '',
             '| Metric | Mean ± cohort SD |', '|---|---:|']
    for name, key in metrics + [('FDK at estimated poses PSNR', 'fdk_psnr'), ('FDK at estimated poses SSIM', 'fdk_ssim')]:
        v = summary[key]; lines.append(f"| {name} | {v['mean']:.5f} ± {v['sd']:.5f} |")
    lines += ['', 'Full results, six-component pose MAE, paired comparisons and timing are in report.json.',
              'Scoring uses the same measured mask and 200-iteration rigid alignment; JRM 224³ is centered in 256³ at 1 mm.',
              'Gamma=10000, released update schedule, 100 prior calls. Historical gamma=33000 results are separate.',
              'Runtime comparisons must use isolated full-process records; updates have different costs across methods.',
              '', '![RPE convergence](convergence.png)', '',
              'Prepared for manuscript integration; the manuscript and its existing figures are not rewritten by this job.']
    (run / 'report.md').write_text('\n'.join(lines) + '\n')
    if complete:
        cells = [f"{summary[k]['mean']:.{d}f} $\\pm$ {summary[k]['sd']:.{d}f}" for k, d in
                 [('out_psnr', 2), ('out_ssim', 3), ('rpe_zc', 2)]]
        (run / 'paper_table_row.tex').write_text('JRM-ADM (fine-tuned) & ' + ' & '.join(cells) + ' \\\\\n')
        (run / 'paper_protocol.txt').write_text(
            'We initialize the JRM-ADM prior from the authors\' released checkpoint and fine-tune it '
            'on our 150 training patients for 300,000 additional iterations (Adam, learning rate 1e-5, '
            'batch size 1, EMA 0.9999, released affine augmentation). We evaluate the frozen final EMA '
            'checkpoint with the released sampler and optimizers under the common 360-view protocol '
            '(gamma=10000). The authors\' pretraining patient identities are unavailable; overlap with '
            'our test cohort cannot be excluded.\n')
    print(f'Report: {len(rows)}/30 patients', flush=True)


def figures(run, manifest):
    import torch
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import fig_paper_arxiv as fig
    from score_jrm_native import pad_center, MU_RATIO
    from fm3d.rigid_motion import zero_centre_gauge
    use_archived_measurements()
    dest = run / 'figures'; dest.mkdir(exist_ok=True)
    refs = {r['patient']: r for r in json.loads((run / 'inputs/main_results.json').read_text())['rows']}
    cases = []
    for tag in ['p00', 'p16']:
        w = fig.load_world(tag, 'cuda')
        ours = load(Path(manifest['reference_dir']) / tag / 'result.pt')
        jrm = load(run / 'recon' / f'{tag}_result.pt')
        af = load(ROOT / 'data/bench_thies_test30' / tag / 'result.pt')
        assert torch.equal(ours['theta_true'], jrm['theta_true'])
        assert torch.equal(ours['theta_true'], af['theta_true'])
        scores = json.loads((run / 'scores' / f'{tag}.json').read_text())
        r = refs[tag]
        metric = lambda p, s: {'psnr_aligned': p, 'ssim_aligned': s}
        panels = [('Uncorrected FDK', *fig.score_and_align(w['x0'], w, metric(r['cold']['psnr'], r['cold']['ssim']))),
                  ('Learned autofocus', *fig.score_and_align(af['out_vol'].cuda(), w, metric(r['af_psnr'], r['af_ssim']))),
                  ('JRM-ADM (fine-tuned)', *fig.score_and_align(pad_center(jrm['x_est'][0, 0].cuda()*MU_RATIO), w,
                                                        metric(scores['out_psnr'], scores['out_ssim']))),
                  ('Proposed', *fig.score_and_align(ours['x_t'].cuda(), w, ours['final_xt'])),
                  ('Ground truth', w['gt3'].cpu().numpy(), None)]
        cases.append(panels)
        np.savez_compressed(dest / f'{tag}_aligned_panels.npz', **{f'panel_{i}': p[1] for i, p in enumerate(panels)})
        del w, ours, jrm, af
        torch.cuda.empty_cache()
    fig.draw(cases, str(dest / 'fig4_bench'), panel_w=1.55)
    del cases
    tag = 'p14'
    ours = load(Path(manifest['reference_dir']) / tag / 'result.pt')
    af = load(ROOT / 'data/bench_thies_test30' / tag / 'result.pt')
    trace = load(run / 'traces' / tag / 'motion_history.pt')
    assert torch.equal(ours['theta_true'].double(), trace['theta_true'])
    curves = [('Ground truth', ours['theta_true'].double()), ('Proposed', zero_centre_gauge(ours['theta'].double())),
              ('Learned autofocus', zero_centre_gauge(af['theta_hat'].double())),
              ('JRM-ADM (fine-tuned)', zero_centre_gauge(trace['theta_hist'][-1].double()))]
    f, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for k, ax in enumerate(axes.flat):
        for name, curve in curves:
            values = curve[:, k].numpy(); values = np.degrees(values) if k >= 3 else values
            ax.plot(np.arange(360), values, label=name, lw=1)
        ax.set_title(['tx (mm)', 'ty (mm)', 'tz (mm)', 'rx (deg)', 'ry (deg)', 'rz (deg)'][k])
        ax.set_xlabel('View')
    axes[0, 0].legend(fontsize=7); f.tight_layout()
    for ext in ['png', 'pdf']:
        f.savefig(dest / f'fig_motion_p14.{ext}', dpi=300)
    plt.close(f)
    save(dest / 'provenance.json', dict(image_patients=['p00', 'p16'], motion_patient='p14',
                                       checkpoint=LABEL, reference_dir=manifest['reference_dir'],
                                       axial_z=128, coronal_y=128, image_grid=[256]*3, voxel_mm=1.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--score', type=int)
    mode.add_argument('--report', action='store_true')
    mode.add_argument('--figures', action='store_true')
    args = ap.parse_args(); run = args.run_dir.resolve()
    manifest = json.loads((run / 'manifest.json').read_text())
    if args.score is not None:
        score(run, args.score, manifest)
    elif args.figures:
        figures(run, manifest)
    else:
        report(run, manifest)


if __name__ == '__main__':
    main()
