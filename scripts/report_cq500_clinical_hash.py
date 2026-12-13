"""Audit a complete paired CQ500 cohort and derive all manuscript statistics.

No manuscript or existing experimental file is modified. All summaries use the
same 30 patients, zero-mean pose gauge and population SD as the original paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fm3d.geometry_3d import ConeBeam3DConfig, build_conebeam_orbit
from fm3d.rigid_motion import (
    _project_points, apply_rigid_motion, rigid_motion_matrices, sphere_points,
    zero_centre_gauge,
)

REFERENCE = ROOT / 'docs/arxiv/codex_review/arxiv_by_codex/akima_revision_20260909/main_results.json'
OLD_GEOMETRY = ROOT / 'data/motion_scheme_ablation_20260908/jobs/test/akima_gd_lr1000'
FIELDS = ('psnr', 'ssim', 'fdk_psnr', 'fdk_ssim', 'rpe')
PATIENTS = tuple(f'p{i:02d}' for i in range(30))
CHECKPOINTS = {
    'geometry': ROOT / 'logs/fm3d_databridge/ckpt_iter500000.pth',
    'linear': ROOT / 'logs/fm3d_linbridge/ckpt_iter500000.pth',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stats(values):
    a = np.asarray(values, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError('Empty or nonfinite metric')
    return {'n': len(a), 'mean': float(a.mean()), 'sd': float(a.std(ddof=0))}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def direct_rpe(theta, true_uv, P, points, *, zero_mean=True):
    """The existing rpe_mm definition, without the unused 400-step GT gauge fit."""
    theta = theta.double()
    if zero_mean:
        theta = zero_centre_gauge(theta)
    estimate_uv = _project_points(apply_rigid_motion(P, rigid_motion_matrices(theta)), points)
    return float((estimate_uv - true_uv).norm(dim=-1).mean())


def validate_completion(run_root):
    """Require the queue's complete, immutable, paired 30-patient experiment."""
    manifest_path = run_root / 'manifest.json'
    receipt_path = run_root / 'completion_receipt.json'
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    expected_receipt = dict(status='complete', completed_jobs=60, validated_jobs=60, paired_patients=30)
    if any(receipt.get(key) != value for key, value in expected_receipt.items()):
        raise RuntimeError('A complete validated 60-job receipt is required before publication.')
    if receipt.get('manifest_sha256') != sha(manifest_path):
        raise RuntimeError('Completion receipt does not match the experiment manifest.')
    runtime = run_root / 'runtime'
    if (manifest.get('schema') != 'cq500.clinical_hash.test30.v1'
            or manifest.get('allowed_gpus') != [1]
            or manifest.get('output') != str(run_root)
            or manifest.get('runtime') != str(runtime)):
        raise RuntimeError('Unexpected experiment schema, output, runtime, or GPU identity.')
    cohort = manifest.get('cohort', {})
    ids = cohort.get('cq500_patient_ids', [])
    if (cohort.get('split') != 'test' or cohort.get('indices') != list(range(30))
            or cohort.get('seeds') != list(range(1000, 1030))
            or len(ids) != 30 or len(set(ids)) != 30):
        raise RuntimeError('Manifest does not identify the exact 30 unique test patients.')
    source_hashes = manifest.get('source_sha256', {})
    required_sources = {'scripts/clinical_hash_estimator.py', 'scripts/run_cq500_clinical_hash.py',
                        'scripts/run_posterior3d.py', 'fm3d/motion_net.py', 'fm3d/motion_estimation.py'}
    if not required_sources.issubset(source_hashes):
        raise RuntimeError('Incomplete frozen estimator/runner provenance.')
    for relative, expected in source_hashes.items():
        if sha(runtime / relative) != expected:
            raise RuntimeError(f'Frozen runtime changed: {relative}')
    checkpoints = manifest.get('checkpoint_sha256', {})
    if set(checkpoints) != {str(p) for p in CHECKPOINTS.values()}:
        raise RuntimeError('The original CQ500 geometry and linear priors are required.')
    for path, expected in checkpoints.items():
        if sha(path) != expected:
            raise RuntimeError(f'Image-prior checkpoint changed: {path}')
    if sha(ROOT / 'data/CQ500/_cq500_index.json') != manifest.get('dataset_index_sha256'):
        raise RuntimeError('CQ500 dataset index changed after inference.')
    expected_keys = {(arm, i) for arm in CHECKPOINTS for i in range(30)}
    jobs = manifest.get('jobs', [])
    records = receipt.get('results', [])
    if (len(jobs) != 60 or len(records) != 60
            or {(j['arm'], j['patient']) for j in jobs} != expected_keys
            or {(j['arm'], j['patient']) for j in records} != expected_keys):
        raise RuntimeError('Manifest/receipt has missing, duplicate, or extra jobs.')
    return (manifest, {(j['arm'], j['patient']): j for j in jobs},
            {(j['arm'], j['patient']): j for j in records})


def validate_pose_regularization(manifest, run_root):
    """Resolve fixed clinical weights or the frozen validation-only selection."""
    default = {'relative_l1': 1.0, 'relative_smooth': 1e4, 'origin': 'clinical'}
    weights = manifest.get('pose_regularization', default)
    for key in ('relative_l1', 'relative_smooth'):
        value = weights.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise RuntimeError(f'Invalid manifest regularization coefficient: {key}')
    provenance = manifest.get('validation_selection')
    if provenance is None:
        if (weights.get('origin') not in ('clinical', 'clinical_default')
                or weights['relative_l1'] != default['relative_l1']
                or weights['relative_smooth'] != default['relative_smooth']):
            raise RuntimeError('Non-default pose penalties require frozen validation-selection provenance.')
        return default, None, {}
    if weights.get('origin') != 'validation_selection':
        raise RuntimeError('Selected penalties must identify their validation-selection origin.')
    frozen = run_root / 'validation_selection.json'
    if provenance.get('frozen_path') != str(frozen) or sha(frozen) != provenance.get('sha256'):
        raise RuntimeError('Frozen validation-selection receipt changed or has the wrong path.')
    from calibrate_cq500_clinical_hash import RULE, verify_selection
    # Recheck the original validation protocol/runtime and every one of its 36
    # result/metric/config records, including recomputation of the winning pair.
    selection = verify_selection(frozen)
    if (selection.get('schema') != 'cq500.clinical_hash.validation_selection.v1'
            or selection.get('status') != 'complete'
            or selection.get('validation_indices') != [0, 1, 2]
            or selection.get('validation_seeds') != [2000, 2001, 2002]):
        raise RuntimeError('A complete selection on the three fixed validation patients is required.')
    selected = selection.get('selected', {})
    if (selected.get('candidate_id') != provenance.get('candidate_id')
            or any(selected.get(key) != weights[key] for key in ('relative_l1', 'relative_smooth'))
            or selection.get('protocol_sha256') != provenance.get('protocol_sha256')):
        raise RuntimeError('Test penalties do not match the frozen validation winner/protocol.')
    rule = selection.get('selection_rule', {})
    if rule != RULE:
        raise RuntimeError('Unexpected validation selection rule.')
    for key in ('mean_final_rpe_mm', 'mean_final_psnr'):
        if not isinstance(selected.get(key), (int, float)) or not np.isfinite(selected[key]):
            raise RuntimeError('Nonfinite validation winner metric.')
    validation_ids = selection.get('validation_patient_ids', [])
    test_ids = manifest.get('cohort', {}).get('cq500_patient_ids', [])
    if (len(validation_ids) != 3 or len(set(validation_ids)) != 3
            or set(validation_ids).intersection(test_ids)):
        raise RuntimeError('Validation patients are missing, duplicated, or overlap the test cohort.')
    expected_pairs = {(l1, smooth) for l1 in (0.1, 0.01, 0.0, 1.0) for smooth in (1e4, 1e3, 0.0)}
    candidates = selection.get('candidates', [])
    if (len(candidates) != 12
            or {(row['relative_l1'], row['relative_smooth']) for row in candidates} != expected_pairs
            or any(len(row.get('records', [])) != 3 for row in candidates)):
        raise RuntimeError('Selection must cover all twelve prespecified pairs on all three validation patients.')
    for row in candidates:
        if (not all(np.isfinite(row[key]) for key in ('mean_final_rpe_mm', 'mean_final_psnr'))
                or {(record['patient'], record['seed']) for record in row['records']}
                != {(i, 2000 + i) for i in range(3)}):
            raise RuntimeError('Invalid validation candidate metric or patient/seed pairing.')
    winner = min(candidates, key=lambda row: (row['mean_final_rpe_mm'], -row['mean_final_psnr'],
                 -row['relative_l1'], -row['relative_smooth']))
    if any(winner.get(key) != value for key, value in selected.items()):
        raise RuntimeError('Frozen selection is not the winner under the prespecified validation rule.')
    validation_root = Path(selection['validation_root'])
    if str(validation_root) != provenance.get('validation_root'):
        raise RuntimeError('Validation-selection root differs from the test manifest.')
    for name in ('scripts/clinical_hash_estimator.py', 'scripts/run_cq500_clinical_hash.py',
                 'scripts/run_posterior3d.py', 'fm3d/motion_net.py', 'fm3d/motion_estimation.py'):
        if selection['source_sha256'].get(name) != manifest['source_sha256'].get(name):
            raise RuntimeError(f'Pose inference changed between validation and test: {name}')
    return dict(weights), selection, {
        str(frozen): sha(frozen), str(validation_root / 'protocol.json'): provenance['protocol_sha256']}


def validate_estimator_config(config, folder, weights=None):
    weights = weights or {'relative_l1': 1.0, 'relative_smooth': 1e4}
    expected = dict(
        status='complete', estimator='clinical_hash_inr_normalized', n_levels=8,
        base_resolution=16, per_level_scale=1.5, features_per_level=2,
        log2_hashmap_size=15, hidden_layers=4, hidden_width=64, activation='ReLU',
        zero_initialized_output_head=True, tanh_bounds_mm_deg=[10.0, 10.0],
        optimizer='Adam', lr=0.001, persistent_optimizer_state=True, loss='L2SI',
        relative_l1=weights['relative_l1'], relative_l2=0.0,
        relative_smooth=weights['relative_smooth'], views_per_iter=24,
        refine_calls=50, optimizer_steps=10000, gpu_physical_index=1)
    if any(config.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f'Unexpected or incomplete normalized clinical estimator: {folder}')
    d0 = config.get('loss_norm_D0')
    baseline = config.get('baseline') or {}
    if (not isinstance(d0, (int, float)) or not np.isfinite(d0) or d0 <= 0
            or baseline.get('chunk_views') != 40
            or baseline.get('image_shape_zyx') != [256, 256, 256]
            or baseline.get('voxel_spacing_xyz') != [1.0, 1.0, 1.0]
            or baseline.get('pose') != 'zero'):
        raise RuntimeError(f'Invalid fixed full-grid initial-loop loss normalization: {folder}')
    initial = baseline.get('initial_data_term')
    if (not isinstance(initial, (int, float)) or not np.isfinite(initial) or initial < 0
            or d0 != max(initial, 1e-12)):
        raise RuntimeError(f'D0 does not match the recorded initial-loop data term: {folder}')


def collect(run_root):
    torch.set_num_threads(4)
    run_root = Path(run_root).resolve()
    manifest, manifest_jobs, receipt_jobs = validate_completion(run_root)
    weights, selection, selection_sources = validate_pose_regularization(manifest, run_root)
    reference = json.loads(REFERENCE.read_text())
    reference_ids = [r['patient'] for r in reference['rows']]
    if len(reference_ids) != 30 or set(reference_ids) != set(PATIENTS):
        raise RuntimeError('Reference must contain exactly p00--p29, once each.')
    comparator = {r['patient']: r for r in reference['rows']}
    P = build_conebeam_orbit(ConeBeam3DConfig.thies(n_views=360), device='cpu', dtype=torch.float64)
    points = sphere_points(device='cpu', dtype=torch.float64)
    arms, sources = {}, {str(path): sha(path) for path in
                        (REFERENCE, run_root / 'manifest.json', run_root / 'completion_receipt.json')}
    sources.update(selection_sources)
    paired_truth = {}
    uncorrected_mae = []
    for arm in ('geometry', 'linear'):
        rows, curves = [], []
        for i in range(30):
            tag = f'p{i:02d}'
            folder = run_root / 'jobs' / arm / tag
            job = json.loads((folder / 'job.json').read_text())
            planned = manifest_jobs[arm, i]
            received = receipt_jobs[arm, i]
            relative = str(folder.relative_to(run_root))
            if (job.get('returncode') != 0 or job.get('validated') is not True
                    or job.get('command') != planned['command']
                    or job.get('arm') != arm or job.get('patient') != i
                    or job.get('seed') != 1000 + i or job.get('gpu') != 1
                    or job.get('runtime') != manifest['runtime']
                    or planned.get('relative_output') != relative
                    or received.get('output') != relative):
                raise RuntimeError(f'Incomplete or mismatched inference provenance: {folder}')
            command = job['command']
            for option, value in {'--run': str(i), '--seed': str(1000+i), '--split': 'test',
                                  '--out': str(folder), '--ckpt': str(CHECKPOINTS[arm])}.items():
                if command.count(option) != 1 or command[command.index(option)+1] != value:
                    raise RuntimeError(f'Unexpected patient/prior command {option}: {folder}')
            if selection is not None:
                for option, key in (('--relative-l1', 'relative_l1'), ('--relative-smooth', 'relative_smooth')):
                    if (command.count(option) != 1
                            or float(command[command.index(option) + 1]) != weights[key]):
                        raise RuntimeError(f'Test command changed selected coefficient {option}: {folder}')
            elapsed = job.get('elapsed_seconds')
            if (not isinstance(elapsed, (int, float)) or not np.isfinite(elapsed) or elapsed <= 0
                    or received.get('elapsed_seconds') != elapsed
                    or not isinstance(job.get('isolated_gpu'), bool)
                    or received.get('isolated_gpu') != job['isolated_gpu']):
                raise RuntimeError(f'Invalid or mismatched runtime record: {folder}')
            for name in ('result.pt', 'job.json', 'metrics.json', 'estimator_config.json'):
                sources[str(folder / name)] = sha(folder / name)
            if (job.get('result_sha256') != sources[str(folder / 'result.pt')]
                    or received.get('result_sha256') != sources[str(folder / 'result.pt')]
                    or job.get('metrics_sha256') != sources[str(folder / 'metrics.json')]):
                raise RuntimeError(f'Validated result or metrics changed: {folder}')
            config = json.loads((folder / 'estimator_config.json').read_text())
            validate_estimator_config(config, folder, weights)
            result = torch.load(folder / 'result.pt', map_location='cpu', weights_only=False, mmap=True)
            baseline = torch.load(OLD_GEOMETRY / tag / 'result.pt', map_location='cpu', weights_only=False, mmap=True)
            if (baseline['theta_true'].shape != (360, 6)
                    or not torch.isfinite(baseline['theta_true']).all()
                    or not torch.equal(result['theta_true'], baseline['theta_true'])):
                raise RuntimeError(f'Motion changed for {tag}')
            if tag in paired_truth and not torch.equal(result['theta_true'], paired_truth[tag]):
                raise RuntimeError(f'Bridge-arm motion pairing changed: {tag}')
            paired_truth[tag] = result['theta_true'].clone()
            tt = result['theta_true'].double()
            if arm == 'geometry':
                cold_error = tt.abs().mean(0).numpy()
                cold_error[3:] = np.degrees(cold_error[3:])
                uncorrected_mae.append(cold_error)
            if result['theta_hist'].shape != (50, 360, 6):
                raise RuntimeError(f'Incomplete trajectory: {folder}')
            if not torch.equal(result['theta'], result['theta_hist'][-1]):
                raise RuntimeError(f'Final pose mismatch: {folder}')
            for key in ('theta', 'theta_true', 'theta_hist', 'x_t', 'x_final'):
                if not torch.isfinite(result[key]).all():
                    raise RuntimeError(f'Nonfinite {key}: {folder}')
            th = zero_centre_gauge(result['theta'].double())
            true_uv = _project_points(apply_rigid_motion(P, rigid_motion_matrices(tt)), points)
            curve = [direct_rpe(torch.zeros_like(tt), true_uv, P, points, zero_mean=False)]
            curve += [direct_rpe(t, true_uv, P, points) for t in result['theta_hist']]
            err = (th - tt).abs().mean(0).numpy()
            err[3:] = np.degrees(err[3:])
            row = {
                'patient': tag,
                'psnr': result['final_xt']['psnr_aligned'],
                'ssim': result['final_xt']['ssim_aligned'],
                'fdk_psnr': result['final']['psnr_aligned'],
                'fdk_ssim': result['final']['ssim_aligned'],
                'rpe': curve[-1], 'mae': err.tolist(),
                'static_psnr': result['sfdk_vs_gt']['psnr_aligned'],
                'static_ssim': result['sfdk_vs_gt']['ssim_aligned'],
                'runtime_seconds': job['elapsed_seconds'],
                'isolated_gpu': job.get('isolated_gpu', False),
                'estimator_config': config,
            }
            metric = json.loads((folder / 'metrics.json').read_text())
            if not np.isfinite([*curve, *err, row['static_psnr'], row['static_ssim']]).all():
                raise RuntimeError(f'Nonfinite trajectory, component, or reference metric: {folder}')
            for key in FIELDS:
                mk = 'rpe_mm' if key == 'rpe' else key
                if not np.isclose(row[key], metric[mk], atol=1e-6, rtol=1e-6):
                    raise RuntimeError(f'Saved/recomputed metric mismatch: {folder}: {key}')
            rows.append(row)
            curves.append(curve)
            del result, baseline
        a = np.asarray(curves)
        crossings = np.flatnonzero(a.mean(0) <= 0.5)
        isolated = [r['runtime_seconds'] / 60 for r in rows if r['isolated_gpu']]
        if not isolated:
            raise RuntimeError(f'No isolated runtime observations for {arm}')
        arms[arm] = {
            'rows': rows,
            'summary': {key: stats([r[key] for r in rows]) for key in FIELDS},
            'mae': np.mean([r['mae'] for r in rows], axis=0).tolist(),
            'rpe_curves': curves,
            'mean_rpe_curve': a.mean(0).tolist(),
            'first_mean_rpe_at_most_half_mm': int(crossings[0]) if len(crossings) else None,
            'runtime_minutes': stats(isolated),
        }
    g, l = arms['geometry'], arms['linear']
    pairs = {}
    for metric in ('psnr', 'ssim', 'rpe'):
        diff = np.array([a[metric] - b[metric] for a, b in zip(g['rows'], l['rows'])])
        pairs[metric] = {'geometry_minus_linear': float(diff.mean()),
                         'geometry_wins': int((diff < 0 if metric == 'rpe' else diff > 0).sum()),
                         'ties': int((diff == 0).sum())}
    if l['summary']['rpe']['mean'] <= 0:
        raise RuntimeError('Relative RPE reduction is undefined for a zero linear-arm mean.')
    pairs['rpe_reduction_percent'] = 100 * (1 - g['summary']['rpe']['mean'] / l['summary']['rpe']['mean'])
    comp = {
        'autofocus': {k: stats([comparator[f'p{i:02d}']['af_' + k] for i in range(30)]) for k in ('psnr', 'ssim', 'rpe')},
        'jrm': {k: stats([comparator[f'p{i:02d}']['jrm'][v] for i in range(30)]) for k, v in
                [('psnr', 'out_psnr'), ('ssim', 'out_ssim'), ('fdk_psnr', 'fdk_psnr'), ('fdk_ssim', 'fdk_ssim'), ('rpe', 'rpe_zc')]},
        'uncorrected': {k: stats([comparator[f'p{i:02d}']['cold'][k] for i in range(30)]) for k in ('psnr', 'ssim')},
    }
    comp['uncorrected']['rpe'] = stats(np.asarray(g['rpe_curves'])[:, 0])
    comp['uncorrected']['mae'] = np.mean(uncorrected_mae, axis=0).tolist()
    # Preserve published comparator entries and reject a silent change in source.
    expected = {'autofocus': {'psnr': '29.22', 'ssim': '0.727', 'rpe': '2.26'},
                'jrm': {'psnr': '29.64', 'ssim': '0.912', 'rpe': '0.84'},
                'uncorrected': {'psnr': '23.29', 'ssim': '0.546', 'rpe': '6.12'}}
    for name, values in expected.items():
        for key, value in values.items():
            if f"{comp[name][key]['mean']:.{3 if key == 'ssim' else 2}f}" != value:
                raise RuntimeError(f'Comparator mismatch: {name} {key}')
    wins = {}
    for own, other, key, sign in [('psnr', 'jrm', 'psnr', 1), ('ssim', 'jrm', 'ssim', 1),
                                  ('fdk_psnr', 'jrm', 'fdk_psnr', 1), ('rpe', 'jrm', 'rpe', -1),
                                  ('psnr', 'autofocus', 'psnr', 1), ('ssim', 'autofocus', 'ssim', 1),
                                  ('fdk_psnr', 'autofocus', 'psnr', 1), ('fdk_ssim', 'autofocus', 'ssim', 1),
                                  ('rpe', 'autofocus', 'rpe', -1), ('psnr', 'uncorrected', 'psnr', 1),
                                  ('ssim', 'uncorrected', 'ssim', 1)]:
        vals = []
        for r in g['rows']:
            old = comparator[r['patient']]
            if other == 'autofocus': v = old['af_' + key]
            elif other == 'uncorrected': v = old['cold'][key]
            else: v = old['jrm'][{'psnr':'out_psnr', 'ssim':'out_ssim', 'rpe':'rpe_zc'}.get(key, key)]
            vals.append(r[own] - v)
        wins[f'{own}_vs_{other}'] = {'n_better': int((sign * np.array(vals) > 0).sum()), 'mean_difference': float(np.mean(vals))}
    comp['autofocus']['mae'] = np.mean([r['af_mae'] for r in comparator.values()], axis=0).tolist()
    comp['jrm']['mae'] = np.mean([r['jrm']['mae_t_mm'] + r['jrm']['mae_r_deg'] for r in comparator.values()], axis=0).tolist()
    for name in ('uncorrected', 'autofocus', 'jrm'):
        if len(comp[name]['mae']) != 6 or not np.isfinite(comp[name]['mae']).all():
            raise RuntimeError(f'Invalid comparator component metrics: {name}')
    return {'schema': 'cq500.clinical_hash.manuscript_results.v1', 'run_root': str(run_root),
            'n': 30, 'arms': arms, 'bridge_comparison': pairs, 'comparators': comp,
            'pose_regularization': weights, 'validation_selection': selection,
            'patient_comparisons': wins, 'source_sha256': sources,
            'standard_deviation': 'population SD, ddof=0, unchanged from the paper',
            'motion_gauge': 'zero_centre_gauge, independent of ground-truth fitting',
            'rpe_computation': 'Direct fixed-sphere detector displacement; every final value checked against saved metrics.json rpe_mm from the existing reprojection_error implementation.',
            'runtime_scope': 'Complete inference subprocess from launch through exit, including initialization, reconstruction, inline final rigidly aligned image evaluation, result.pt and final montage output; isolated GPU jobs only. Excludes subsequent CPU pose-metric auditing and deferred intermediate-snapshot rendering.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, default=ROOT / 'data/cq500_clinical_hash_20261111')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    report = collect(a.run_root)
    output = a.output or a.run_root / 'publication/results.json'
    write_json(output, report)
    print(json.dumps({k: v['summary'] for k, v in report['arms'].items()}, indent=2))


if __name__ == '__main__':
    main()
