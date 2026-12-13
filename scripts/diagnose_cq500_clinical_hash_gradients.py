"""Inspect unchanged clinical Hash-INR gradients on CQ500 validation cases only.

Run on an idle physical GPU 1, for example:
  python scripts/diagnose_cq500_clinical_hash_gradients.py --patient 0 --gpu1 --out /new/path

The frozen experiment supplies the original CQ500 prior and inference protocol.
This diagnostic stops after the first 200-step pose refinement, before its CG/TV
update. It records measurements, not a tuned configuration or cohort results.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CHECK_STEPS = (0, 1, 5, 20, 50, 100, 200)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def gradient_pair_summary(first, second):
    """Norms and cosine for a parameter group; absent gradients are zeros."""
    import torch
    aa = bb = ab = 0.0
    for a, b in zip(first, second):
        if a is not None:
            aa += float(a.detach().double().square().sum())
        if b is not None:
            bb += float(b.detach().double().square().sum())
        if a is not None and b is not None:
            ab += float((a.detach().double() * b.detach().double()).sum())
    na, nb = math.sqrt(aa), math.sqrt(bb)
    return dict(data_norm=na, penalty_norm=nb,
                cosine=ab / (na * nb) if na > 0 and nb > 0 else None,
                penalty_to_data_norm=nb / na if na > 0 else None)


def pose_summary(theta):
    import torch
    value = theta.detach().double()
    value = value * value.new_tensor([1., 1., 1., 180 / math.pi, 180 / math.pi, 180 / math.pi])
    return dict(units=['mm'] * 3 + ['degree'] * 3,
                unique_rows=int(torch.unique(value, dim=0).shape[0]),
                mean=value.mean(0).cpu().tolist(),
                mean_absolute=value.abs().mean(0).cpu().tolist(),
                maximum_absolute=value.abs().amax(0).cpu().tolist(),
                peak_to_peak=(value.amax(0) - value.amin(0)).cpu().tolist())


class DiagnosticComplete(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--patient', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu1', action='store_true', required=True)
    parser.add_argument('--experiment', type=Path, default=ROOT / 'data/cq500_clinical_hash_20261111')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES', '1') != '1':
        raise RuntimeError('This diagnostic may use physical GPU 1 only.')
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'Refusing to overwrite an existing diagnostic: {out}')
    out.mkdir(parents=True, exist_ok=True)
    experiment = args.experiment.resolve()
    manifest_path = experiment / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    runtime = Path(manifest['runtime'])
    for name, expected in manifest['source_sha256'].items():
        if sha(runtime / name) != expected:
            raise RuntimeError(f'Frozen source changed: {name}')
    # Insert the frozen paths before importing any project modules.
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime)]
    import torch
    from clinical_hash_estimator import (
        ClinicalHashEstimator, clinical_pose_penalty, scale_invariant_data_term,
        normalized_clinical_objective,
    )
    torch.set_num_threads(8)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA device (physical GPU 1) is required.')
    module_path = runtime / 'scripts/run_posterior3d.py'
    spec = importlib.util.spec_from_file_location('frozen_posterior_gradient_diagnostic', module_path)
    posterior = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = posterior
    spec.loader.exec_module(posterior)
    job = next(j for j in manifest['jobs'] if j['arm'] == 'geometry' and j['patient'] == 0)
    options = list(job['command'][3:])
    for option, value in {'--split': 'val', '--run': str(args.patient),
                          '--seed': str(2000 + args.patient), '--out': str(out)}.items():
        if options.count(option) != 1:
            raise RuntimeError(f'Expected exactly one {option} in the frozen command.')
        options[options.index(option) + 1] = value
    checkpoint = Path(options[options.index('--ckpt') + 1])
    if sha(checkpoint) != manifest['checkpoint_sha256'][str(checkpoint)]:
        raise RuntimeError('Original CQ500 image-prior checkpoint changed.')
    for option, value in {'--n_steps': '50', '--per': '200', '--views_per_iter': '24',
                          '--loss': 'l2si', '--lr': '0.001', '--estimator': 'net',
                          '--est_coarse': '2', '--est_coarse_until': '.5'}.items():
        if options[options.index(option) + 1] != value:
            raise RuntimeError(f'Unexpected frozen setting {option}.')
    report = dict(schema='cq500.clinical_hash.gradient_diagnostic.v1',
                  status='initializing', split='val', patient_index=args.patient,
                  seed=2000 + args.patient, physical_gpu=1,
                  manifest_sha256=sha(manifest_path), diagnostic_source_sha256=sha(__file__),
                  frozen_source_sha256=manifest['source_sha256'], checkpoint=str(checkpoint),
                  checkpoint_sha256=sha(checkpoint), posterior_args=options,
                  scope='First prior update at t=0, dt=1/50; fixed prior-updated coarse image during 200 Adam pose steps; stop before first CG/TV update.',
                  unchanged_cg_protocol='Original CQ500 CG5 + TV remains in the inherited command but is not executed by this first-refinement diagnostic.',
                  interpretation='Measured objective/gradient diagnostics only. Candidate objective values use stopgrad(D) for penalty scaling and do not alone establish minima of a scalar potential.',
                  snapshots=[])
    save_json(out / 'diagnostic.json', report)
    state = {}
    theta_samples = {}
    original_world = posterior.build_world
    original_predict = posterior.fm_predict

    def build_world(**kw):
        world = original_world(**kw)
        state['world'] = world
        gen, measured = world['gen'], world['y']
        original_fdk = gen.fdk
        def fdk(y, geometry, *a, **k):
            image = original_fdk(y, geometry, *a, **k)
            if 'est' in state and state['est'].loss_norm_D0 is None:
                if y is not measured or not torch.equal(geometry, gen.P_nom[None]):
                    raise RuntimeError('Initial-loop FDK was not the first post-estimator FDK.')
                state['est'].initialize_baseline(
                    image[0], measured[0], P_nom=gen.P_nom, u=gen.u_coords, v=gen.v_coords,
                    dx=gen.dx, dy=gen.dy, dz=gen.dz, chunk_views=40)
                report['estimator_config'] = state['est'].diagnostic_config()
                save_json(out / 'diagnostic.json', report)
            return image
        gen.fdk = fdk
        return world

    def predict(model, gen, image, t, dt, *a, **k):
        if float(t) != 0.0 or float(dt) != 1 / 50:
            raise RuntimeError('Diagnostic unexpectedly reached a later prior update.')
        report['prior_update'] = dict(time=float(t), dt=float(dt))
        return original_predict(model, gen, image, t, dt, *a, **k)

    def diagnose(est, image, y_meas, iters=30, **kw):
        if iters != 200 or est.loss_norm_D0 is None or len(report['snapshots']):
            raise RuntimeError('Unexpected refinement count or missing D0.')
        if kw.get('prox_lam', 0) != 0:
            raise RuntimeError('Additional proximal penalties are outside this diagnostic.')
        report['status'] = 'running'
        report['estimation_grid'] = dict(image_shape_zyx=list(image.shape),
                                          voxel_spacing_xyz=[est.dx, est.dy, est.dz],
                                          projection_shape=list(y_meas.shape))
        parameters = list(est.net.named_parameters())
        head_prefix = f'mlp.{len(est.net.mlp)-1}.'
        groups = {'theta': [0], 'encoder': [], 'hidden': [], 'head': []}
        for index, (name, parameter) in enumerate(parameters, 1):
            group = 'encoder' if name.startswith('enc.') else 'head' if name.startswith(head_prefix) else 'hidden'
            groups[group].append(index)
        report['gradient_parameter_groups'] = {name: [parameters[i-1][0] for i in ids] for name, ids in groups.items() if name != 'theta'}
        report['theta_gradient_coordinates'] = 'Derivatives with respect to native theta [translation mm, rotation-vector radians]; penalties themselves use mm/degrees.'
        probe_rng = torch.Generator(device=est.device).manual_seed(0)
        probe_views = torch.randperm(est.V, device=est.device, generator=probe_rng)[:est.views_per_iter]
        report['fixed_probe_views'] = probe_views.cpu().tolist()
        report['probe_policy'] = 'Fixed 24-view sample for comparable diagnostics; separate generator does not advance the actual optimizer view schedule.'
        torch.save({name: p.detach().cpu() for name, p in parameters}, out / 'initial_net_state.pt')

        def terms(theta):
            pred = est._project(image, theta, probe_views)
            data = scale_invariant_data_term(pred, y_meas[probe_views])
            l1 = clinical_pose_penalty(theta, l1=1.0, l2=0.0, smooth=0.0)
            smooth = clinical_pose_penalty(theta, l1=0.0, l2=0.0, smooth=1e4)
            return data, l1, smooth

        def encoder_statistics():
            with torch.no_grad():
                s = torch.arange(est.V, device=est.device).float() / max(est.V-1, 1)
                coordinates = torch.stack([s, torch.zeros_like(s)], -1)
                features = est.net.enc(coordinates).float()
                return dict(unique_rows=int(torch.unique(features, dim=0).shape[0]),
                            channels=int(features.shape[1]),
                            mean_std_across_views=float(features.std(0, unbiased=False).mean()),
                            maximum_peak_to_peak=float((features.amax(0)-features.amin(0)).max()),
                            peak_to_peak_per_channel=(features.amax(0)-features.amin(0)).cpu().tolist())

        def snapshot(step):
            theta = est._theta()
            data, l1, smooth = terms(theta)
            d0 = est.loss_norm_D0
            losses = dict(data=data/d0, l1=data.detach()*l1/d0,
                          smooth=data.detach()*smooth/d0)
            losses['penalty'] = losses['l1'] + losses['smooth']
            targets = [theta] + [p for _, p in parameters]
            gradients = {name: torch.autograd.grad(value, targets, retain_graph=True, allow_unused=True)
                         for name, value in losses.items()}
            group_stats = {}
            for group, ids in groups.items():
                block = gradient_pair_summary([gradients['data'][i] for i in ids],
                                               [gradients['penalty'][i] for i in ids])
                for name in ('l1', 'smooth'):
                    component = gradient_pair_summary([gradients['data'][i] for i in ids],
                                                      [gradients[name][i] for i in ids])
                    block[name + '_norm'] = component['penalty_norm']
                    block['data_vs_' + name + '_cosine'] = component['cosine']
                group_stats[group] = block
            record = dict(optimizer_step=step, data_term=float(data.detach()),
                          raw_l1_penalty=float(l1.detach()), raw_weighted_smooth_penalty=float(smooth.detach()),
                          normalized_data=float(losses['data'].detach()),
                          normalized_l1=float(losses['l1'].detach()),
                          normalized_smooth=float(losses['smooth'].detach()),
                          normalized_total=float((losses['data']+losses['penalty']).detach()),
                          pose=pose_summary(theta), encoder=encoder_statistics(), gradients=group_stats)
            report['snapshots'].append(record)
            theta_samples[step] = theta.detach().cpu()
            save_json(out / 'diagnostic.json', report)
            torch.save(theta_samples, out / 'theta_samples.pt')
            print('GRADIENT_DIAGNOSTIC ' + json.dumps(record, allow_nan=False), flush=True)

        with torch.no_grad():
            candidates = []
            for scale in (0.0, 0.9, 1.0):
                theta = state['world']['theta_true'] * scale
                data, l1, smooth = terms(theta)
                candidates.append(dict(true_motion_scale=scale, data_term=float(data),
                                       raw_l1_penalty=float(l1), raw_weighted_smooth_penalty=float(smooth),
                                       normalized_data=float(data/est.loss_norm_D0),
                                       normalized_total=float((data+data*(l1+smooth))/est.loss_norm_D0),
                                       pose=pose_summary(theta)))
            report['candidate_poses_on_fixed_initial_prior_image'] = candidates
        snapshot(0)
        opt = est._opt()
        start = time.perf_counter()
        for step in range(1, 201):
            opt.zero_grad(set_to_none=True)
            theta = est._theta()
            views = torch.randperm(est.V, device=est.device, generator=est._vgen)[:est.views_per_iter]
            pred = est._project(image, theta, views)
            data = scale_invariant_data_term(pred, y_meas[views])
            objective = normalized_clinical_objective(data, theta, est.loss_norm_D0)
            objective.backward()
            opt.step()
            est.optimizer_steps += 1
            if step in CHECK_STEPS:
                snapshot(step)
        est.refine_calls += 1
        report.update(status='diagnostic_complete', elapsed_refinement_seconds=time.perf_counter()-start,
                      estimator_config=est.diagnostic_config(), stopped_before_first_cg_tv=True)
        torch.save({name: p.detach().cpu() for name, p in parameters}, out / 'final_net_state.pt')
        save_json(out / 'diagnostic.json', report)
        raise DiagnosticComplete()

    def make_estimator(name, *a, **kw):
        if name != 'net' or 'est' in state:
            raise RuntimeError('Expected one scan-specific clinical network.')
        est = ClinicalHashEstimator(*a, **kw)
        state['est'] = est
        est.refine_global = lambda *a, **kw: diagnose(est, *a, **kw)
        return est

    posterior.build_world = build_world
    posterior.make_estimator = make_estimator
    posterior.fm_predict = predict
    original_argv = sys.argv
    sys.argv = [str(module_path), *options]
    try:
        posterior.main()
    except DiagnosticComplete:
        pass
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        save_json(out / 'diagnostic.json', report)
        raise
    finally:
        sys.argv = original_argv
    if report['status'] != 'diagnostic_complete' or [x['optimizer_step'] for x in report['snapshots']] != list(CHECK_STEPS):
        raise RuntimeError('The requested diagnostic checkpoints were not all collected.')
    print(json.dumps(dict(status=report['status'], report=str(out / 'diagnostic.json'))), flush=True)


if __name__ == '__main__':
    main()
