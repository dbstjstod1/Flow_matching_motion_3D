"""Audit saved clinical Hash-INR states on CPU without changing any parameters.

This reconstructs the tiny-cuda-nn 2D hash-grid forward pass from the saved
parameter table and evaluates the saved PyTorch MLP. The reconstruction follows
the installed common_device.h indexing and coordinate convention. Native CUDA
half-precision interpolation accumulation is not reproduced bit for bit; both
float32 parameters and half-rounded parameters/output are evaluated, and their
feature statistics are compared with the native diagnostic measurements.

Example:
  python scripts/replay_clinical_hash_state_cpu.py --diagnostic /path/to/v00
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_encoder(params: torch.Tensor, n_views: int, *, half_round: bool):
    """CPU reconstruction for the frozen L8, F2, base16, scale1.5 HashGrid."""
    params = params.detach().cpu().float()
    if half_round:
        params = params.half().float()
    coordinates = torch.stack([
        torch.arange(n_views).float() / max(n_views - 1, 1),
        torch.zeros(n_views),
    ], dim=1)
    features, layouts = [], []
    offset = 0
    for level in range(8):
        scale = 16 * 1.5 ** level - 1
        resolution = math.ceil(scale) + 1
        entries = min(2 ** 15, ((resolution * resolution + 7) // 8) * 8)
        table = params[offset * 2:(offset + entries) * 2].reshape(entries, 2)
        layouts.append(dict(level=level, scale=scale, resolution=resolution,
                            entries=entries, parameter_offset=offset * 2))
        offset += entries
        position = coordinates * scale + 0.5
        lower = position.floor().long()
        fraction = position - lower
        encoded = torch.zeros(n_views, 2)
        for dx in (0, 1):
            for dy in (0, 1):
                ix, iy = lower[:, 0] + dx, lower[:, 1] + dy
                index = (ix + resolution * iy if resolution ** 2 <= entries
                         else ix ^ (iy * 2654435761))
                weight = ((fraction[:, 0] if dx else 1 - fraction[:, 0]) *
                          (fraction[:, 1] if dy else 1 - fraction[:, 1]))
                encoded += weight[:, None] * table[index % entries]
        features.append(encoded.half().float() if half_round else encoded)
    if offset * 2 != params.numel():
        raise ValueError('Saved encoder table does not match the frozen L8 layout.')
    return torch.cat(features, dim=1), layouts


def feature_summary(features):
    return dict(unique_rows=int(torch.unique(features, dim=0).shape[0]),
                mean_std_across_views=float(features.std(0, unbiased=False).mean()),
                maximum_peak_to_peak=float((features.amax(0)-features.amin(0)).max()),
                peak_to_peak_per_channel=(features.amax(0)-features.amin(0)).tolist())


def replay_mlp(features, state, *, dtype):
    value = features.to(dtype)
    layers = []
    for index in (0, 2, 4, 6, 8):
        value = (value @ state[f'mlp.{index}.weight'].to(dtype).T +
                 state[f'mlp.{index}.bias'].to(dtype))
        layers.append(dict(
            module=f'mlp.{index}', preactivation_min=float(value.min()),
            preactivation_max=float(value.max()),
            channels_positive_for_any_view=int((value > 0).any(0).sum()),
            channels_positive_for_every_view=int((value > 0).all(0).sum()),
            views_with_any_positive_channel=int((value > 0).any(1).sum()),
            positive_fraction=float((value > 0).double().mean()),
        ))
        if index != 8:
            value = value.relu()
    return layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = args.diagnostic.resolve()
    destination = args.out or folder / 'cpu_state_audit.json'
    if destination.exists():
        raise RuntimeError(f'Refusing to overwrite an existing audit: {destination}')
    source = folder / 'diagnostic.json'
    diagnostic = json.loads(source.read_text())
    if diagnostic['status'] != 'diagnostic_complete' or diagnostic['split'] != 'val':
        raise ValueError('Expected a completed validation diagnostic.')
    samples_path = folder / 'theta_samples.pt'
    samples = torch.load(samples_path, map_location='cpu', weights_only=True)
    final_step = max(samples)
    report = dict(
        schema='cq500.clinical_hash.cpu_state_audit.v1', device='cpu',
        patient_index=diagnostic['patient_index'],
        diagnostic_sha256=sha(source), theta_samples_sha256=sha(samples_path),
        replay_source_sha256=sha(Path(__file__)),
        limitations=(
            'CPU encoder interpolation follows tiny-cuda-nn dense/coherent-prime '
            'indexing, 8-entry level alignment, and coordinate*scale+0.5. Native '
            'CUDA half interpolation and FMA are not reproduced bit for bit. '
            'Feature-statistic residuals are reported, not treated as exact '
            'per-view feature validation. Saved MLP weights are replayed in '
            'both float32 and float64 to separate a robust negative ReLU '
            'preactivation margin from arithmetic underflow. This audit '
            'identifies the final-state mechanism, not its causal optimizer term.'
        ),
        states=[],
    )
    for filename, step in [('initial_net_state.pt', 0),
                           ('final_net_state.pt', final_step)]:
        path = folder / filename
        state = torch.load(path, map_location='cpu', weights_only=True)
        saved = next(x for x in diagnostic['snapshots'] if x['optimizer_step'] == step)
        theta = samples[step].float()
        bias = state['mlp.8.bias'].float()
        bounds = bias.new_tensor([10.] * 3 + [math.radians(10)] * 3)
        bias_only_theta = bias.tanh() * bounds
        record = dict(
            filename=filename, optimizer_step=step, sha256=sha(path),
            native_encoder=saved['encoder'], native_pose=saved['pose'],
            head_weight_norm=float(state['mlp.8.weight'].double().norm()),
            saved_theta_equals_bounded_head_bias=torch.equal(theta, bias_only_theta.expand_as(theta)),
            maximum_saved_theta_difference_from_head_bias=float((theta-bias_only_theta).abs().max()),
            encoder_parameter_range=[float(state['enc.params'].min()), float(state['enc.params'].max())],
            replays=[],
        )
        for half_round in (False, True):
            features, layout = replay_encoder(state['enc.params'], theta.shape[0], half_round=half_round)
            stats = feature_summary(features)
            native = saved['encoder']
            residual = dict(
                mean_std_absolute_difference=abs(stats['mean_std_across_views']-native['mean_std_across_views']),
                maximum_peak_to_peak_absolute_difference=abs(stats['maximum_peak_to_peak']-native['maximum_peak_to_peak']),
                maximum_channel_peak_to_peak_absolute_difference=max(
                    abs(a-b) for a, b in zip(stats['peak_to_peak_per_channel'], native['peak_to_peak_per_channel'])),
            )
            record['replays'].append(dict(
                encoder_precision='half-rounded parameters/output' if half_round else 'float32 parameters/output',
                encoder=stats, native_statistic_residual=residual,
                mlp_float32=replay_mlp(features, state, dtype=torch.float32),
                mlp_float64=replay_mlp(features, state, dtype=torch.float64),
            ))
        report['hash_grid_layout'] = layout
        report['states'].append(record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(destination)
    for state in report['states']:
        layer = state['replays'][1]['mlp_float64'][3]
        print(f"step {state['optimizer_step']}: final-hidden maximum {layer['preactivation_max']:.9g}, "
              f"active channels {layer['channels_positive_for_any_view']}/64, "
              f"saved theta equals head bias: {state['saved_theta_equals_bounded_head_bias']}")


if __name__ == '__main__':
    main()
