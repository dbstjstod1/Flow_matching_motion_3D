"""CPU checks for the independent-pose ablation (no dataset or GPU required)."""
from pathlib import Path
from types import MethodType, SimpleNamespace
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from fm3d.motion_estimation import make_estimator
from fm3d.motion_net import motion6_to_params


def estimator():
    e = make_estimator('direct_bounded', SimpleNamespace(n_views=12, du=1.),
                       None, None, None, 'cpu', loss='l2', views_per_iter=4, lr=.01)
    # Analytic toy observation with all six components observable, in comparable units.
    def project(self, image, theta, views=None):
        th = theta if views is None else theta[views]
        scale = th.new_tensor([15.] * 3 + [torch.pi * 8 / 180] * 3)
        return (th / scale).reshape(-1, 2, 3)
    e._project = MethodType(project, e)
    return e


def main():
    a, b = estimator(), estimator()
    assert a.smooth_w == 0 and torch.count_nonzero(a.current_params()) == 0
    target_raw = torch.linspace(-.4, .4, 72).reshape(12, 6)
    target = target_raw.tanh().reshape(12, 2, 3)
    # Splitting calls must preserve both Adam moments and the view-sampling stream.
    a.refine_global(None, target, iters=150)
    a.refine_global(None, target, iters=150)
    b.refine_global(None, target, iters=300)
    assert torch.equal(a.current_params(), b.current_params())
    assert (a._project(None, a.current_params()) - target).square().mean() < 1e-6
    assert torch.allclose(a.current_params(), motion6_to_params(a.raw))
    # A view's raw parameters must have no influence on other views' poses.
    a.raw.grad = None
    a._theta()[4].sum().backward()
    assert a.raw.grad[4].abs().min() > 0
    assert torch.count_nonzero(a.raw.grad[:4]) == 0
    assert torch.count_nonzero(a.raw.grad[5:]) == 0
    with torch.no_grad():
        a.raw.fill_(100)
    assert a.current_params()[:, :3].max() <= 15
    assert a.current_params()[:, 3:].max() <= torch.pi * 8 / 180 + 1e-7
    legacy = make_estimator('direct', SimpleNamespace(n_views=12, du=1.),
                            None, None, None, 'cpu')
    assert legacy.smooth_w == .01 and legacy.lr0 == .3
    print('PASS: bounds, zero initialization, independent views, convergence, warm starts, legacy defaults')


if __name__ == '__main__':
    main()
