"""Motion-compensated ordered-subsets ADMM on a rigid FM endpoint in attenuation units."""

import math

import torch

from .rigid_motion import params_to_Pmot
from .tv import div_adjoint_3d, grad_forward_3d, shrink

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:                                             # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _os_update_kernel(point_ptr, step_ptr, x_ptr, constant_ptr, inverse_ptr,
                          N, D, H, W, scale, rho, wz, wy, wx, c,
                          BLOCK: tl.constexpr):
        """One ordered-subsets image update and its Nesterov extrapolation, in one volume pass.

            new   = point + (scale*step + constant - rho*(D^T D point) - rho*point) * inverse
            step  <- new                              (the new iterate, written in place)
            x     <- new + c*(new - x)                (the next extrapolation point, in place)

        D^T D is the 7-point graph Laplacian of the forward difference with its exact
        boundary rows (a missing neighbour contributes nothing), weighted 1/h^2 per axis:
        the same operator as `div_adjoint_3d(grad_forward_3d(.))`. `point` is only read, so
        the stencil never sees a value written by this pass.
        """
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = p < N
        HW = H * W
        z = p // HW
        rem = p - z * HW
        y = rem // W
        x = rem - y * W
        centre = tl.load(point_ptr + p, mask=mask, other=0.0)
        lap = tl.zeros((BLOCK,), dtype=tl.float32)
        m = mask & (z > 0)
        lap += wz * tl.where(m, centre - tl.load(point_ptr + p - HW, mask=m, other=0.0), 0.0)
        m = mask & (z < D - 1)
        lap += wz * tl.where(m, centre - tl.load(point_ptr + p + HW, mask=m, other=0.0), 0.0)
        m = mask & (y > 0)
        lap += wy * tl.where(m, centre - tl.load(point_ptr + p - W, mask=m, other=0.0), 0.0)
        m = mask & (y < H - 1)
        lap += wy * tl.where(m, centre - tl.load(point_ptr + p + W, mask=m, other=0.0), 0.0)
        m = mask & (x > 0)
        lap += wx * tl.where(m, centre - tl.load(point_ptr + p - 1, mask=m, other=0.0), 0.0)
        m = mask & (x < W - 1)
        lap += wx * tl.where(m, centre - tl.load(point_ptr + p + 1, mask=m, other=0.0), 0.0)
        step = tl.load(step_ptr + p, mask=mask, other=0.0)
        new = centre + (scale * step + tl.load(constant_ptr + p, mask=mask, other=0.0)
                        - rho * lap - rho * centre) * tl.load(inverse_ptr + p, mask=mask, other=0.0)
        old = tl.load(x_ptr + p, mask=mask, other=0.0)
        tl.store(step_ptr + p, new, mask=mask)
        tl.store(x_ptr + p, new + c * (new - old), mask=mask)


class RigidEndpointADMM:
    """One image/TV/positivity sweep per endpoint, with shared split and dual variables.

    On a CUDA acquisition the subset sweep runs on fused kernels: the data residual is formed
    inside the forward ray pass (`triton_leap_grad.leap_forward_residual`), and the image
    update with its extrapolation is one pass over the volume (`_os_update_kernel`). The
    statements are those of the reference path below, which serves every other operator;
    the results differ at rounding level and by the forward transcription's ~1e-4.
    """

    rho = 10.0
    tv_weight = 0.003
    passes = 3

    def __init__(self, gen, y, passes=None):
        if y.ndim != 3 or len(y) == 0 or len(gen.P_nom) != len(y):
            raise ValueError("Expected one measured detector image per nominal projection matrix")
        if passes is not None:
            if type(passes) is not int or passes < 1:
                raise ValueError("passes must be a positive integer")
            self.passes = passes
        self.gen = gen
        self.y = y
        self.spacing = (gen.dz, gen.dy, gen.dx)
        n = min(10, len(y))
        # Golden-section ordering spreads successive subsets around the orbit.
        stride = min((s for s in range(1, n) if math.gcd(s, n) == 1),
                     key=lambda s: abs(s - 0.618 * n), default=1)
        self.subsets = [slice((k * stride) % n, None, n) for k in range(n)]
        self.inverse_majorizer = None
        self.splits = None
        self.fused = bool(HAVE_TRITON and y.is_cuda and hasattr(gen, "u_coords")
                          and gen.dx == gen.dy == gen.dz and gen.shape[1] == gen.shape[2])
        if self.fused:
            u, v = gen.u_coords, gen.v_coords
            self._detector = dict(du=float(u[1] - u[0]), dv=float(v[1] - v[0]))
            self._offsets = (float(u[0] + u[-1]) * 0.5, float(v[0] + v[-1]) * 0.5)
            # Strided views of y are not contiguous; the kernel reads each subset every pass.
            self._observations = [y[rows].contiguous() for rows in self.subsets]

    def _gradient(self, x):
        return tuple(g if h == 1 else g.div_(h)
                     for g, h in zip(grad_forward_3d(x), self.spacing))

    def _transpose(self, gradients, shape):
        gz, gy, gx = (g if h == 1 else g / h for g, h in zip(gradients, self.spacing))
        return div_adjoint_3d(gz, gy, gx, shape)

    def _sweep_reference(self, endpoint, subsets, constant):
        x = point = endpoint
        t = 1.0
        for _ in range(self.passes):
            for P, observations in subsets:
                residual = observations[None] - self.gen.project(point[None, None], P)
                update = self.gen.adjoint(residual, P)[0, 0].div_(len(observations))
                update.add_(constant).sub_(point, alpha=self.rho)
                update.sub_(self._transpose(self._gradient(point), point.shape), alpha=self.rho)
                next_x = point + update.mul_(self.inverse_majorizer)
                next_t = (1 + math.sqrt(1 + 4 * t * t)) / 2
                point = next_x + ((t - 1) / next_t) * (next_x - x)
                x, t = next_x, next_t
        return x

    def _sweep_fused(self, endpoint, matrices, constant):
        from .triton_leap_grad import _arrays32, leap_forward_residual, stack_transposed

        D, H, W = endpoint.shape
        n_voxels, block = endpoint.numel(), 1024
        grid = (triton.cdiv(n_voxels, block),)
        weights = tuple(float(h) ** -2 for h in self.spacing)
        # One fp64 decomposition for all views; each subset takes its rows.
        arrays = _arrays32(matrices, *self._offsets)
        geometry = [(matrices[rows][None].contiguous(), tuple(a[rows].contiguous() for a in arrays))
                    for rows in self.subsets]
        inverse = self.inverse_majorizer.contiguous()
        constant = constant.contiguous()
        point = endpoint.contiguous()
        x = point.clone()
        t = 1.0
        for _ in range(self.passes):
            for (P, arrays), observations in zip(geometry, self._observations):
                residual = leap_forward_residual(stack_transposed(point), observations, arrays,
                                                 D=D, H=H, W=W, dx=self.gen.dx, dz=self.gen.dz,
                                                 **self._detector)
                step = self.gen.adjoint(residual[None], P)[0, 0].contiguous()
                next_t = (1 + math.sqrt(1 + 4 * t * t)) / 2
                _os_update_kernel[grid](point, step, x, constant, inverse, n_voxels, D, H, W,
                                        1. / len(observations), float(self.rho), *weights,
                                        (t - 1) / next_t, BLOCK=block)
                # step now holds the new iterate and x the next extrapolation point.
                x, point, t = step, x, next_t
        return x

    @torch.no_grad()
    def __call__(self, endpoint, theta):
        if endpoint.shape != tuple(self.gen.shape) or theta.shape != (len(self.y), 6):
            raise ValueError("Expected a reconstruction-grid endpoint and six rigid parameters per view")
        # Use the newly fitted geometry for every forward and backprojection at this endpoint.
        matrices = params_to_Pmot(theta, self.gen.P_nom)
        if self.inverse_majorizer is None:
            ones = torch.ones_like(endpoint)[None, None]
            diagonal = torch.zeros_like(endpoint)
            for rows in self.subsets:
                P = matrices[rows][None].contiguous()
                diagonal.add_(self.gen.adjoint(self.gen.project(ones, P), P)[0, 0])
            diagonal.div_(len(self.y)).add_(self.rho * (1 + 4 * sum(h**-2 for h in self.spacing)))
            if not torch.isfinite(diagonal).all() or (diagonal <= 0).any():
                raise RuntimeError("Invalid ordered-subsets diagonal preconditioner")
            self.inverse_majorizer = diagonal.reciprocal_()

        if self.splits is None:
            d = self._gradient(endpoint)
            u = tuple(torch.zeros_like(g) for g in d)
            q, v = endpoint.clamp_min(0), torch.zeros_like(endpoint)
        else:
            d, u, q, v = self.splits
        constant = self._transpose(tuple(di - ui for di, ui in zip(d, u)), endpoint.shape)
        constant.add_(q).sub_(v).mul_(self.rho)

        if self.fused:
            x = self._sweep_fused(endpoint, matrices, constant)
        else:
            subsets = [(matrices[rows][None].contiguous(), self.y[rows]) for rows in self.subsets]
            x = self._sweep_reference(endpoint, subsets, constant)

        gradient = self._gradient(x)
        new_d = tuple(shrink(g + ui, self.tv_weight / self.rho) for g, ui in zip(gradient, u))
        shifted = x + v
        new_q = shifted.clamp_min(0)
        if not torch.isfinite(shifted).all():
            raise RuntimeError("Nonfinite rigid endpoint correction")
        new_u = tuple(ui + (g - di) for ui, g, di in zip(u, gradient, new_d))
        self.splits = (new_d, new_u, new_q, shifted - new_q)
        return new_q
