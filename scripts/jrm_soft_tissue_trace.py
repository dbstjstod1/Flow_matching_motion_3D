"""Passive prior/proximal image observations; no sampler state or RNG changes."""
from pathlib import Path
import time
import torch

SELECTED_STEPS = (0, 9, 24, 49, 74, 89, 98, 99)


def with_soft_tissue_trace(base, directory, selected_steps=SELECTED_STEPS):
    directory = Path(directory)

    class ObservedPrior(base):
        def sample(self, *args, **kwargs):
            directory.mkdir(parents=True, exist_ok=True)
            if list(directory.glob('step_*.pt')):
                raise RuntimeError(f'Prior/proximal trace already exists: {directory}')
            self.diag_step = 0
            self.diag_seconds = 0.
            original = self.model_inference

            def observed(xt, t):
                prediction = original(xt, t)
                self.diag_t = int(t)
                if self.diag_step in selected_steps:
                    start = time.perf_counter()
                    with torch.no_grad():
                        self.diag_input = self.operator.transposed_transform(xt).detach().cpu().clone()
                    self.diag_seconds += time.perf_counter() - start
                return prediction

            self.model_inference = observed
            try:
                return super().sample(*args, **kwargs)
            finally:
                self.model_inference = original

        def prox_step(self, x0, thetas, b, x0_model, gamma, iteration):
            if self.diag_step in selected_steps:
                start = time.perf_counter()
                with torch.no_grad():
                    previous = self.operator.transposed_transform(x0).detach().cpu().clone()
                    prediction = self.operator.transposed_transform(x0_model).detach().cpu().clone()
                self.diag_seconds += time.perf_counter() - start
            result = super().prox_step(x0=x0, thetas=thetas, b=b, x0_model=x0_model,
                                       gamma=gamma, iteration=iteration)
            if self.diag_step in selected_steps:
                start = time.perf_counter()
                with torch.no_grad():
                    proximal = self.operator.transposed_transform(result).detach().cpu().clamp(-1, 1)
                path = directory / f'step_{self.diag_step:03d}.pt'
                torch.save(dict(step=self.diag_step, diffusion_time=self.diag_t,
                    input_normalized=self.diag_input, previous_proximal_normalized=previous,
                    prior_prediction_normalized=prediction, proximal_normalized=proximal,
                    gamma=float(gamma), image_updates=int(iteration),
                    orientation='measurement-frame image domain; prior z-flip already undone',
                    previous_proximal_valid=self.diag_step > 0,
                    cumulative_prior_trace_seconds=self.diag_seconds), path)
                self.diag_seconds += time.perf_counter() - start
                del self.diag_input
            self.diag_step += 1
            return result

    return ObservedPrior
