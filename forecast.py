"""Spectrum's forecast with exact weights and one pass over the stored features.

DiTSpectrumPatch skips some steps and extrapolates what the last block would have returned: a ridge regression on Chebyshev
polynomials over the step number, mixed with a straight line through the last two real steps. The result is a weighted sum of the
stored features, and the weights depend on nothing but step numbers. Spectrum computes it on the GPU with bfloat16 step positions
and coefficients, stops the GPU several times per step to do so, and needs ~7 ms. Here the weights are computed on the
processor in float64 and the sum is one or two launches in fp32: the same formula, closer to exact, ~0.5 ms, no waiting.

Only the forecaster objects of the running sampling are replaced (see `adopt`); Spectrum's own files, schedule and settings stay.
"""
import torch

from . import kernels as K


class Forecast:
    """Stands in for Spectrum's SpectrumPredictor(m, lam, w, ...)."""

    def __init__(self, m, lam, w, total_steps, window):
        self.m, self.lam, self.w, self.total, self.window = m, lam, w, total_steps, window
        self.t, self.h = [], []
        self.cheb = self  # Spectrum asks forecaster.cheb.t_buf.numel() for the number of stored steps

    @property
    def t_buf(self):
        return torch.empty(len(self.t))

    def update(self, t, h):
        assert not self.h or h.shape == self.h[0].shape, "Feature shape must remain constant"
        self.t.append(float(t))
        self.h.append(h.detach())
        del self.t[:-self.window], self.h[:-self.window]

    def _basis(self, t):
        tau = (2.0 * t / self.total - 1.0).reshape(-1, 1)
        cols = [torch.ones_like(tau), tau]
        for _ in range(2, self.m + 1):
            cols.append(2 * tau * cols[-1] - cols[-2])
        return torch.cat(cols[:self.m + 1], 1)

    def weights(self, t_star):
        t = torch.tensor(self.t, dtype=torch.float64)
        x = self._basis(t)
        a = x.T @ x + self.lam * torch.eye(x.shape[1], dtype=torch.float64)
        c = x @ torch.linalg.solve(a, self._basis(torch.tensor([t_star], dtype=torch.float64))[0])
        if self.w < 1.0 and len(self.t) >= 2:
            k = (t_star - self.t[-1]) / max(self.t[-1] - self.t[-2], 1e-8)
            line = torch.zeros_like(c)
            line[-1], line[-2] = 1 + k, -k
            c = (1 - self.w) * line + self.w * c
        return c.tolist()

    @torch.no_grad()
    def predict(self, t_star):
        return K.weighted_sum(self.weights(float(t_star)), [h if h.is_contiguous() else h.contiguous() for h in self.h])


class _Forecasters(dict):
    """Spectrum's dict of forecasters: what it puts in comes out as a Forecast with the same settings."""

    def __setitem__(self, key, f):
        cheb = getattr(f, "cheb", None)
        if type(f).__name__ == "SpectrumPredictor" and all(hasattr(cheb, a) for a in ("M", "K", "lam", "total_steps")) and hasattr(f, "w"):
            f = Forecast(cheb.M, cheb.lam, f.w, cheb.total_steps, cheb.K)
        super().__setitem__(key, f)


def adopt(final_layer):
    """Called at the start of every real step. Before the first one Spectrum has no forecasters yet."""
    state = final_layer.__dict__.get("_spectrum_state")
    if state is not None and type(getattr(state, "forecasters", None)) is dict and not state.forecasters:
        state.forecasters = _Forecasters()
