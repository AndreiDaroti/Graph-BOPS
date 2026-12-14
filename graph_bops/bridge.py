"""Paired Gaussian bridge, BOPS equations (5)–(10). See reports/bridge_math.md."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

Predictor = Callable[[NDArray, NDArray, NDArray], NDArray]


def _integer(value: int) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _batch(x: ArrayLike) -> NDArray:
    a = np.asarray(x)
    if a.ndim == 0 or not a.size or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError('expected a nonempty batch of finite real values')
    return a.astype(np.result_type(a.dtype, np.float32), copy=False)


def _aligned(x: NDArray, y: NDArray) -> None:
    if x.shape != y.shape:
        raise ValueError(f'incompatible state shapes {x.shape} and {y.shape}')


class Bridge:
    """N variance increments, N+1 boundaries. Noise time zero is the optimized target."""

    def __init__(self, steps: int = 256):
        if not _integer(steps) or steps < 2 or steps % 2:
            raise ValueError('steps must be a positive even integer')
        self.steps = int(steps)
        # Section 4.4: beta_max = 12 on the full ramp before reflection.
        j = np.arange(steps)
        distance = np.minimum(j, steps - 1 - j) / (steps - 1)
        roots = 0.01 + distance * (np.sqrt(12.0 / steps) - 0.01)
        self._variance = np.r_[0., np.cumsum(roots**2)]

    def _at(self, indices: ArrayLike) -> NDArray:
        i = np.asarray(indices)
        if i.dtype.kind not in 'iu' or np.any(i < 0) or np.any(i > self.steps):
            raise ValueError(f'expected integer time indices in [0, {self.steps}]')
        return self._variance[i]

    def sigma(self, indices: ArrayLike) -> NDArray:
        """Forward standard deviation, distinct from the paired marginal's SD."""
        return np.sqrt(self._at(indices))

    def training_indices(self, batch_size: int, rng: Generator) -> NDArray:
        """Sample positive boundaries uniformly. Include the exact source state."""
        if not _integer(batch_size) or batch_size < 1:
            raise ValueError('expected a positive batch size')
        return rng.integers(1, self.steps + 1, size=batch_size)

    def _clock(self, indices: ArrayLike, x: NDArray) -> NDArray:
        v = self._at(indices)
        if v.shape != (len(x),):
            raise ValueError('one time index per batch item required')
        return v.reshape((len(x),) + (1,) * (x.ndim - 1))

    @staticmethod
    def _conditional(start: NDArray, end: NDArray, elapsed: NDArray | float,
                     total: float, rng: Generator) -> NDArray:
        """State after elapsed variance, conditioned on both ends of a span."""
        weight = elapsed / total
        scale = np.sqrt(elapsed * (1.0 - weight))
        dtype = np.result_type(start, end)
        a = np.asarray(weight, dtype=dtype)
        noise = rng.standard_normal(start.shape, dtype=np.float32 if dtype.itemsize == 4 else np.float64)
        return (1 - a) * start + a * end + np.asarray(scale, dtype=dtype) * noise

    def draw(self, x0: NDArray, x1: NDArray, indices: ArrayLike, rng: Generator) -> NDArray:
        """Sample x_t directly for a paired target x0 and source x1."""
        x0, x1 = _batch(x0), _batch(x1)
        _aligned(x0, x1)
        return self._conditional(x0, x1, self._clock(indices, x0), self._variance[-1], rng)

    def target(self, xt: NDArray, x0: NDArray, indices: ArrayLike) -> NDArray:
        """Epsilon regression target in equation (8)."""
        xt, x0 = _batch(xt), _batch(x0)
        _aligned(xt, x0)
        variance = self._clock(indices, xt)
        if np.any(variance == 0):
            raise ValueError('epsilon is undefined at the clean endpoint')
        return (xt - x0) / np.sqrt(variance).astype(np.result_type(xt, x0))

    def posterior(self, xt: NDArray, x0_hat: NDArray, t: int, s: int, rng: Generator) -> NDArray:
        """Equation (10) for any earlier boundary s, with eta = 1."""
        if not (_integer(t) and _integer(s) and 0 <= s < t <= self.steps):
            raise ValueError('posterior requires integer indices 0 <= s < t <= steps')
        xt, x0_hat = _batch(xt), _batch(x0_hat)
        _aligned(xt, x0_hat)
        if s == 0:
            return x0_hat
        return self._conditional(x0_hat, xt, self._variance[s], self._variance[t], rng)

    def sample(self, x1: NDArray, predict: Predictor, nfe: int, rng: Generator) -> NDArray:
        """Start at x1. The predictor closes over fixed source conditioning.

        predict(xt, normalized_time, forward_sd) receives two vectors of length B.
        Return the final continuous estimate for the caller to decode once.
        """
        if not _integer(nfe) or not 1 <= nfe <= self.steps:
            raise ValueError('denoiser evaluations must be in [1, steps]')
        path = np.rint(np.linspace(self.steps, 0, nfe + 1)).astype(int)
        xt = _batch(x1).copy()
        for t, s in zip(path, path[1:]):
            time = np.full(len(xt), t / self.steps, dtype=xt.dtype)
            sd = np.full(len(xt), self.sigma(t), dtype=xt.dtype)
            eps = _batch(predict(xt, time, sd))
            _aligned(xt, eps)
            x0_hat = xt - sd[0] * eps.astype(xt.dtype, copy=False)
            xt = self.posterior(xt, x0_hat, t, s, rng)
        return xt
