"""A miniature, CPU-trainable source-conditioned diffusion transformer.

One time-pair reduction, one single-head transformer block and one gated
skip replace the paper's five scales and 40 blocks. There are no learned
qubit identities, rotary embeddings, depthwise convolutions or adaLN.
The graph input is an optional source-only grid at the finest scale.
"""
from __future__ import annotations

import numpy as np


def _weight_grad(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Adjoint for a shared last-axis projection y = x @ W."""
    return x.reshape(-1, x.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])


def _group(x: np.ndarray, size: int) -> np.ndarray:
    """(B, Q, T, C) -> (B, groups, Q * size, C). T must be padded."""
    b, q, steps, c = x.shape
    return x.reshape(b, q, -1, size, c).swapaxes(1, 2).reshape(b, -1, q * size, c)


def _ungroup(x: np.ndarray, q: int) -> np.ndarray:
    b, groups, n, c = x.shape
    return x.reshape(b, groups, q, n // q, c).swapaxes(1, 2).reshape(b, q, -1, c)


def _attention(h: np.ndarray, weight: np.ndarray):
    """Attend across all wires in contiguous groups of at most eight pairs."""
    b, wires, steps, c = h.shape
    size = min(steps, 8)
    pad = -steps % size
    qkv = h @ weight
    if pad:
        qkv = np.pad(qkv, ((0, 0), (0, 0), (0, pad), (0, 0)))
    q, k, v = np.split(_group(qkv, size), 3, axis=-1)
    scores = (q @ k.swapaxes(-2, -1)) / np.sqrt(c)
    if pad:
        # Mask synthetic keys in the final group for every qubit.
        scores[:, -1].reshape(b, wires * size, wires, size)[..., -pad:] = -np.inf
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    mixed = _ungroup(probs @ v, wires)[:, :, :steps]
    return mixed, (q, k, v, probs, size, pad)


def _attention_grad(dmixed: np.ndarray, cache) -> np.ndarray:
    q, k, v, probs, size, pad = cache
    _, wires, steps, c = dmixed.shape
    if pad:
        dmixed = np.pad(dmixed, ((0, 0), (0, 0), (0, pad), (0, 0)))
    dz = _group(dmixed, size)
    dv = probs.swapaxes(-2, -1) @ dz
    dp = dz @ v.swapaxes(-2, -1)
    ds = probs * (dp - (dp * probs).sum(axis=-1, keepdims=True)) / np.sqrt(c)
    dq = ds @ k
    dk = ds.swapaxes(-2, -1) @ q
    return _ungroup(np.concatenate((dq, dk, dv), axis=-1), wires)[:, :, :steps]


class Model:
    """Predict epsilon from continuous grid inputs and normalized bridge time.

    All weights are float64. The shared backbone is initialized first so that
    changing graph_dim leaves all shared parameters identical for a given seed.
    A training forward records one tape for backward. Inference leaves it intact.
    """

    def __init__(self, width: int, seed: int, graph_dim: int = 0):
        if width <= 0 or graph_dim < 0:
            raise ValueError("width must be positive and graph_dim nonnegative")
        self.width = w = width
        self.graph_dim = graph_dim
        self._tape = None
        rng = np.random.default_rng(seed)

        def matrix(n, m, scale=1.0):
            return rng.standard_normal((n, m)) * (scale / np.sqrt(n))

        self.params = {
            "input": matrix(18, w),
            "time": matrix(4, w, 0.4),
            "down": matrix(2*w, 2*w),
            "qkv": matrix(2*w, 6*w),
            "mix": matrix(2*w, 2*w),
            "ff": matrix(2*w, 2*w),
            "up": matrix(2*w, 2*w),
            "skip": np.ones(w),
            "decode": matrix(w, w),
            "out": matrix(w, 9, 0.15),
            "bias": np.zeros(9),
        }
        if graph_dim:
            self.params["adapter"] = matrix(graph_dim, w)
            self.params["gamma"] = np.zeros(w)

    def forward(self, xt, x1, t, sigma, context=None, training=False):
        """Return (B,Q,D,9). t and forward standard deviation sigma are (B,)."""
        xt, x1, t, sigma = (np.asarray(a, dtype=np.float64) for a in (xt, x1, t, sigma))
        if xt.ndim != 4 or xt.shape != x1.shape or xt.shape[-1] != 9 or min(xt.shape) < 1:
            raise ValueError("xt and x1 must have matching nonempty shape (B,Q,D,9)")
        b, q, d, _ = xt.shape
        if t.shape != (b,) or sigma.shape != (b,):
            raise ValueError("t and sigma must have shape (B,)")
        if not np.isfinite(t).all() or not np.isfinite(sigma).all() or (sigma < 0).any():
            raise ValueError("expected finite times and finite nonnegative sigma")
        p = self.params
        x = np.concatenate((xt, x1), axis=-1)
        time = np.stack((t, np.sin(np.pi*t), np.cos(np.pi*t), np.ones(b)), axis=-1)
        pre = x @ p["input"] + (time @ p["time"])[:, None, None, :]
        projected = None
        if context is not None:
            context = np.asarray(context, dtype=np.float64)
            if not self.graph_dim or context.shape != (b, q, d, self.graph_dim):
                raise ValueError("expected enabled context of shape (B,Q,D,graph_dim)")
            projected = context @ p["adapter"]
            pre += projected * p["gamma"]
        fine = np.tanh(pre)
        padded = np.pad(fine, ((0, 0), (0, 0), (0, d % 2), (0, 0))) if d % 2 else fine
        pairs = padded.reshape(b, q, -1, 2*self.width)
        h = np.tanh(pairs @ p["down"])
        mixed, attn = _attention(h, p["qkv"])
        z = h + mixed @ p["mix"]
        ff = np.tanh(z @ p["ff"])
        coarse = z + ff
        up = (coarse @ p["up"]).reshape(padded.shape)[:, :, :d]
        merged = fine * p["skip"] + up
        decoded = np.tanh(merged @ p["decode"])
        if training:
            self._tape = (x, time, context, projected, fine, pairs, h, mixed, attn,
                          z, ff, coarse, merged, decoded)

        # A fixed Gaussian shrinkage prior centered at x1, variance 0.1,
        # adds a bounded epsilon skip. Unlike dividing by sigma, this goes
        # to zero near t=0 even when xt differs from x1 on edited cells.
        # It changes neither the epsilon target nor the bridge posterior.
        s = sigma[:, None, None, None]
        return s / (s*s + 0.1) * (xt - x1) + decoded @ p["out"] + p["bias"]

    def backward(self, dout):
        """Vector-Jacobian product for parameters and optional grid context.

        The caller supplies the derivative of its loss with respect to epsilon,
        including any masking and normalization. xt, x1, t and sigma are data.
        """
        if self._tape is None:
            raise RuntimeError("backward needs a fresh training forward")
        (x, time, context, projected, fine, pairs, h, mixed, attn,
         z, ff, coarse, merged, decoded) = self._tape
        dout = np.asarray(dout, dtype=np.float64)
        if dout.shape != fine.shape[:-1] + (9,):
            raise ValueError("dout must match the predicted epsilon grid")
        self._tape = None
        p, g = self.params, {}
        g["bias"] = dout.sum(axis=(0, 1, 2))
        g["out"] = _weight_grad(decoded, dout)
        du = (dout @ p["out"].T) * (1.0 - decoded**2)
        g["decode"] = _weight_grad(merged, du)
        dm = du @ p["decode"].T
        g["skip"] = (dm * fine).sum(axis=(0, 1, 2))
        d = fine.shape[2]
        dup = np.pad(dm, ((0, 0), (0, 0), (0, d % 2), (0, 0))) if d % 2 else dm
        dup = dup.reshape(coarse.shape)
        g["up"] = _weight_grad(coarse, dup)
        dc = dup @ p["up"].T
        df = dc * (1.0 - ff**2)
        g["ff"] = _weight_grad(z, df)
        dz = dc + df @ p["ff"].T
        g["mix"] = _weight_grad(mixed, dz)
        dqkv = _attention_grad(dz @ p["mix"].T, attn)
        g["qkv"] = _weight_grad(h, dqkv)
        dh = (dz + dqkv @ p["qkv"].T) * (1.0 - h**2)
        g["down"] = _weight_grad(pairs, dh)
        dpairs = dh @ p["down"].T
        dfine = dpairs.reshape(*fine.shape[:2], -1, self.width)[:, :, :d]
        dpre = (dfine + dm * p["skip"]) * (1.0 - fine**2)
        g["time"] = time.T @ dpre.sum(axis=(1, 2))
        g["input"] = _weight_grad(x, dpre)

        dcontext = None
        if context is not None:
            g["gamma"] = (dpre * projected).sum(axis=(0, 1, 2))
            dprojected = dpre * p["gamma"]
            g["adapter"] = _weight_grad(context, dprojected)
            dcontext = dprojected @ p["adapter"].T
        elif self.graph_dim:
            g["gamma"] = np.zeros_like(p["gamma"])
            g["adapter"] = np.zeros_like(p["adapter"])
        return g, dcontext
