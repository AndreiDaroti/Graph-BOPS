"""Training and whole-circuit inference. No rewrite or target is visible to the sampler."""
from __future__ import annotations

import base64
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge import Bridge
from .graph import GraphEncoder
from .model import Model
from .quantum import Circuit, decode, embed, from_tokens, tokens, verify


@dataclass
class System:
    model: Model
    encoder: GraphEncoder | None
    bridge: Bridge
    spec: dict

    @classmethod
    def new(cls, mode, width, graph_dim, seed, steps=256):
        if mode not in {"off", "wire", "safe", "shuffled", "capacity"}:
            raise ValueError(f"unknown graph mode {mode}")
        spec = dict(mode=mode, width=width, graph_dim=graph_dim, seed=seed, steps=steps)
        encoder = None if mode == "off" else GraphEncoder(graph_dim, seed + 1000, mode)
        return cls(Model(width, seed, graph_dim if encoder else 0), encoder, Bridge(steps), spec)

    @property
    def params(self):
        return {**self.model.params, **(self.encoder.params if self.encoder else {})}

    def save(self, path):
        np.savez_compressed(path, specification=json.dumps(self.spec), **self.params)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as stored:
            system = cls.new(**json.loads(str(stored["specification"])))
            if set(stored.files) != set(system.params) | {"specification"}:
                raise ValueError("checkpoint parameter names disagree with architecture")
            for name, param in system.params.items():
                w = stored[name]
                if w.shape != param.shape or not np.isfinite(w).all():
                    raise ValueError(f"invalid checkpoint tensor {name}")
                param[...] = w
        return system


class Adam:
    """Adam with global norm clipping. Update arrays in place to retain parameter identity."""
    def __init__(self, params, lr):
        self.params, self.lr = params, lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.step = 0

    def update(self, grads):
        if set(grads) != set(self.params):
            raise ValueError("incomplete or extraneous gradient")
        norm = np.sqrt(sum(np.square(g).sum() for g in grads.values()))
        if not np.isfinite(norm):
            raise FloatingPointError("nonfinite gradient")
        self.step += 1
        scale = 1 / max(float(norm), 1.)
        for k, p in self.params.items():
            g = grads[k] * scale
            self.m[k] *= .9
            self.m[k] += .1 * g
            self.v[k] *= .999
            self.v[k] += .001 * g**2
            mhat = self.m[k] / (1 - .9**self.step)
            vhat = self.v[k] / (1 - .999**self.step)
            p -= self.lr * mhat / (np.sqrt(vhat) + 1.e-8)
        return float(norm)


def train(system, pairs, cfg, seed):
    depth = cfg["depth"]
    src = np.stack([embed(tokens(p.source, depth)) for p in pairs])
    tgt = np.stack([embed(tokens(p.target, depth)) for p in pairs])
    # Equal sample/step/noise draws across all model arms; encoder has its own RNG.
    rng = np.random.default_rng(seed + 10000)
    batch = cfg["batch_size"]
    opt = Adam(system.params, cfg["lr"])
    history = []
    start = perf_counter()
    for step in range(1, cfg["updates"] + 1):
        ids = rng.integers(len(pairs), size=batch)
        sources = [pairs[i].source for i in ids]
        x0, x1 = tgt[ids], src[ids]
        i = system.bridge.training_indices(batch, rng)
        xt = system.bridge.draw(x0, x1, i, rng)
        eps = system.bridge.target(xt, x0, i)
        graph = system.encoder
        ctx = graph.forward(sources, depth, training=True) if graph else None
        pred = system.model.forward(xt, x1, i / system.bridge.steps,
                                    system.bridge.sigma(i), ctx, training=True)
        # Match source-occupied span + next 16 columns. pad never receives a graph node.
        widths = np.minimum(depth, [s.depth + 16 for s in sources])
        mask = (np.arange(depth)[None, :] < widths[:, None])[:, None, :, None]
        error = (pred - eps) * mask
        denominator = mask.sum() * error.shape[1] * error.shape[-1]
        loss = float(np.square(error).sum() / denominator)
        grads, dctx = system.model.backward(2 * error / denominator)
        gnorm = 0.
        if graph:
            ggrads = graph.backward(dctx)
            gnorm = float(np.sqrt(sum((g*g).sum() for g in ggrads.values())))
            grads.update(ggrads)
        norm = opt.update(grads)
        history.append(dict(step=step, loss=loss, grad_norm=norm, graph_grad_norm=gnorm,
                            elapsed_s=perf_counter()-start))
    return history


def classify(source, grid):
    """Every well-formed generation is verified, including ties, to count failure modes."""
    try:
        proposal = from_tokens(grid)
    except ValueError:
        return "invalid", None
    try:
        verdict = verify(source, proposal)
    except TimeoutError:
        verdict = "timeout"
    if verdict != "equivalent":
        if verdict not in {"inequivalent", "unknown", "timeout"}:
            raise ValueError(f"unrecognized verifier verdict {verdict!r}")
        return verdict, proposal
    return ("improved" if proposal.size < source.size else "non_improving"), proposal


@dataclass
class Generation:
    circuit: Circuit
    attempts: list[dict]
    times: dict


def optimize(system, source, depth, nfe, candidates, seed):
    """A single source; several independent chains share evaluation-only graph features."""
    if candidates < 1:
        raise ValueError("candidates must be positive")
    start = perf_counter()
    grid = tokens(source, depth)
    x1 = np.broadcast_to(embed(grid), (candidates, *grid.shape, 9))
    ctx = None
    ctx_start = perf_counter()
    if system.encoder:
        ctx = system.encoder.forward([source], depth, training=False)
        ctx = np.broadcast_to(ctx, (candidates, *ctx.shape[1:]))
    ctx_s = perf_counter() - ctx_start if system.encoder else 0.
    def predict(xt, t, sigma):
        return system.model.forward(xt, x1, t, sigma, ctx, training=False)
    begin = perf_counter()
    final = system.bridge.sample(x1, predict, nfe, np.random.default_rng(seed))
    sampling_s = perf_counter() - begin
    grids = decode(final)
    best = source
    attempts = []
    begin = perf_counter()
    for k, candidate in enumerate(grids):
        verify_start = perf_counter()
        status, prop = classify(source, candidate)
        verify_s = perf_counter() - verify_start
        packed = base64.b64encode(zlib.compress(candidate.astype("int8").tobytes())).decode("ascii")
        attempts.append(dict(candidate=k, outcome=status, gates=None if prop is None else prop.size,
                             depth=None if prop is None else prop.depth,
                             grid_zlib_b64=packed, parse_verify_s=verify_s))
        if status == "improved" and (prop.size, prop.depth) < (best.size, best.depth):
            best = prop
    return Generation(best, attempts, dict(context_s=ctx_s, sampling_s=sampling_s,
                      verify_and_parse_s=perf_counter()-begin, total_s=perf_counter()-start,
                      batched_network_calls=nfe, candidate_nfe=nfe*candidates))
