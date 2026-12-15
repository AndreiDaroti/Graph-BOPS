"""Independent checks for R1, including a separate dense reference simulator."""
from __future__ import annotations

import base64
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import unittest
import zlib
from unittest.mock import patch

import numpy as np

from graph_bops.bridge import Bridge
from graph_bops.data import make_dataset
from graph_bops.engine import System, optimize
from graph_bops.quantum import Circuit, Gate, embed, from_tokens, tokens, unitary, verify


def reference_operator(circuit, inputs=None):
    """Contract local matrices with named qubit axes, defaulting to a full basis."""
    q = circuit.n_qubits
    dim = 2**q
    mats = {
        "h": np.array([[1., 1.], [1., -1.]]) * 2**-0.5,
        "cx": np.eye(4)[[0, 1, 3, 2]],
    }
    for key, k in (("s", 2), ("sdg", -2), ("t", 1), ("tdg", -1)):
        mats[key] = np.diag([1., np.exp(1j * k * np.pi / 4)])
    if inputs is None:
        inputs = np.eye(dim, dtype=complex)
    state = inputs.reshape((2,) * q + (-1,))
    for g in circuit.gates:
        axes = [q - 1 - wire for wire in g.qubits]
        positions = list(range(len(axes)))
        front = np.moveaxis(state, axes, positions)
        transformed = mats[g.name] @ front.reshape(2**len(axes), -1)
        state = np.moveaxis(transformed.reshape(front.shape), positions, axes)
    return state.reshape(dim, -1)


def numeric_overlap(train, test):
    """Screen for unitary collisions up to phase and any three-wire relabeling."""
    train_ops = np.array([reference_operator(p.source) for p in train])
    test_ops = np.array([reference_operator(p.source) for p in test])
    assert train_ops.shape[1:] == test_ops.shape[1:] == (8, 8)
    pairs = set()
    for perm in itertools.permutations(range(3)):
        order = np.arange(8).reshape(2, 2, 2).transpose(perm).ravel()
        aligned = train_ops[:, order, :][:, :, order].reshape(len(train), -1)
        correlations = np.abs(aligned.conj() @ test_ops.reshape(len(test), -1).T) / 8.
        pairs.update(zip(*np.where(correlations > 1 - 1.e-11)))
    return pairs


def clock(i):
    """Closed form sum of the first i increments of the reflected ramp."""
    a = 0.01
    b = ((12 / 256)**0.5 - a) / 255
    def left(n):
        return n*a*a + a*b*n*(n-1) + b*b*n*(n-1)*(2*n-1)/6
    return left(i) if i <= 128 else 2*left(128) - left(256-i)


def gradient_residuals():
    """Differentiate one complete graph, scatter, adapter and denoiser objective."""
    rng = np.random.default_rng(4229)
    system = System.new("safe", 5, 4, 732)
    system.model.params["gamma"][:] = np.linspace(-.5, .6, 5)
    batch = make_dataset("train", 8, 55, 3, 17)
    pairs = [batch[i] for i in (4, 5, 7)]
    src = [p.source for p in pairs]
    x0 = np.stack([embed(tokens(p.target, 17)) for p in pairs]).astype(float)
    x1 = np.stack([embed(tokens(p.source, 17)) for p in pairs]).astype(float)
    steps = np.array([79, 130, 200])
    sd = np.array([clock(i)**.5 for i in steps])
    xt = system.bridge.draw(x0, x1, steps, rng)
    target = (xt - x0) / sd[:, None, None, None]

    def loss(training):
        context = system.encoder.forward(src, 17, training=training)
        pred = system.model.forward(xt, x1, steps / 256, sd, context, training=training)
        return pred - target

    residual = loss(True)
    grads, dc = system.model.backward(2 * residual / residual.size)
    grads.update(system.encoder.backward(dc))
    assert set(grads) == set(system.params)
    assert np.linalg.norm(grads["gnn.layer0.edge"]) > 1.e-7
    errors = {}
    for key, param in system.params.items():
        delta = rng.standard_normal(param.shape)
        delta /= np.linalg.norm(delta)
        original = param.copy()
        diff = 1.e-5
        param[...] = original + diff * delta
        right = np.square(loss(False)).mean()
        param[...] = original - diff * delta
        left = np.square(loss(False)).mean()
        param[...] = original
        errors[key] = abs((right - left) / (2 * diff) - np.sum(grads[key] * delta))
    return errors


def _screen(source):
    """Equal operators modulo wire permutation and phase have equal probe magnitudes.

    Distinct values separate pairs numerically. Agreement cannot prove equality.
    """
    vectors = []
    for a, b in ((.5, .8), (1.1, 1.5), (.86, .15)):
        bit = np.array([np.cos(a), np.sin(a) * np.exp(1j*b)])
        state = np.array([1.])
        for _ in range(source.n_qubits):
            state = np.kron(state, bit)
        vectors.append(state)
    inputs = np.array(vectors).T
    outputs = reference_operator(source, inputs)
    return np.abs(np.sum(inputs.conj() * outputs, axis=0))


def _reference_equivalence(a, b):
    left, right = reference_operator(a), reference_operator(b)
    phase = np.vdot(left, right) / len(left)
    return abs(abs(phase) - 1) < 1.e-10 and np.max(abs(right - phase*left)) < 1.e-10


def audit_study(folder, replay=False):
    """Recount budgets, validate every serialized selection, and recheck reductions.

    Run directly from a checked out project, with Python assertions enabled.
    """
    if not __debug__:
        raise RuntimeError("This audit requires assertions")
    root = Path(folder)
    cfg = json.loads((root/"config.json").read_text())
    manifest = json.loads((root/"manifest.json").read_text())
    assert Counter((r["mode"], r["seed"]) for r in manifest["runs"]) == Counter(
        itertools.product(cfg["modes"], cfg["seeds"]))
    all_samples = {}
    fingerprints = {}
    corpus_counts = {"train": "train_count", "test": "test_count", "cross_window": "cross_count"}
    for split, count_key in corpus_counts.items():
        path = root/"corpus"/(split + ".jsonl")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["dataset_sha256"][split]
        all_samples[split] = [json.loads(row) for row in path.read_text().splitlines()]
        assert len(all_samples[split]) == cfg[count_key]
        fingerprints[split] = []
        for ex in all_samples[split]:
            src = from_tokens(ex["source"])
            assert ex["metadata"]["source_gate_count"] == src.size
            assert ex["metadata"]["source_depth"] == src.depth
            assert ex["metadata"]["split"] == split
            fingerprints[split].append(_screen(src))
            if src.n_qubits == 3:
                assert _reference_equivalence(src, from_tokens(ex["target"]))
    separations = {}
    for split in ("test", "cross_window"):
        if not fingerprints[split]:
            continue
        if all_samples[split][0]["metadata"]["n_qubits"] != cfg["n_qubits"]:
            continue
        differences = np.abs(np.array(fingerprints["train"])[:, None] - np.array(fingerprints[split]))
        separations[split] = float(differences.max(axis=-1).min())
        assert separations[split] > 1.e-10, "Possible semantic collision requires individual review"
    expected = {(split, i) for split in ("test", "cross_window") for i in range(len(all_samples[split]))}
    counts = Counter()
    accepted = []
    first_losses = {}
    for run in manifest["runs"]:
        seed, mode = run["seed"], run["mode"]
        arm = root/f"{mode}-{seed}"
        assert hashlib.sha256((arm/"weights.npz").read_bytes()).hexdigest() == run["checkpoint_sha256"]
        def read_table(name):
            with (arm/(name + ".csv")).open() as f:
                return list(csv.DictReader(f))
        loss = read_table("loss")
        assert [int(r["step"]) for r in loss] == list(range(1, cfg["updates"] + 1))
        assert all(np.isfinite(float(r["loss"])) for r in loss)
        assert first_losses.setdefault(seed, loss[0]["loss"]) == loss[0]["loss"]
        cases = read_table("circuits")
        assert Counter((r["split"], int(r["idx"])) for r in cases) == Counter(expected)
        assert sum(int(r["improved"]) for r in cases) == run["improvements"]
        returned = [json.loads(r) for r in (arm/"returned.jsonl").read_text().splitlines()]
        assert Counter((r["split"], r["idx"]) for r in returned) == Counter(expected)
        returned = {(r["split"],r["idx"]): r for r in returned}
        model = System.load(arm/"weights.npz") if replay else None
        known = {}
        finalists = {}
        for r in read_table("attempts"):
            split, i, k = r["split"], int(r["idx"]), int(r["candidate"])
            src_grid = np.array(all_samples[split][i]["source"])
            raw = zlib.decompress(base64.b64decode(r["grid_zlib_b64"]))
            grid = np.frombuffer(raw, dtype=np.int8).reshape(src_grid.shape)
            assert (split, i, k) not in known
            known[split, i, k] = raw
            counts[r["outcome"]] += 1
            try:
                candidate = from_tokens(grid)
            except ValueError:
                assert r["outcome"] == "invalid"
                continue
            assert candidate.size == int(r["gates"]) and candidate.depth == int(r["depth"])
            assert r["outcome"] != "invalid"
            if r["outcome"] == "improved":
                src = from_tokens(src_grid)
                assert candidate.size < src.size and _reference_equivalence(src, candidate)
                score = (candidate.size, candidate.depth, k)
                if (split, i) not in finalists or score < finalists[split, i][0]:
                    finalists[split, i] = score, candidate
        assert set(known) == {(s,i,k) for s,i in expected for k in range(cfg["candidates"])}
        for r in cases:
            split, i = r["split"], int(r["idx"])
            ex = all_samples[split][i]
            result = returned[split, i]
            expected_seed = cfg["eval_seed"] + i + (100000 if split == "cross_window" else 0)
            assert result["sample_seed"] == expected_seed
            assert int(r["batched_network_calls"]) == cfg["nfe"]
            assert int(r["candidate_nfe"]) == cfg["nfe"] * cfg["candidates"]
            assert r["family"] == ex["metadata"]["family"]
            src, out = from_tokens(ex["source"]), from_tokens(result["returned"])
            assert (src.size, src.depth) == (int(r["source_gates"]), int(r["source_depth"]))
            assert (out.size, out.depth) == (int(r["output_gates"]), int(r["output_depth"]))
            assert (out.size < src.size) == bool(int(r["improved"]))
            assert out == finalists.get((split,i), (None, src))[1]
            if replay:
                generation = optimize(model, src, len(ex["source"][0]), cfg["nfe"],
                                      cfg["candidates"], expected_seed)
                assert generation.circuit == out
                for k, attempt in enumerate(generation.attempts):
                    grid = zlib.decompress(base64.b64decode(attempt["grid_zlib_b64"]))
                    assert known[split, i, k] == grid
            exact = result["returned"] == ex["target"]
            assert int(exact) == int(r["exact_target_grid"])
            if out.size < src.size:
                accepted.append((mode, seed, split, i, r["family"], exact))
    return {"probe_min_separation": separations, "attempts": dict(counts),
            "returns": len(expected)*len(manifest["runs"]), "reductions": accepted}


class IndependentChecks(unittest.TestCase):
    def test_phase_sandwich_cx_negative_and_tensor_reference(self):
        prefix = [("h", (1,)), ("tdg", (1,)), ("cx", (1, 2)), ("sdg", (0,))]
        suffix = [("t", (0,)), ("cx", (2, 0)), ("h", (2,))]
        def circuit(middle):
            return Circuit(3, tuple(Gate(name, qs, i)
                                     for i, (name, qs) in enumerate(prefix + middle + suffix)))
        phase = [("h", (0,)), ("s", (0,))] * 3
        cnot = ("cx", (0, 2))
        good = circuit(phase + [cnot, ("t", (0,)), cnot])
        want = circuit([("t", (0,))])
        bad = circuit(phase + [cnot, ("t", (2,)), cnot])
        wrong = circuit([("t", (2,))])
        for c in (good, want, bad, wrong):
            np.testing.assert_allclose(reference_operator(c), unitary(c), atol=1.e-13)
        np.testing.assert_allclose(reference_operator(good),
                                   np.exp(1j * np.pi / 4) * reference_operator(want), atol=1.e-13)
        self.assertEqual(verify(good, want), "equivalent")
        self.assertLess(abs(np.vdot(reference_operator(bad), reference_operator(wrong))) / 8, .99)
        self.assertEqual(verify(bad, wrong), "inequivalent")

    def test_component_factorization_and_long_phase_product(self):
        # The unnormalized integer-product implementation must survive >62 H gates.
        seq = [("h", (0,)), ("s", (0,))]*66 + [("h", (4,)), ("sdg", (4,))]*3
        for expected, extra in [
                ("equivalent", []),
                ("inequivalent", [("cx", (3, 2)), ("t", (2,)),
                                   ("cx", (3, 2)), ("tdg", (2,))])]:
            left = Circuit(6, tuple(Gate(name, operands, t)
                                     for t, (name, operands) in enumerate(seq + extra)))
            right = Circuit(6)
            self.assertEqual(verify(left, right), expected)
            self.assertEqual(_reference_equivalence(left, right), expected == "equivalent")

    def test_split_operators_and_grid_replay(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"configs/tiny.json").read_text())
        train = make_dataset("train", cfg["train_count"], cfg["data_seed"])
        test = make_dataset("test", cfg["test_count"], cfg["data_seed"],
                            exclude_sources=[p.source for p in train])
        self.assertEqual(numeric_overlap(train, test), set())
        for p in train + test:
            self.assertEqual(from_tokens(tokens(p.source)), p.source)

    def test_skipped_posterior_from_joint_gaussian(self):
        # Brownian covariance at (s,t) after fixing the clean endpoint.
        s, t = 57, 195
        covariance = np.array([[clock(s), clock(s)], [clock(s), clock(t)]])
        coefficient = covariance[0, 1] / covariance[1, 1]
        conditional_var = np.linalg.det(covariance) / covariance[1, 1]
        clean = np.array([-.24, .33, 1.29, 4.59])
        state = np.array([.75, .38, .12, 5.76])
        noise = np.random.default_rng(131).standard_normal(4)
        expect = clean + coefficient * (state - clean) + conditional_var**.5 * noise
        actual = Bridge().posterior(state, clean, t, s, np.random.default_rng(131))
        np.testing.assert_allclose(actual, expect, rtol=0., atol=2.e-14)

    def test_composed_backprop(self):
        errors = gradient_residuals()
        self.assertLess(max(errors.values()), 1.e-8, msg=errors)

    def test_cached_sampling_matches_reencoding_each_step(self):
        a = Circuit(3, (Gate("cx", (0, 2), 1), Gate("tdg", (0,), 6), Gate("cx", (0, 2), 11)))
        b = Circuit(3, (Gate("cx", (2, 0), 1), Gate("tdg", (0,), 6), Gate("cx", (0, 2), 11)))
        system = System.new("safe", 8, 4, 837)
        system.model.params["gamma"].fill(.8)
        enc = system.encoder
        def generate(source, refresh):
            x1 = embed(tokens(source, 17))[None, ...]
            context = enc.forward([source], 17)
            def predict(xt, t, sd):
                if refresh:
                    enc.clear_cache()
                    return system.model.forward(xt, x1, t, sd, enc.forward([source], 17))
                return system.model.forward(xt, x1, t, sd, context)
            return system.bridge.sample(x1, predict, 7, np.random.default_rng(2000))
        before = generate(a, False)
        self.assertFalse(np.array_equal(before, generate(b, False)))
        np.testing.assert_array_equal(before, generate(a, True))
        enc.params["gnn.node.bias"] += .4
        after = generate(a, False)
        self.assertFalse(np.array_equal(before, after))
        np.testing.assert_array_equal(after, generate(a, True))

    def test_timeout_unknown_and_malformed_fallback(self):
        source = Circuit(2, (Gate("h", (0,), 0), Gate("h", (0,), 1)))
        system = System.new("off", 4, 2, 2)
        grids = np.zeros((3, 2, 2), dtype=np.int8)
        grids[1, 0, 1] = -6
        with patch.object(system.bridge, "sample", return_value=embed(grids)), \
                patch("graph_bops.engine.verify", side_effect=[TimeoutError(), "unknown"]):
            result = optimize(system, source, 2, 1, len(grids), 42)
        self.assertEqual(result.circuit, source)
        self.assertEqual([r["outcome"] for r in result.attempts], ["timeout", "invalid", "unknown"])


if __name__ == "__main__":
    unittest.main()
