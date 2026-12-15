"""CPU fixtures for the clean-room encoding and equivalence acceptance policy."""
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from graph_bops import quantum
from graph_bops.quantum import (
    CODEBOOK, TOKEN_IDS, Circuit, Gate, batch_tokens, decode, embed, from_qasm,
    from_tokens, permute, resize, to_qasm, tokens, unitary, verify, verify_numeric,
)


def seq(*ops, n=2):
    return Circuit(n, tuple(Gate(op[0], op[1:], i) for i, op in enumerate(ops)))


class CodecTests(unittest.TestCase):
    def test_paper_figure_two(self):
        c = Circuit(3, (Gate("h", (0,), 0), Gate("cx", (0, 1), 1),
                        Gate("t", (2,), 2), Gate("sdg", (1,), 3),
                        Gate("cx", (2, 1), 4)))
        grid = [[1, -6, 0, 0, 0], [0, 6, 0, 3, 6], [0, 0, 4, 0, -6]]
        np.testing.assert_array_equal(tokens(c), grid)
        self.assertEqual(c, from_tokens(grid))
        self.assertEqual((c.depth, c.size), (5, 5))

    def test_fixed_codebook(self):
        self.assertEqual(TOKEN_IDS, (0, 1, 2, 3, 4, 5, -6, 6))
        self.assertEqual(CODEBOOK.shape, (8, 9))
        np.testing.assert_allclose(CODEBOOK.mean(-1), 0, atol=1e-7)
        np.testing.assert_allclose(CODEBOOK.var(-1), 1, atol=2e-7)
        np.testing.assert_allclose(CODEBOOK @ CODEBOOK.T, 9*np.eye(8), atol=2e-6)
        np.testing.assert_array_equal(embed(TOKEN_IDS), CODEBOOK)
        np.testing.assert_array_equal(decode(CODEBOOK * np.logspace(-20, 20, 8)[:, None]),
                                      TOKEN_IDS)
        # Explicit cosine oracle on out-of-codebook cells.
        x = np.random.default_rng(34).normal(size=(2, 3, 4, 9))
        normed = x / np.linalg.norm(x, axis=-1, keepdims=True)
        cos = normed @ (CODEBOOK / np.linalg.norm(CODEBOOK, axis=-1)[:, None]).T
        np.testing.assert_array_equal(decode(x), np.asarray(TOKEN_IDS)[cos.argmax(-1)])
        self.assertEqual(decode(np.zeros(9)), 0)

    def test_padding_batch_and_permutation(self):
        c = Circuit(3, (Gate("cx", (2, 0), 15), Gate("s", (1,), 15)))
        empty = Circuit(3)
        b = batch_tokens([empty, c], 64)
        self.assertEqual(embed(b).shape, (2, 3, 64, 9))
        np.testing.assert_array_equal(decode(embed(b)), b)
        np.testing.assert_array_equal(resize(resize(b, 16), 64), b)
        self.assertEqual(from_tokens(b[0]), empty)
        self.assertEqual(from_tokens(tokens(empty)), empty)
        self.assertEqual(verify(c, from_tokens(b[1])), "equivalent")
        self.assertEqual(verify_numeric(c, from_tokens(b[1])), "equivalent")
        p = [1, 2, 0]
        renamed = permute(c, p)
        self.assertEqual(renamed.gates[0].qubits, (0, 1))
        np.testing.assert_array_equal(tokens(renamed)[p], tokens(c))
        self.assertEqual(permute(renamed, np.argsort(p)), c)
        reordered = [sum(((i >> q) & 1) << p[q] for q in range(3)) for i in range(8)]
        np.testing.assert_allclose(unitary(renamed)[np.ix_(reordered, reordered)], unitary(c))
        with self.assertRaises(ValueError):
            resize(b, 15)
        with self.assertRaises(ValueError):
            tokens(c, 15)
        with self.assertRaises(ValueError):
            batch_tokens([empty, Circuit(2)])
        with self.assertRaises(ValueError):
            permute(c, [0, 1, 1])

    def test_qasm_all_gates_and_gaps(self):
        text = """OPENQASM 2.0; include "qelib1.inc"; qreg data[3];
        h data[0]; s data[2]; sdg data[1]; // another comment
        t data[1]; tdg data [ 0 ]; cx data[0],
         data[2]; // bops-column=9
        t data[1]; // bops-column=9
        """
        c = from_qasm(text)
        self.assertEqual((c.depth, c.size), (10, 7))
        self.assertEqual(from_qasm(to_qasm(c)), c)
        self.assertEqual(from_tokens(decode(embed(tokens(c)))), c)
        self.assertEqual(from_qasm(to_qasm(Circuit(5))), Circuit(5))

    def test_reject_malformed_input(self):
        for invalid in ([[6]], [[-6]], [[-6], [6], [6]], [[-6, 0], [0, 6]],
                        [[6], [6], [-6], [-6]], [[-1]], [[8]], [[2.0]],
                        [[256]], [[True]], np.zeros((0, 3), dtype=int)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                from_tokens(invalid)
        for bad in (np.zeros(8), np.full(9, np.inf), np.full(9, np.nan)):
            with self.assertRaises(ValueError):
                decode(bad)
        for name, qs, t in [("z", (1,), 0), ("cx", (1,), 0), ("cx", (1, 1), 0),
                            ("h", (-1,), 0), ("s", (0,), -1), ("s", (0,), 0.1)]:
            with self.assertRaises(ValueError):
                Gate(name, qs, t)
        for pair in [Gate("t", (1,), 0), Gate("cx", (2, 3), 0), Gate("t", (4,), 1)]:
            with self.assertRaises(ValueError):
                Circuit(4, (Gate("cx", (0, 1), 0), pair))

    def test_reject_qasm(self):
        for suffix in ["h q[0]", "measure q[0] -> c[0];", "cx q[1], q[1];",
                       "t q[2];", "h q;", "h q[0],q[1];", "h w[1];", "qreg p[3];",
                       "s q[0]; // bops-column=2\nh q[1]; // bops-column=1",
                       "h q[0]; // bops-column=2\ns q[0]; // bops-column=2"]:
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                from_qasm("OPENQASM 2.0; qreg q[2]; " + suffix)
        with self.assertRaises(ValueError):
            from_qasm('OPENQASM 2.0; include "foreign.inc"; qreg q[2];')


class VerificationTests(unittest.TestCase):
    def check(self, a, b, expected):
        for fn in (verify_numeric, verify):
            with self.subTest(fn=fn.__name__, a=a, b=b):
                self.assertEqual(fn(a, b), expected)
                self.assertEqual(fn(b, a), expected)

    def test_independent_matrix_fixtures(self):
        h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        omega = np.exp(np.pi * 1j / 4)
        # In little-endian order CX(0,1) swaps basis vectors 01 and 11.
        cx = np.eye(4)[[0, 3, 2, 1]]
        expected = np.kron(np.eye(2), np.diag([1, omega])) @ cx @ np.kron(np.eye(2), h)
        c = seq(("h", 0), ("cx", 0, 1), ("t", 0))
        np.testing.assert_allclose(unitary(c), expected, atol=1e-15)
        self.assertEqual(unitary(c).dtype, np.complex128)

    def test_positive_inverse_and_commuting(self):
        for op, inv in [("h", "h"), ("s", "sdg"), ("t", "tdg")]:
            a = seq((op, 0), ("s", 1), (inv, 0))
            self.check(a, seq(("s", 1)), "equivalent")
        cx = ("cx", 0, 1)
        for q in (0, 2):
            self.check(seq(cx, ("t", q), cx, n=3), seq(("t", q), n=3), "equivalent")
        self.check(seq(("tdg", 0), ("tdg", 0)), seq(("sdg", 0)), "equivalent")
        self.check(seq(("h", 0), ("h", 1), cx, ("h", 0), ("h", 1)),
                   seq(("cx", 1, 0)), "equivalent")

    def test_global_phase_and_arbitrary_precision(self):
        phase = (("h", 0), ("s", 0)) * 3
        p = seq(*phase)
        np.testing.assert_allclose(unitary(p), np.exp(np.pi * 1j / 4)*np.eye(4), atol=1e-15)
        self.check(p, Circuit(2), "equivalent")
        # 132 unnormalised Hadamards yield a coefficient 2**66.
        self.check(seq(*(phase * 44)), Circuit(2), "equivalent")
        self.check(seq(*(phase * 44), ("s", 0)), Circuit(2), "inequivalent")

    def test_negative_obstructions_and_role_swap(self):
        cx = ("cx", 0, 1)
        self.check(seq(cx), seq(("cx", 1, 0)), "inequivalent")
        self.check(seq(cx, ("t", 1), cx), seq(("t", 1)), "inequivalent")
        self.check(seq(("h", 0), ("t", 0), ("h", 0)), Circuit(2), "inequivalent")
        self.check(seq(("h", 0)), Circuit(2), "inequivalent")
        # Identical action on |00>, unequal full unitaries.
        self.check(seq(("s", 0)), Circuit(2), "inequivalent")
        self.check(Circuit(2), Circuit(3), "inequivalent")

    def test_random_crosscheck(self):
        rng = np.random.default_rng(974)
        alphabet = [(op, q) for op in ("h", "s", "sdg", "t", "tdg") for q in range(3)]
        alphabet += [("cx", a, b) for a in range(3) for b in range(3) if a != b]
        for _ in range(40):
            ops = [alphabet[i] for i in rng.integers(len(alphabet), size=20)]
            a = seq(*ops, n=3)
            for b in (seq(*reversed(ops), n=3),
                      seq(*ops[:4], *(("h", 1), ("s", 1))*3, *ops[4:], n=3)):
                self.assertEqual(verify(a, b), verify_numeric(a, b))

    def test_disconnected_product_and_late_connection(self):
        phase = (("h", 7), ("s", 7)) * 3
        good = seq(*phase, ("s", 2), ("tdg", 2), ("tdg", 2), n=8)
        self.check(good, Circuit(8), "equivalent")
        bad = seq(*phase, ("s", 2), ("tdg", 2), n=8)
        self.check(bad, Circuit(8), "inequivalent")
        # Last CX joins two previously independent components.
        chain = seq(("cx", 0, 1), ("cx", 3, 2), ("cx", 1, 3), n=4)
        self.check(chain, Circuit(4), "inequivalent")

    def test_optional_zx_never_accepts_incomplete(self):
        a, b = Circuit(16), seq(("s", 4), n=16)
        self.assertEqual(verify_numeric(a, b), "unknown")
        with self.assertRaises(ValueError):
            unitary(a)
        with patch.dict(sys.modules, {"pyzx": None}):
            self.assertEqual(verify(a, b), "unknown")
        zx = Mock()
        equality = zx.Circuit.from_qasm.return_value.verify_equality
        with patch.dict(sys.modules, {"pyzx": zx}):
            for response in [False, None, "True"]:
                equality.return_value = response
                self.assertEqual(quantum._pyzx_proof(to_qasm(a), to_qasm(b)), "unknown")
            self.assertIs(equality.call_args.kwargs["up_to_swaps"], False)
            self.assertIs(equality.call_args.kwargs["up_to_global_phase"], True)
        with patch.object(quantum.importlib.util, "find_spec", return_value=True):
            # Kill a real subprocess before it can import the optional package.
            self.assertEqual(quantum.verify_pyzx(a, b, timeout_s=0.0), "timeout")
            with patch.object(quantum.subprocess, "run") as run:
                run.side_effect = quantum.subprocess.TimeoutExpired("zx", 10)
                self.assertEqual(verify(a, b), "timeout")
                run.side_effect = quantum.subprocess.CalledProcessError(1, "zx")
                self.assertEqual(verify(a, b), "unknown")


if __name__ == "__main__":
    unittest.main()
