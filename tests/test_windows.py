"""Verify slicing, reassembly, rejection paths and actual sampling work."""
import unittest
from unittest.mock import patch

import numpy as np

from graph_bops.engine import Generation, System
from graph_bops.quantum import Circuit, Gate, tokens, verify
from graph_bops.windows import STRATEGIES, partition, run_windows


def remove_h(system, local, depth, nfe, candidates, seed):
    """Stub an untrusted optimizer. Removing a lone H is intentionally wrong."""
    output = Circuit(local.n_qubits, tuple(g for g in local.gates if g.name != "h"))
    return Generation(output, [], dict(context_s=0., sampling_s=0.,
                                     batched_network_calls=0, candidate_nfe=0))


class TestWindows(unittest.TestCase):
    def setUp(self):
        self.source = Circuit(2, (Gate("s", (1,), 2), Gate("h", (0,), 29),
                                  Gate("h", (0,), 36), Gate("t", (1,), 63)))
        self.system = System.new("off", 4, 3, 17)
        self.budget = dict(depth=64, nfe=2, candidates=2, seed=41)

    def test_partition(self):
        self.assertEqual(partition(64, "shifted32"), ((0, 16), (16, 48), (48, 64)))
        for depth in (1, 16, 30, 32, 48, 64, 77):
            for layout in ("whole", "fixed32", "shifted32"):
                ranges = partition(depth, layout)
                self.assertEqual([i for a, b in ranges for i in range(a, b)], list(range(depth)))
                self.assertTrue(all(b > a for a, b in ranges))
        with self.assertRaises(ValueError):
            partition(0, "fixed32")

    @patch("graph_bops.windows.optimize", remove_h)
    def test_local_rejection_and_shifted_reassembly(self):
        fixed = run_windows(self.system, self.source, "fixed32", **self.budget)
        self.assertIs(fixed.circuit, self.source)
        self.assertEqual(fixed.metrics["local_rechecks"], 2)
        self.assertEqual(fixed.metrics["local_edits"], 0)
        self.assertEqual(fixed.metrics["merge_checks"], 0)
        expected = tokens(self.source, 64)
        expected[0, [29, 36]] = 0
        for layout in ("shifted32", "repeated"):
            result = run_windows(self.system, self.source, layout, **self.budget)
            self.assertEqual(result.metrics["merge_checks"], 1)
            self.assertEqual(result.metrics["accepted_rounds"], 1)
            self.assertEqual(verify(self.source, result.circuit), "equivalent")
            np.testing.assert_array_equal(tokens(result.circuit, 64), expected)

    @patch("graph_bops.windows.optimize", remove_h)
    def test_merged_check_can_veto_local_success(self):
        for verdict in ("unknown", "inequivalent", TimeoutError()):
            with patch("graph_bops.windows.verify", side_effect=["equivalent", verdict]) as check:
                result = run_windows(self.system, self.source, "shifted32", **self.budget)
                self.assertIs(result.circuit, self.source)
                self.assertIs(check.call_args.args[0], self.source)
                self.assertEqual(result.metrics["accepted_rounds"], 0)
                self.assertEqual(result.metrics["verifier_calls"], 2)

    def test_second_round_receives_current_validated_state(self):
        # The first two gates cancel inside a fixed window. After deletion
        # the shifted round can cancel the second pair across the boundary.
        source = Circuit(2, (Gate("h", (0,), 2), Gate("h", (0,), 3),
                             Gate("h", (1,), 31), Gate("h", (1,), 40)))
        def one_pair(system, local, depth, nfe, candidates, seed):
            candidate = remove_h(system, local, depth, nfe, candidates, seed)
            if len(local.gates) == 3:
                candidate.circuit = Circuit(2, local.gates[2:])
            return candidate
        with patch("graph_bops.windows.optimize", one_pair):
            result = run_windows(self.system, source, "repeated", **self.budget)
        self.assertEqual(result.metrics["accepted_rounds"], 2)
        self.assertEqual(result.trace[1]["windows"][0]["source_gates"], 0)
        self.assertEqual(result.circuit.size, 0)

    def test_identical_empty_windows_share_a_graph(self):
        system = System.new("wire", 4, 3, 17)
        source = Circuit(2)
        result = run_windows(system, source, "fixed32", **self.budget)
        self.assertIs(result.circuit, source)
        self.assertEqual(result.metrics["invocations"], 2)
        self.assertEqual(result.metrics["graph_builds"], 1)
        self.assertEqual(result.metrics["graph_encodes"], 1)

    def test_measured_calls_and_cold_cache(self):
        system = System.new("wire", 4, 3, 17)
        for strategy, expected in zip(STRATEGIES, (1, 2, 3, 5), strict=True):
            with self.subTest(strategy=strategy):
                with patch.object(system.model, "forward", wraps=system.model.forward) as forward:
                    result = run_windows(system, self.source, strategy, **self.budget)
                m = result.metrics
                self.assertEqual(m["invocations"], expected)
                self.assertEqual(m["batched_network_calls"], forward.call_count)
                self.assertEqual(m["candidates"], expected * 2)
                self.assertEqual(m["candidate_nfe"], expected * 4)
                self.assertEqual(m["cell_evaluations"], 2 * 64 * 4 * len(STRATEGIES[strategy]))
                self.assertEqual(m["graph_builds"], expected)
                self.assertEqual(m["graph_encodes"], expected)
                self.assertEqual(m["candidate_checks"] + m["invalid"], m["candidates"])
                self.assertEqual(verify(self.source, result.circuit), "equivalent")
                self.assertTrue(result.circuit == self.source or result.circuit.size < self.source.size)
