import json
import unittest
from unittest.mock import patch

from graph_bops.data import (
    DISTANCE_SWEEP, FAMILIES_BY_SPLIT, Pair, audit_semantic_overlap, audit_split_overlap,
    circuit_hash, make_dataset, make_distance_sweep, run_deterministic_control,
    validate_template_splits,
)
from graph_bops.graph import build_graph
from graph_bops.quantum import Circuit, Gate, from_qasm, from_tokens, permute, tokens, verify, verify_numeric


class DatasetTests(unittest.TestCase):
    def test_metadata_replay_and_verified_targets(self):
        pairs = make_dataset("train", 18, 2031)
        self.assertEqual(pairs[:9], make_dataset("train", 9, 2031))
        self.assertNotEqual(pairs, make_dataset("train", 18, 2032))
        self.assertEqual(len({p.metadata["source_hash"] for p in pairs}), len(pairs))
        for pair in pairs:
            source, target, meta = pair.source, pair.target, pair.metadata
            with self.subTest(family=meta["family"]):
                json.dumps(meta, allow_nan=False)
                self.assertEqual(source, from_tokens(tokens(source, 16)))
                self.assertEqual(target, from_tokens(tokens(target, 16)))
                self.assertEqual(from_qasm(meta["source_qasm"]), source)
                self.assertEqual(from_qasm(meta["target_qasm"]), target)
                self.assertEqual(build_graph(source, "shuffled", shuffle_seed=17),
                                 build_graph(from_tokens(tokens(source)), "shuffled", shuffle_seed=17))
                self.assertEqual(verify(source, target), "equivalent")
                self.assertEqual(verify_numeric(source, target), "equivalent")
                self.assertTrue(meta["target_verified"])
                self.assertEqual(meta["source_hash"], circuit_hash(source))
                self.assertEqual(meta["target_hash"], circuit_hash(target))
                self.assertEqual(meta["source_depth"], source.depth)
                self.assertEqual(meta["target_gate_count"], target.size)
                self.assertEqual(meta["occupied_cells"], sum(len(g.qubits) for g in source.gates))
                self.assertEqual(meta["gap_temporal"], meta["endpoint_times"][1] - meta["endpoint_times"][0] - 1)
                self.assertLessEqual(meta["gap_graph"], meta["gap_graph_wire"])
                self.assertLessEqual(set(target.gates), set(source.gates))
                if meta["hard_negative"]:
                    endpoints = [meta["motif_gates"][i] for i in (0, -1)]
                    deleted = {Gate(g["gate"], tuple(g["qubits"]), g["time"]) for g in endpoints}
                    wrong = Circuit(source.n_qubits, tuple(g for g in source.gates if g not in deleted))
                    self.assertEqual(verify(source, wrong), "inequivalent")
                    self.assertEqual(meta["negative_deletion_verdict"], "inequivalent")
                    self.assertEqual(target, source)
                else:
                    certificate = meta["valid_rewrite_certificate"]
                    removed = {Gate(g["gate"], tuple(g["qubits"]), g["time"])
                               for g in certificate["removed_gates"]}
                    self.assertLess(target.size, source.size)
                    self.assertEqual(set(source.gates) - set(target.gates), removed)

    def test_template_and_source_holdout(self):
        validate_template_splits()
        with self.assertRaises(TypeError):
            FAMILIES_BY_SPLIT["train"] = ("replacement",)
        corpora = {}
        for split, count, width, depth in (("train", 96, 3, 16), ("dev", 16, 3, 16),
                                           ("test", 32, 3, 16), ("cross_window", 12, 8, 64)):
            previous = (pair.source for records in corpora.values() for pair in records)
            corpora[split] = make_dataset(split, count, 2031, width, depth, exclude_sources=previous)
            self.assertEqual(set(FAMILIES_BY_SPLIT[split]),
                             {p.metadata["family"] for p in corpora[split]})
        self.assertEqual(audit_split_overlap(corpora), [])
        self.assertEqual(audit_semantic_overlap(corpora), [])
        sample = corpora["train"][0]
        renamed = permute(sample.source, (2, 1, 0))
        renamed_pair = Pair(renamed, renamed, {"id": "renamed"})
        self.assertTrue(audit_split_overlap({"train": [sample], "test": [renamed_pair]}))

        a = Circuit(2, (Gate("h", (0,), 0), Gate("t", (1,), 3)))
        b = Circuit(2, (Gate("t", (0,), 0), Gate("h", (1,), 4)))
        related = {"train": [Pair(a, a, {"id": "a"})], "test": [Pair(b, b, {"id": "b"})]}
        self.assertEqual(audit_split_overlap(related), [])
        self.assertEqual(audit_semantic_overlap(related), [("train", "test", "a", "b")])

    def test_matched_distance_sweep(self):
        sweep = make_distance_sweep(2, 127)
        for group in range(2):
            pairs = [p for p in sweep if p.metadata["matched_group"] == group]
            self.assertEqual(tuple(p.metadata["gap_temporal"] for p in pairs), DISTANCE_SWEEP)
            self.assertEqual({p.source.depth for p in pairs}, {264})
            for key in ("target_hash", "source_gate_count", "target_gate_count", "occupied_cells"):
                self.assertEqual(len({p.metadata[key] for p in pairs}), 1, key)
            self.assertTrue(all(p.metadata["gap_graph"] == 1 for p in pairs))

    def test_true_cross_boundary_geometry(self):
        pairs = make_dataset("cross_window", 5, 2031, 8, 64)
        for pair in pairs:
            meta = pair.metadata
            start, end = meta["endpoint_times"]
            self.assertEqual(pair.source.depth, 64)
            self.assertEqual(pair.target.depth, 64)
            self.assertEqual(pair.source.n_qubits, 8)
            self.assertLess(start, 32)
            self.assertGreaterEqual(end, 32)
            self.assertEqual(meta["fits_any_window"], end - start < 32)
            self.assertTrue(meta["crosses_window_boundary"])
        with self.assertRaises(ValueError):
            make_dataset("cross_window", 5, 2031)
        self.assertEqual(len(make_dataset("train", 5, 2031, 1, 16)), 5)
        self.assertEqual(make_dataset("train", 0, 2031), [])


class ControlTests(unittest.TestCase):
    def test_fixed_vs_shifted_and_unbounded_graph(self):
        pairs = make_dataset("cross_window", 5, 2031, 8, 64)
        modes = ("adjacent", "fixed32", "shifted32", "repeated", "graph_guided")
        expected = [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [2, 0, 2, 0, 0],
                    [2, 0, 2, 0, 0], [2, 2, 2, 2, 0]]
        for mode, drops in zip(modes, expected):
            results = [run_deterministic_control(p.source, mode) for p in pairs]
            self.assertEqual([p.source.size - r.circuit.size for p, r in zip(pairs, results)], drops)
            for pair, result in zip(pairs, results):
                self.assertEqual(verify(pair.source, result.circuit), "equivalent")
                self.assertEqual(result.verifier_calls, len(result.attempts))
                self.assertLessEqual(result.rounds, 3)
                self.assertTrue(all(a.accepted and a.verdict == "equivalent" for a in result.attempts))

    def test_role_sensitive_barriers_and_fail_closed(self):
        first, last = Gate("cx", (0, 1), 2), Gate("cx", (0, 1), 54)
        control = Circuit(2, (first, Gate("t", (0,), 20), last))
        target = Circuit(2, (first, Gate("t", (1,), 20), last))
        rewrite = run_deterministic_control(control, "graph_guided")
        self.assertEqual(rewrite.circuit.size, 1)
        self.assertEqual(run_deterministic_control(target, "graph_guided").circuit, target)
        with patch("graph_bops.data.verify", return_value="unknown") as verifier:
            blocked = run_deterministic_control(control, "graph_guided")
        self.assertEqual(blocked.circuit, control)
        self.assertEqual(blocked.attempts[0].verdict, "unknown")
        self.assertFalse(blocked.attempts[0].accepted)
        self.assertEqual(verifier.call_args.args[0], control)
        self.assertFalse(run_deterministic_control(control, "graph_guided", max_verifier_calls=0).attempts)

    def test_revisiting_nested_inverse_obeys_whole_source_budget(self):
        source = Circuit(1, (Gate("h", (0,), 2), Gate("t", (0,), 12),
                             Gate("tdg", (0,), 50), Gate("h", (0,), 54)))
        cutoff = run_deterministic_control(source, "graph_guided", max_verifier_calls=1)
        self.assertEqual(cutoff.circuit.size, 2)
        with patch("graph_bops.data.verify", wraps=verify) as verifier:
            two_rounds = run_deterministic_control(source, "graph_guided", max_verifier_calls=2)
        self.assertEqual(two_rounds.circuit.size, 0)
        self.assertEqual(two_rounds.verifier_calls, 2)
        self.assertTrue(all(call.args[0] == source for call in verifier.call_args_list))


if __name__ == "__main__":
    unittest.main()
