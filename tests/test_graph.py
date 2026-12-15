import unittest
from collections import Counter
from dataclasses import FrozenInstanceError

import numpy as np

from graph_bops.graph import GraphEncoder, build_graph
from graph_bops.quantum import Circuit, Gate, from_qasm, permute, tokens, verify


def circuit(width, *gates):
    return Circuit(width, tuple(Gate(op, qubits, col) for op, qubits, col in gates))


def candidates(graph):
    return {(edge.src, edge.dst): edge.proof for edge in graph.edges
            if edge.kind == 'candidate_successor'}


class SourceGraphTests(unittest.TestCase):
    def test_cx_node_scatter_and_signed_wire_edges(self):
        source = circuit(3, ('h', (0,), 0), ('cx', (0, 2), 5), ('t', (2,), 8))
        graph = build_graph(source)
        self.assertEqual(len(graph.nodes), 3)
        self.assertEqual(graph.nodes[1].cells, ((0, 5, 'control'), (2, 5, 'target')))
        np.testing.assert_array_equal(tokens(source)[[x[0] for x in graph.nodes[1].cells], 5], [-6, 6])
        edges = {(e.src, e.dst): (e.kind, e.wire, e.src_role, e.dst_role, e.gap) for e in graph.edges}
        self.assertEqual(edges, {
            (0, 1): ('wire_successor', 0, 'single', 'control', 5),
            (1, 0): ('wire_predecessor', 0, 'control', 'single', -5),
            (1, 2): ('wire_successor', 2, 'target', 'single', 3),
            (2, 1): ('wire_predecessor', 2, 'single', 'target', -3),
        })
        self.assertEqual(graph.statistics()['components'], 1)
        with self.assertRaises(FrozenInstanceError):
            graph.nodes[1].column = 7
        with self.assertRaisesRegex(ValueError, 'multiple CX'):
            circuit(4, ('cx', (0, 1), 5), ('cx', (2, 3), 5))
        with self.assertRaises(TypeError):
            build_graph(tokens(source))

    def test_disjoint_and_obstructed_candidate_pairs(self):
        cases = (
            (circuit(3, ('h', (0,), 0), ('t', (1,), 7), ('h', (0,), 81)), True),
            (circuit(3, ('h', (0,), 0), ('t', (0,), 7), ('h', (0,), 81)), False),
            (circuit(3, ('cx', (0, 1), 0), ('t', (1,), 7), ('cx', (0, 1), 81)), False),
            (circuit(3, ('cx', (0, 1), 0), ('t', (2,), 7), ('cx', (0, 1), 81)), True),
        )
        for source, eligible in cases:
            with self.subTest(source=source):
                graph = build_graph(source, 'safe')
                self.assertEqual((0, 2) in candidates(graph), eligible)
                self.assertEqual(sum(edge.proof is not None and {edge.src, edge.dst} == {0, 2}
                                     for edge in graph.edges), 2 * eligible)
                self.assertNotIn((0, 2), candidates(build_graph(source)))
        edges = build_graph(cases[2][0], 'safe').edges
        self.assertTrue(any((e.src, e.dst, e.kind) == (0, 2, 'wire_successor') for e in edges))

    def test_exact_commutation_candidates_pass_intervening_operations(self):
        phase = circuit(2, ('s', (0,), 0), ('t', (0,), 3), ('sdg', (0,), 8))
        phase_target = circuit(2, ('t', (0,), 3))
        cx = circuit(2, ('cx', (0, 1), 0), ('t', (0,), 3), ('cx', (0, 1), 8))
        for source in (phase, cx):
            with self.subTest(source=source):
                graph = build_graph(source, 'safe')
                self.assertEqual(candidates(graph)[0, 2], 'intervening_commutation_proved')
                self.assertFalse(any((e.src, e.dst, e.kind) == (0, 2, 'wire_successor')
                                     and e.wire == 0 for e in graph.edges))
                self.assertEqual(verify(source, phase_target), 'equivalent')

    def test_degree_bound_and_shuffled_presentation_invariance(self):
        source = circuit(3, *((op, (q,), t) for t in (0, 2, 4, 7, 11) for q, op in
                              enumerate(('h', 't', 's'))))
        clean = build_graph(source, 'safe')
        shuffled = build_graph(source, 'shuffled', shuffle_seed=19)
        restated = Circuit(source.n_qubits, tuple(reversed(source.gates)))
        self.assertNotEqual(source.gates, restated.gates)
        self.assertEqual(shuffled, build_graph(restated, 'shuffled', shuffle_seed=19))

        def relations(graph):
            return {(e.kind, graph.nodes[e.src], graph.nodes[e.dst]) for e in graph.edges}

        self.assertNotEqual(relations(clean), relations(shuffled))
        for field in ('src', 'dst'):
            self.assertEqual(Counter((e.kind, clean.nodes[getattr(e, field)]) for e in clean.edges),
                             Counter((e.kind, shuffled.nodes[getattr(e, field)]) for e in shuffled.edges))
        self.assertEqual(Counter((e.kind, e.gap) for e in clean.edges),
                         Counter((e.kind, e.gap) for e in shuffled.edges))
        self.assertTrue(all(e.proof is None and e.wire is None and e.src != e.dst for e in shuffled.edges))
        degree = Counter(edge.src for edge in clean.edges if edge.kind.startswith('candidate'))
        self.assertLessEqual(max(degree.values()), 2)
        self.assertFalse(build_graph(source, 'capacity').edges)

    def test_qubit_permutation_and_disjoint_reordering(self):
        source = circuit(4, ('h', (0,), 0), ('t', (2,), 1), ('cx', (0, 1), 4),
                         ('s', (3,), 5), ('cx', (0, 1), 9), ('tdg', (2,), 11))
        permutation = (2, 3, 1, 0)
        restated = permute(source, permutation)
        for mode in ('wire', 'safe', 'shuffled', 'capacity'):
            with self.subTest(mode=mode):
                encoder = GraphEncoder(4, 5, mode)
                result = encoder.forward([source, restated], 13)
                np.testing.assert_allclose(result[0], result[1, permutation], atol=1e-12)
                a, b = encoder.last_graphs
                self.assertEqual([(e.src, e.dst, e.kind, e.gap) for e in a.edges],
                                 [(e.src, e.dst, e.kind, e.gap) for e in b.edges])
                self.assertFalse(np.array_equal(result[0, 0, 4], result[0, 1, 4]))
        reordered = circuit(4, ('h', (0,), 0), ('cx', (0, 1), 4), ('s', (3,), 5),
                            ('t', (2,), 8), ('cx', (0, 1), 9), ('tdg', (2,), 11))
        self.assertEqual(verify(source, reordered), 'equivalent')

        def logical_dependencies(source):
            graph = build_graph(source, 'safe')
            return Counter((graph.nodes[e.src].op, graph.nodes[e.src].qubits,
                            graph.nodes[e.dst].op, graph.nodes[e.dst].qubits,
                            e.kind, e.wire) for e in graph.edges)

        self.assertEqual(logical_dependencies(source), logical_dependencies(reordered))

    def test_shuffle_is_equivariant_with_simultaneous_equal_and_distinct_wire_profiles(self):
        source = circuit(4, ('h', (0,), 0), ('h', (1,), 0), ('h', (2,), 0),
                         ('s', (3,), 0), ('h', (0,), 3), ('h', (1,), 3),
                         ('t', (2,), 4), ('s', (3,), 5))
        permutation = (3, 2, 1, 0)
        encoder = GraphEncoder(4, 5, 'shuffled')
        result = encoder.forward([source, permute(source, permutation)], 8)
        np.testing.assert_allclose(result[0], result[1, permutation], atol=1e-12)
        np.testing.assert_allclose(result[0, 0], result[0, 1], atol=1e-12)

    def test_qasm_graph_reconstruction(self):
        source = from_qasm('OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; '
                           'h q[1]; cx q[1],q[0]; s q[0]; tdg q[1];')
        graph = build_graph(source)
        restored = circuit(graph.n_qubits, *((node.op, node.qubits, node.column) for node in graph.nodes))
        self.assertEqual(verify(source, restored), 'equivalent')


class GraphEncoderTests(unittest.TestCase):
    def setUp(self):
        remaining = (('s', (2,), 2), ('cx', (0, 1), 3), ('tdg', (2,), 6),
                     ('t', (1,), 7), ('sdg', (0,), 9))
        self.source = circuit(3, ('h', (0,), 0), *remaining)
        self.alternate = circuit(3, ('t', (0,), 0), *remaining)

    def test_batch_isolation_and_padding(self):
        encoder = GraphEncoder(4, 22, 'safe')
        small = circuit(1, ('h', (0,), 1))
        empty = circuit(2)
        batch = encoder.forward([small, self.source, empty], 16, n_qubits=4)
        self.assertEqual(batch.shape, (3, 4, 16, 4))
        self.assertEqual([len(graph.nodes) for graph in encoder.last_graphs], [1, 6, 0])
        separate = encoder.forward([self.source], 10)
        np.testing.assert_allclose(batch[1, :3, :10], separate[0], atol=1e-12)
        self.assertFalse(batch[0, 1:].any())
        self.assertFalse(batch[1, :, 10:].any())
        self.assertFalse(batch[2].any())
        self.assertFalse(batch[1, 0, 1].any())
        with self.assertRaisesRegex(ValueError, 'depth'):
            encoder.forward([self.source], 9)
        with self.assertRaisesRegex(ValueError, 'shape'):
            encoder.forward([self.source], 16, n_qubits=2)

    def test_eval_cache_reused_and_invalidated_by_source_or_weights(self):
        encoder = GraphEncoder(3, 22, 'wire')
        before = encoder.forward([self.source], 12)
        copy = before.copy()
        before[...] = 0
        np.testing.assert_array_equal(encoder.forward([self.source], 12), copy)
        self.assertEqual(encoder.cache_info()['activation_hits'], 1)
        self.assertEqual(encoder.cache_info()['activation_misses'], 1)
        after = encoder.forward([self.alternate], 12)
        self.assertFalse(np.array_equal(after, copy))
        self.assertEqual(encoder.cache_info()['topology_misses'], 2)
        encoder.params['gnn.scatter.role'][0, 0] += 1
        updated = encoder.forward([self.source], 12)
        self.assertAlmostEqual(updated[0, 0, 0, 0] - copy[0, 0, 0, 0], 1)
        self.assertEqual(encoder.cache_info()['topology_misses'], 2)
        self.assertEqual(encoder.cache_info()['activation_misses'], 3)
        encoder.forward([self.source], 12, training=True)
        grads = encoder.backward(np.ones_like(updated))
        self.assertGreater(np.linalg.norm(grads['gnn.node.weight']), 0)
        self.assertEqual(encoder.cache_info()['activation_hits'], 1)

    def test_trainable_parameters_match_finite_differences(self):
        rng = np.random.default_rng(5)
        width = 3
        for mode in ('safe', 'capacity'):
            with self.subTest(mode=mode):
                encoder = GraphEncoder(width, 11, mode)
                shape = encoder.forward([self.source], 10, training=True).shape
                dcontext = rng.normal(size=shape)
                grads = encoder.backward(dcontext)
                self.assertSetEqual(set(grads), set(encoder.params))
                epsilon = 1e-6
                for name, param in encoder.params.items():
                    self.assertTrue(np.isfinite(grads[name]).all(), name)
                    self.assertGreater(np.linalg.norm(grads[name]), 1e-9, name)
                    direction = rng.normal(size=param.shape)
                    initial = param.copy()
                    param[:] = initial + epsilon * direction
                    plus = np.sum(encoder.forward([self.source], 10) * dcontext)
                    param[:] = initial - epsilon * direction
                    minus = np.sum(encoder.forward([self.source], 10) * dcontext)
                    param[:] = initial
                    self.assertAlmostEqual((plus - minus) / (2 * epsilon),
                                           np.sum(grads[name] * direction), places=7, msg=name)

        wire = GraphEncoder(width, 11, 'wire')
        self.assertEqual({key: value.shape for key, value in wire.params.items()},
                         {key: value.shape for key, value in encoder.params.items()})
        capacity = encoder.forward([self.source], 10)
        alternate_capacity = encoder.forward([self.alternate], 10)
        np.testing.assert_array_equal(capacity[0, :, 3], alternate_capacity[0, :, 3])
        a, b = wire.forward([self.source, self.alternate], 10)
        self.assertFalse(np.array_equal(a[:, 3], b[:, 3]))

    def test_empty_batch_member_has_zero_gradients(self):
        encoder = GraphEncoder(4, 22)
        context = encoder.forward([circuit(2)], 0, training=True)
        self.assertEqual(context.shape, (1, 2, 0, 4))
        self.assertTrue(all(not grad.any() for grad in encoder.backward(context).values()))


if __name__ == '__main__':
    unittest.main()
