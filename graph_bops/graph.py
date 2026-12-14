"""Source-only gate graphs and a trainable NumPy graph conditioner."""

from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from hashlib import blake2b
from time import perf_counter

import numpy as np

from .quantum import Circuit


_OPS = {name: i for i, name in enumerate(('h', 's', 'sdg', 't', 'tdg', 'cx'))}
_ROLES = {name: i for i, name in enumerate(('single', 'control', 'target'))}
_KINDS = {name: i for i, name in enumerate(
    ('wire_successor', 'wire_predecessor', 'candidate_successor', 'candidate_predecessor')
)}
_MODES = frozenset(('wire', 'safe', 'shuffled', 'capacity'))
_CACHE_LIMIT = 128
_MAX_CANDIDATES_PER_NODE = 2
_MAX_WIRE_LOOKAHEAD = 4
_MAX_PROOF_GATES = 8
_DIAGONAL = frozenset(('s', 'sdg', 't', 'tdg'))


@dataclass(frozen=True)
class GraphNode:
    op: str
    qubits: tuple[int, ...]
    column: int
    cells: tuple[tuple[int, int, str], ...]

    def role(self, wire: int) -> str:
        return self.cells[self.qubits.index(wire)][2]


@dataclass(frozen=True)
class GraphEdge:
    src: int
    dst: int
    kind: str
    wire: int | None
    src_role: str
    dst_role: str
    gap: int
    proof: str | None = None


@dataclass(frozen=True)
class TypedGraph:
    n_qubits: int
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]

    def statistics(self) -> dict:
        neighbors = [set() for _ in self.nodes]
        for edge in self.edges:
            neighbors[edge.src].add(edge.dst)
            neighbors[edge.dst].add(edge.src)
        visited = set()
        components = 0
        for node in range(len(self.nodes)):
            if node in visited:
                continue
            components += 1
            visited.add(node)
            pending = [node]
            while pending:
                adjacent = neighbors[pending.pop()] - visited
                visited.update(adjacent)
                pending.extend(adjacent)
        return {
            'nodes': len(self.nodes),
            'edges': len(self.edges),
            'edge_types': dict(Counter(edge.kind for edge in self.edges)),
            'absolute_time_gaps': dict(Counter(abs(edge.gap) for edge in self.edges)),
            'components': components,
        }


def _successor(nodes, first, second, wire, family='wire', proof=None):
    src, dst = nodes[first], nodes[second]
    return GraphEdge(first, second, family + '_successor', wire,
                     src.role(wire), dst.role(wire), dst.column - src.column, proof)


def _reverse(edge):
    return GraphEdge(edge.dst, edge.src, edge.kind.replace('successor', 'predecessor'),
                     edge.wire, edge.dst_role, edge.src_role, -edge.gap, edge.proof)


def _commutes(first, second):
    if set(first.qubits).isdisjoint(second.qubits):
        return True
    if first.op in _DIAGONAL and second.op in _DIAGONAL:
        return True
    if first.op in _DIAGONAL and second.op == 'cx':
        return first.qubits[0] == second.qubits[0]
    if first.op == 'cx' and second.op in _DIAGONAL:
        return first.qubits[0] == second.qubits[0]
    return False


def _candidate_proof(nodes, first, second, on_wire, columns_by_wire):
    earlier, later = nodes[first], nodes[second]
    intervening = set()
    for wire in set(earlier.qubits) | set(later.qubits):
        columns = columns_by_wire[wire]
        begin = bisect_right(columns, earlier.column)
        end = bisect_left(columns, later.column)
        if end - begin > _MAX_PROOF_GATES:
            return None
        intervening.update(on_wire[wire][begin:end])
    if not intervening:
        return 'intervening_support_disjoint'
    if len(intervening) <= _MAX_PROOF_GATES and all(
            _commutes(earlier, nodes[i]) and _commutes(later, nodes[i]) for i in intervening):
        return 'intervening_commutation_proved'
    return None


def _safe_candidates(nodes, on_wire):
    unique_pairs = {}
    columns_by_wire = [[nodes[i].column for i in wire] for wire in on_wire]
    for q, wire in enumerate(on_wire):
        for position, first in enumerate(wire):
            for second in wire[position + 1:position + 1 + _MAX_WIRE_LOOKAHEAD]:
                if nodes[second].column - nodes[first].column < 2:
                    continue
                pair = (first, second)
                previous = unique_pairs.get(pair)
                if previous is not None and _ROLES[nodes[first].role(q)] >= _ROLES[previous.src_role]:
                    continue
                proof = _candidate_proof(nodes, first, second, on_wire, columns_by_wire)
                if proof:
                    unique_pairs[pair] = _successor(nodes, first, second, q, 'candidate', proof)

    # Prefer longer links, breaking ties by time and logical role rather than row number.
    candidates = sorted(unique_pairs.values(), key=lambda edge: (
        -edge.gap, nodes[edge.src].column, _ROLES[edge.src_role], _ROLES[edge.dst_role]
    ))
    degree = [0] * len(nodes)
    accepted = []
    for edge in candidates:
        if max(degree[edge.src], degree[edge.dst]) < _MAX_CANDIDATES_PER_NODE:
            accepted.append(edge)
            degree[edge.src] += 1
            degree[edge.dst] += 1
    return accepted


def _shuffle_successors(edges, seed, protected_nodes):
    """Swap destinations within each family, preserving per-node directed degree."""
    rng = np.random.default_rng(seed)
    shuffled = []
    for family in ('wire_successor', 'candidate_successor'):
        links = []
        for edge in edges:
            if edge.kind != family:
                continue
            link = replace(edge, wire=None, proof=None)
            if edge.src in protected_nodes or edge.dst in protected_nodes:
                shuffled.append(link)
            else:
                links.append(link)
        if len(links) < 2:
            shuffled.extend(links)
            continue
        endpoints = Counter((edge.src, edge.dst) for edge in links)
        for _ in range(4 * len(links)):
            a, b = rng.integers(len(links), size=2)
            first, second = links[a], links[b]
            if first.src == second.src or first.dst == second.dst:
                continue
            cross_a = (first.src, second.dst)
            cross_b = (second.src, first.dst)
            if cross_a[0] == cross_a[1] or cross_b[0] == cross_b[1]:
                continue
            if endpoints[cross_a] or endpoints[cross_b]:
                continue
            endpoints[first.src, first.dst] -= 1
            endpoints[second.src, second.dst] -= 1
            endpoints[cross_a] += 1
            endpoints[cross_b] += 1
            links[a] = replace(first, dst=second.dst, dst_role=second.dst_role)
            links[b] = replace(second, dst=first.dst, dst_role=first.dst_role)
        shuffled.extend(links)
    return shuffled


def _shuffle_order(source):
    profiles = [[] for _ in range(source.n_qubits)]
    for gate in source.gates:
        for role, q in enumerate(gate.qubits):
            profiles[q].append((gate.time, gate.name, role))
    profiles = [tuple(profile) for profile in profiles]
    ranks = {profile: rank for rank, profile in enumerate(sorted(set(profiles)))}
    wire_ranks = [ranks[profile] for profile in profiles]
    rank_counts = Counter(wire_ranks)
    gates = sorted(source.gates, key=lambda g: (
        g.time, g.name, tuple(wire_ranks[q] for q in g.qubits), g.qubits
    ))
    # Preserve all edges on interchangeable singleton-only wires. Choosing a
    # different swap for either wire would break qubit permutation equivariance.
    tied_nodes = {i for i, gate in enumerate(gates)
                  if any(rank_counts[wire_ranks[q]] > 1 for q in gate.qubits)}
    return gates, tied_nodes


def build_graph(source: Circuit, mode: str = 'wire', *, shuffle_seed: int = 0) -> TypedGraph:
    """Build immutable source topology. Shuffled links retain their original gap feature."""
    if not isinstance(source, Circuit):
        raise TypeError('source must be a valid Circuit')
    if mode not in _MODES:
        raise ValueError(f'unknown graph mode {mode!r}')

    nodes = []
    on_wire = [[] for _ in range(source.n_qubits)]
    gates, tied_nodes = _shuffle_order(source) if mode == 'shuffled' else (source.gates, ())
    for gate in gates:
        roles = ('control', 'target') if gate.name == 'cx' else ('single',)
        cells = tuple((q, gate.time, role) for q, role in zip(gate.qubits, roles))
        node = GraphNode(gate.name, gate.qubits, gate.time, cells)
        for q in gate.qubits:
            on_wire[q].append(len(nodes))
        nodes.append(node)

    if mode == 'capacity':
        return TypedGraph(source.n_qubits, tuple(nodes), ())
    successors = [_successor(nodes, first, second, q)
                  for q, wire in enumerate(on_wire) for first, second in zip(wire, wire[1:])]
    # Stable edge order also keeps the shuffled control invariant to row renaming.
    successors.sort(key=lambda edge: (edge.src, edge.dst, _ROLES[edge.src_role]))
    if mode in ('safe', 'shuffled'):
        successors += _safe_candidates(nodes, on_wire)
    if mode == 'shuffled':
        successors = _shuffle_successors(successors, shuffle_seed, tied_nodes)
    edges = tuple(directed for edge in successors for directed in (edge, _reverse(edge)))
    return TypedGraph(source.n_qubits, tuple(nodes), edges)


@dataclass(frozen=True)
class _EncodedTopology:
    nodes: np.ndarray
    senders: np.ndarray
    receivers: np.ndarray
    edge_features: np.ndarray
    inverse_degree: np.ndarray
    cell_nodes: np.ndarray
    cell_rows: np.ndarray
    cell_columns: np.ndarray
    cell_roles: np.ndarray


def _edge_arrays(graph, mode):
    if mode == 'capacity':
        # Four local transforms per operand activate the same weights at the same
        # parameter count. These transform each gate independently.
        return [(i, i, kind, role, role, (node.column + 1) * (-1 if k % 2 else 1))
                for i, node in enumerate(graph.nodes) for _, _, role in node.cells
                for k, kind in enumerate(_KINDS)]
    return [(edge.src, edge.dst, edge.kind, edge.src_role, edge.dst_role, edge.gap)
            for edge in graph.edges]


def _encode_topology(graph, mode):
    node_features = np.zeros((len(graph.nodes), len(_OPS) + 1))
    cells = []
    for i, node in enumerate(graph.nodes):
        node_features[i, _OPS[node.op]] = 1
        node_features[i, -1] = np.log1p(node.column) / 4
        cells.extend((i, q, t, _ROLES[role]) for q, t, role in node.cells)

    edge_records = _edge_arrays(graph, mode)
    senders = np.empty(len(edge_records), dtype=np.intp)
    receivers = np.empty_like(senders)
    edge_features = np.zeros((len(edge_records), len(_KINDS) + 2 * len(_ROLES) + 1))
    for i, (sender, receiver, kind, src_role, dst_role, gap) in enumerate(edge_records):
        senders[i] = sender
        receivers[i] = receiver
        edge_features[i, _KINDS[kind]] = 1
        edge_features[i, len(_KINDS) + _ROLES[src_role]] = 1
        edge_features[i, len(_KINDS) + len(_ROLES) + _ROLES[dst_role]] = 1
        edge_features[i, -1] = np.sign(gap) * np.log1p(abs(gap)) / 4
    degrees = np.bincount(receivers, minlength=len(graph.nodes))
    cell_nodes, rows, columns, roles = np.asarray(cells, dtype=np.intp).reshape(-1, 4).T
    return _EncodedTopology(node_features, senders, receivers, edge_features,
                            (1.0 / degrees[receivers])[:, None], cell_nodes, rows, columns, roles)


@dataclass
class _LayerTape:
    states: np.ndarray
    messages: np.ndarray
    activated: np.ndarray


class GraphEncoder:
    """Two typed message-passing layers and role-aware scatter to the source grid."""

    layers = 2

    def __init__(self, dim: int, seed: int, mode: str = 'wire'):
        if dim < 1 or mode not in _MODES:
            raise ValueError('graph encoder requires a positive width and supported mode')
        self.dim = dim
        self.mode = mode
        self._seed = seed
        rng = np.random.default_rng(seed)

        def weights(width):
            return rng.normal(0, 1 / np.sqrt(width), (width, dim))

        self.params = {
            'gnn.node.weight': weights(len(_OPS) + 1),
            'gnn.node.bias': np.zeros(dim),
            'gnn.scatter.role': rng.normal(0, 0.1, (len(_ROLES), dim)),
        }
        for layer in range(self.layers):
            prefix = f'gnn.layer{layer}.'
            self.params[prefix + 'self'] = weights(dim)
            self.params[prefix + 'message'] = weights(dim)
            self.params[prefix + 'edge'] = weights(len(_KINDS) + 2 * len(_ROLES) + 1)
            self.params[prefix + 'bias'] = np.zeros(dim)

        self._topology_cache = OrderedDict()
        self._activation_cache = OrderedDict()
        self._metrics = Counter(topology_hits=0, topology_misses=0, activation_hits=0,
                                activation_misses=0, topology_seconds=0.0, activation_seconds=0.0)
        self._tape = None
        self._weight_signature = None
        self.last_graphs = ()

    def cache_info(self) -> dict:
        return {**self._metrics, 'topologies': len(self._topology_cache),
                'activations': len(self._activation_cache)}

    def clear_cache(self) -> None:
        self._topology_cache.clear()
        self._activation_cache.clear()

    @staticmethod
    def _put(cache, key, value):
        cache[key] = value
        if len(cache) > _CACHE_LIMIT:
            cache.popitem(last=False)

    def _topology(self, source):
        key = (source, self.mode)
        if key in self._topology_cache:
            self._metrics['topology_hits'] += 1
            self._topology_cache.move_to_end(key)
            return self._topology_cache[key]
        started = perf_counter()
        graph = build_graph(source, self.mode, shuffle_seed=self._seed)
        topology = _encode_topology(graph, self.mode)
        self._put(self._topology_cache, key, (graph, topology))
        self._metrics['topology_misses'] += 1
        self._metrics['topology_seconds'] += perf_counter() - started
        return graph, topology

    def _encode(self, topology, training):
        p = self.params
        h = np.tanh(topology.nodes @ p['gnn.node.weight'] + p['gnn.node.bias'])
        initial = h
        layers = []
        for layer in range(self.layers):
            prefix = f'gnn.layer{layer}.'
            messages = np.tanh(h[topology.senders] @ p[prefix + 'message']
                               + topology.edge_features @ p[prefix + 'edge'])
            z = h @ p[prefix + 'self'] + p[prefix + 'bias']
            np.add.at(z, topology.receivers, messages * topology.inverse_degree)
            activated = np.tanh(z)
            if training:
                layers.append(_LayerTape(h, messages, activated))
            h = (h + activated) / np.sqrt(2)
        cells = h[topology.cell_nodes] + p['gnn.scatter.role'][topology.cell_roles]
        return cells, (initial, layers)

    def _activate(self, source, depth, graph, topology):
        key = (source, depth, self.mode)
        if key in self._activation_cache:
            self._metrics['activation_hits'] += 1
            self._activation_cache.move_to_end(key)
            return self._activation_cache[key]
        started = perf_counter()
        cells, _ = self._encode(topology, training=False)
        context = np.zeros((graph.n_qubits, depth, self.dim), dtype=cells.dtype)
        context[topology.cell_rows, topology.cell_columns] = cells
        context.setflags(write=False)
        self._put(self._activation_cache, key, context)
        self._metrics['activation_misses'] += 1
        self._metrics['activation_seconds'] += perf_counter() - started
        return context

    def forward(self, sources, depth: int, training: bool = False, *, n_qubits=None) -> np.ndarray:
        """Encode a batch of valid sources, padding unused cells and qubit rows with zero."""
        sources = tuple(sources)
        if not sources or not all(isinstance(source, Circuit) for source in sources):
            raise ValueError('graph encoder needs a nonempty batch of valid source circuits')
        max_qubits = max(source.n_qubits for source in sources)
        if n_qubits is None:
            n_qubits = max_qubits
        if n_qubits < max_qubits or depth < 0:
            raise ValueError('graph output shape is smaller than the source batch')
        if any(source.depth > depth for source in sources):
            raise ValueError('graph output depth is smaller than the source circuit')
        if not training:
            signature = blake2b(digest_size=16)
            for param in self.params.values():
                signature.update(param.tobytes())
            current = signature.digest()
            if current != self._weight_signature:
                self._activation_cache.clear()
                self._weight_signature = current

        context = np.zeros((len(sources), n_qubits, depth, self.dim))
        graphs, tapes = [], []
        for i, source in enumerate(sources):
            graph, topology = self._topology(source)
            graphs.append(graph)
            if training:
                cells, tape = self._encode(topology, training=True)
                context[i, topology.cell_rows, topology.cell_columns] = cells
                tapes.append((topology, tape))
            else:
                context[i, :graph.n_qubits] = self._activate(source, depth, graph, topology)
        self.last_graphs = tuple(graphs)
        if training:
            self._tape = (context.shape, tapes)
        return context

    def backward(self, dcontext: np.ndarray) -> dict[str, np.ndarray]:
        """Differentiate the most recent training forward pass."""
        if self._tape is None or dcontext.shape != self._tape[0]:
            raise ValueError('graph backward needs a matching training forward pass')
        p = self.params
        grads = {name: np.zeros_like(param) for name, param in p.items()}
        for i, (topology, (initial, layers)) in enumerate(self._tape[1]):
            dcells = dcontext[i, topology.cell_rows, topology.cell_columns]
            np.add.at(grads['gnn.scatter.role'], topology.cell_roles, dcells)
            dh = np.zeros_like(initial)
            np.add.at(dh, topology.cell_nodes, dcells)
            for layer in reversed(range(self.layers)):
                prefix = f'gnn.layer{layer}.'
                tape = layers[layer]
                dz = dh * (1 - tape.activated ** 2) / np.sqrt(2)
                grads[prefix + 'self'] += tape.states.T @ dz
                grads[prefix + 'bias'] += dz.sum(axis=0)
                dh = dh / np.sqrt(2) + dz @ p[prefix + 'self'].T
                dm = dz[topology.receivers] * topology.inverse_degree * (1 - tape.messages ** 2)
                grads[prefix + 'edge'] += topology.edge_features.T @ dm
                grads[prefix + 'message'] += tape.states[topology.senders].T @ dm
                np.add.at(dh, topology.senders, dm @ p[prefix + 'message'].T)
            dz = dh * (1 - initial ** 2)
            grads['gnn.node.weight'] += topology.nodes.T @ dz
            grads['gnn.node.bias'] += dz.sum(axis=0)
        self._tape = None
        return grads
