"""Verified Clifford+T diagnostics with fixed schedule and template splits."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
import random
from time import perf_counter
from types import MappingProxyType

import numpy as np

from .graph import build_graph
from .quantum import Circuit, Gate, permute, to_qasm, unitary, verify


WINDOW_WIDTH = 32
DISTANCE_SWEEP = (0, 8, 16, 32, 64, 128, 256)
_INVERSE = {"h": "h", "s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "cx": "cx"}
_PHASES = frozenset(("s", "sdg", "t", "tdg"))


@dataclass(frozen=True)
class Pair:
    source: Circuit
    target: Circuit
    metadata: dict


@dataclass(frozen=True)
class _Template:
    family: str
    tier: int
    operations: tuple[tuple[str, tuple[int, ...]], ...]
    removed: tuple[int, ...]
    rule: str
    fixed_times: tuple[int, ...] = ()

    @property
    def width(self) -> int:
        return 1 + max(q for _, qubits in self.operations for q in qubits)


def _pair(family, tier, first, wire=(0,), middle=(), *, times=(), negative=False):
    operations = ((first, wire), *middle, (_INVERSE[first], wire))
    if negative:
        return _Template(family, tier, operations, (), "noncommuting near-match", times)
    rules = {0: "adjacent inverse", 1: "disjoint inverse", 2: "commuting inverse",
             3: "inverse after commuting an overlapping CX"}
    # Cross-window cases use the same algebraic rules as the in-window cases.
    rule = rules[tier] if tier in rules else rules[2 if middle else 1]
    return _Template(family, tier, operations, (0, len(operations) - 1), rule, times)


def _nested(family, outer, inner):
    return _Template(family, 3, ((outer, (0,)), (inner, (0,)), (_INVERSE[inner], (0,)),
                                 (_INVERSE[outer], (0,))), (0, 1, 2, 3),
                     "cancel the inner inverse, then the outer inverse")


def _two_disjoint_h():
    return _Template("disjoint_nested_h", 1,
                     (("h", (0,)), ("h", (1,)), ("h", (1,)), ("h", (0,))),
                     (0, 1, 2, 3), "cancel the independent inverses on the two wires")


_TEMPLATES = MappingProxyType({
    "train": (
        _pair("local_h", 0, "h"),
        _pair("local_t", 0, "t"),
        _nested("nested_s_s", "s", "s"),
        _pair("local_cx", 0, "cx", (0, 1)),
        _pair("disjoint_t", 1, "t"),
        _pair("phase_s_over_t", 2, "s", middle=(("t", (0,)),)),
        _nested("nested_h_t", "h", "t"),
        _pair("cx_shared_control", 3, "cx", (0, 1), (("cx", (0, 2)),)),
        _pair("blocked_h_s_h", 3, "h", middle=(("s", (0,)),), negative=True),
    ),
    "dev": (
        _pair("disjoint_sdg", 1, "sdg"),
        _pair("phase_t_over_s", 2, "t", middle=(("s", (0,)),)),
        _nested("nested_h_s", "h", "s"),
        _pair("blocked_h_t_h", 3, "h", middle=(("t", (0,)),), negative=True),
    ),
    "test": (
        _pair("disjoint_s", 1, "s"),
        _two_disjoint_h(),
        _pair("cx_control_s", 2, "cx", (0, 1), (("s", (0,)),)),
        _pair("phase_sdg_over_tdg_chain", 2, "sdg",
              middle=(("tdg", (0,)), ("tdg", (0,)))),
        _nested("nested_t_h", "t", "h"),
        _pair("cx_shared_target", 3, "cx", (0, 1), (("cx", (2, 1)),)),
        _pair("blocked_h_sdg_h", 3, "h", middle=(("sdg", (0,)),), negative=True),
        _pair("blocked_cx_target_phase", 3, "cx", (0, 1), (("t", (1,)),), negative=True),
    ),
    "cross_window": (
        _pair("cross_short_phase", 4, "s", middle=(("tdg", (0,)),), times=(29, 32, 36)),
        _pair("cross_long_tdg", 4, "tdg", times=(10, 44)),
        _pair("cross_short_cx_control_phase", 4, "cx", (0, 1), (("t", (0,)),),
              times=(28, 31, 35)),
        _pair("cross_long_shared_cx_chain", 4, "cx", (0, 1),
              (("cx", (0, 2)), ("cx", (0, 3))), times=(8, 26, 42, 55)),
        _pair("cross_blocked_cx", 4, "cx", (0, 1), (("cx", (1, 2)),),
              times=(26, 31, 39), negative=True),
    ),
    "distance_sweep": (
        _pair("matched_distance_tdag", 1, "tdg"),
    ),
})
FAMILIES_BY_SPLIT = MappingProxyType({
    split: tuple(template.family for template in templates)
    for split, templates in _TEMPLATES.items()
})


def _template_key(template):
    relabel = {}
    return tuple((name, tuple(relabel.setdefault(q, len(relabel)) for q in qubits))
                 for name, qubits in template.operations)


def validate_template_splits() -> None:
    """Reject repeated operation words across held-out splits, modulo wire relabeling."""
    owners = {}
    # The separate distance sweep intentionally varies only the geometry of an
    # easy inverse motif also represented in the cross-window diagnostic.
    for split in ("train", "dev", "test", "cross_window"):
        for template in _TEMPLATES[split]:
            if owners.setdefault(_template_key(template), split) != split:
                raise ValueError(f"{template.family} operation word occurs in another split")


def _remove(circuit: Circuit, gates) -> Circuit:
    deleted = frozenset(gates)
    return Circuit(circuit.n_qubits, tuple(g for g in circuit.gates if g not in deleted))


def _combine(n_qubits, motif, filler):
    # Match token decoder traversal so serialized arrays preserve graph node IDs.
    return Circuit(n_qubits, tuple(sorted((*motif, *filler),
                                         key=lambda gate: (gate.time, gate.qubits[0]))))


def _schedule_key(circuit: Circuit, *, normalize_wires=False):
    relabel = list(range(circuit.n_qubits))
    if normalize_wires:
        signatures = [[] for _ in relabel]
        for gate in circuit.gates:
            for role, qubit in enumerate(gate.qubits):
                signatures[qubit].append((gate.time, gate.name, role))
        # With at most one CX per column, tied signatures can only describe
        # independent identical single-wire histories (including unused wires).
        for canonical, original in enumerate(sorted(relabel, key=signatures.__getitem__)):
            relabel[original] = canonical
    schedule = tuple(sorted((g.time, g.name, tuple(relabel[q] for q in g.qubits))
                            for g in circuit.gates))
    return circuit.n_qubits, schedule


def circuit_hash(circuit: Circuit, *, normalize_wires=False) -> str:
    """Hash scheduled gate content independently of storage order within a column."""
    key = _schedule_key(circuit, normalize_wires=normalize_wires)
    return sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def audit_split_overlap(datasets) -> list[tuple[str, str, str]]:
    """Return cross-split collisions allowing arbitrary register renaming."""
    seen = {}
    collisions = []
    for split, pairs in datasets.items():
        for pair in pairs:
            signature = circuit_hash(pair.source, normalize_wires=True)
            previous = seen.setdefault(signature, split)
            if previous != split:
                collisions.append((previous, split, signature))
    return collisions


@lru_cache(maxsize=4)
def _basis_permutations(width):
    basis = np.arange(1 << width)
    return tuple((mapping, sum(((basis >> new) & 1) << old
                               for old, new in enumerate(mapping)))
                 for mapping in permutations(range(width)))


def _semantic_key(circuit):
    matrix = unitary(circuit)
    candidates = []
    for mapping, order in _basis_permutations(circuit.n_qubits):
        values = matrix[np.ix_(order, order)].ravel()
        pivot = values[np.flatnonzero(np.abs(values) > 1e-10)[0]]
        aligned = values * (pivot.conjugate() / abs(pivot))
        key = np.rint(np.concatenate((aligned.real, aligned.imag)) * 1e8)
        candidates.append((key.astype("<i8").tobytes(), mapping))
    return min(candidates)


def audit_semantic_overlap(datasets, max_width=4) -> list[tuple[str, str, str, str]]:
    """Screen small partitions for equal unitaries modulo phase and wire labels.

    Quantized numerical fingerprints find candidates, then the exact verifier
    confirms every reported collision. Wider circuits use audit_split_overlap.
    """
    if not 1 <= max_width <= 4:
        raise ValueError("the semantic screen enumerates wire permutations at widths 1–4")
    seen = {}
    collisions = []
    for split, pairs in datasets.items():
        for pair in pairs:
            if pair.source.n_qubits > max_width:
                continue
            key, mapping = _semantic_key(pair.source)
            previous = seen.setdefault((pair.source.n_qubits, key), [])
            if previous:
                relabeled = permute(pair.source, mapping)
                for previous_split, previous_id, previous_source in previous:
                    if previous_split != split and verify(previous_source, relabeled) == "equivalent":
                        collisions.append((previous_split, split, previous_id, pair.metadata["id"]))
                previous.append((split, pair.metadata["id"], relabeled))
            else:
                previous.append((split, pair.metadata["id"], permute(pair.source, mapping)))
    return collisions


def _motif_times(template, depth, rng):
    if template.fixed_times:
        return template.fixed_times
    n_gates = len(template.operations)
    max_gap = depth - 4
    if template.tier == 0:
        gap = 0
    else:
        minimum = max(n_gates - 2, int(template.tier == 1))
        gaps = tuple(g for g in DISTANCE_SWEEP if minimum <= g <= max_gap)
        # Keep multiple distinct temporal strata even on the depth-16 smoke grid.
        gap = rng.choice(tuple(sorted({minimum, min(minimum + 3, max_gap), *gaps})))
    start = rng.randint(1, depth - gap - 3)
    end = start + gap + 1
    middle = sorted(rng.sample(range(start + 1, end), n_gates - 2))
    return start, *middle, end


def _make_motif(template, times, qubits):
    return tuple(Gate(name, tuple(qubits[q] for q in wires), time)
                 for (name, wires), time in zip(template.operations, times, strict=True))


def _filler(rng, n_qubits, depth, motif_wires, start, end, occupancy, split,
            *, use_cx=False, reserved_times=()):
    free = [q for q in range(n_qubits) if q not in motif_wires]
    cells = [(q, t) for q in free for t in range(depth)]
    if not free:
        cells = [(q, t) for q in range(n_qubits) for t in range(depth)
                 if t < start or t > end]

    gates = []
    if use_cx and len(free) >= 2:
        possible_times = [time for time in range(1, depth - 1) if time not in reserved_times]
        time = rng.choice(possible_times)
        pair = tuple(rng.sample(free, 2))
        gates.append(Gate("cx", pair, time))
        cells = [(q, t) for q, t in cells if t != time or q not in pair]

    fixed = {rng.choice([(q, t) for q, t in cells if t == anchor])
             for anchor in (0, depth - 1)}
    remaining = [cell for cell in cells if cell not in fixed]
    n_single = max(len(fixed), round(occupancy * len(cells)))
    chosen = fixed.union(rng.sample(remaining, n_single - len(fixed)))
    phase_choices = {
        "train": (("s", "t"),),
        "dev": (("sdg", "tdg"),),
        "test": (("s", "t"), ("sdg", "tdg")),
        "cross_window": (("s", "t"), ("sdg", "tdg")),
        "distance_sweep": (("s", "t"), ("sdg", "tdg")),
    }[split]
    for wire in range(n_qubits):
        phases = rng.choice(phase_choices)
        h_parity = rng.randrange(2)
        for index, time in enumerate(sorted(t for q, t in chosen if q == wire)):
            name = "h" if index % 2 == h_parity else rng.choice(phases)
            gates.append(Gate(name, (wire,), time))
    return tuple(gates)


def _graph_distance(circuit, anchors, mode):
    graph = build_graph(circuit, mode=mode)
    node_ids = {(node.op, node.qubits, node.column): i for i, node in enumerate(graph.nodes)}
    start, end = (node_ids[(gate.name, gate.qubits, gate.time)] for gate in anchors)
    neighbors = [[] for _ in graph.nodes]
    for edge in graph.edges:
        neighbors[edge.src].append(edge.dst)
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        node, distance = queue.popleft()
        if node == end:
            return distance
        for other in neighbors[node]:
            if other not in seen:
                queue.append((other, distance + 1))
                seen.add(other)
    return None


def _gate_record(gate):
    return {"gate": gate.name, "qubits": list(gate.qubits), "time": gate.time}


def _example(split, seed, index, template, n_qubits, depth, motif, filler, occupancy,
             *, matched_group=None):
    source = _combine(n_qubits, motif, filler)
    removed = tuple(motif[i] for i in template.removed)
    target = _remove(source, removed)
    verdict = verify(source, target)
    if verdict != "equivalent":
        raise RuntimeError(f"unverified {template.family} target: {verdict}")

    endpoints = motif[0], motif[-1]
    negative = not removed
    deletion_verdict = verify(source, _remove(source, endpoints)) if negative else None
    if negative and deletion_verdict != "inequivalent":
        raise RuntimeError(f"unconfirmed {template.family} near-match: {deletion_verdict}")
    start, end = (gate.time for gate in endpoints)
    wire_gap = _graph_distance(source, endpoints, "wire")
    safe_gap = _graph_distance(source, endpoints, "safe")
    metadata = {
        "id": f"{split}-{seed}-{n_qubits}x{depth}-{index:05d}",
        "seed": seed,
        "family": template.family,
        "rule_template_family": template.family,
        "split": split,
        "train_split": split,
        "tier": template.tier,
        "n_qubits": n_qubits,
        "grid_depth": depth,
        "source_qasm": to_qasm(source),
        "target_qasm": to_qasm(target),
        "source_depth": source.depth,
        "target_depth": target.depth,
        "source_gate_count": source.size,
        "target_gate_count": target.size,
        "source_cx_count": sum(g.name == "cx" for g in source.gates),
        "occupied_cells": sum(len(g.qubits) for g in source.gates),
        "filler_gate_count": len(filler),
        "filler_occupancy_setting": occupancy,
        "source_hash": circuit_hash(source),
        "target_hash": circuit_hash(target),
        "source_relabeling_hash": circuit_hash(source, normalize_wires=True),
        "target_verified": True,
        "verifier_outcome": verdict,
        "hard_negative": negative,
        "negative_deletion_verdict": deletion_verdict,
        "gap_temporal": end - start - 1,
        "gap_graph": safe_gap,
        "gap_graph_wire": wire_gap,
        "endpoint_times": [start, end],
        "n_motifs": len(removed) // 2,
        "n_nontrivial_interactions": sum(not set(endpoints[0].qubits).isdisjoint(g.qubits)
                                         for g in motif[1:-1]),
        "crosses_window_boundary": start // WINDOW_WIDTH != end // WINDOW_WIDTH,
        "fits_any_window": end - start < WINDOW_WIDTH,
        "window_width": WINDOW_WIDTH,
        "motif_gates": [_gate_record(gate) for gate in motif],
        "valid_rewrite_certificate": ({"rule": template.rule,
                                      "removed_gates": [_gate_record(gate) for gate in removed]}
                                      if removed else None),
        "matched_group": matched_group,
    }
    return Pair(source, target, metadata)


def make_dataset(split, count, seed, n_qubits=3, depth=16, *, exclude_sources=()) -> list[Pair]:
    """Generate verified pairs, optionally excluding sources of earlier partitions."""
    split = split.replace("-", "_")
    if split not in _TEMPLATES or split == "distance_sweep":
        raise ValueError("expected train, dev, test, or cross_window")
    if count < 0 or not 1 <= n_qubits <= 8 or depth < 6:
        raise ValueError("expected a nonnegative count, width 1–8, and depth at least 6")
    if split == "cross_window" and (n_qubits, depth) != (8, 64):
        raise ValueError("cross_window diagnostics require n_qubits=8 and depth=64")

    validate_template_splits()
    templates = [t for t in _TEMPLATES[split] if t.width <= n_qubits]
    rng = random.Random(f"graph-bops-diagnostic-v1:{split}:{seed}")
    excluded_shapes = set()
    excluded_by_unitary = {}
    for source in exclude_sources:
        if source.n_qubits == n_qubits:
            excluded_shapes.add(_schedule_key(source, normalize_wires=True))
            if n_qubits <= 4:
                key, mapping = _semantic_key(source)
                excluded_by_unitary.setdefault(key, []).append(permute(source, mapping))
    results = []
    seen = excluded_shapes.copy()
    for index in range(count):
        template = templates[index % len(templates)]
        for _ in range(256):
            wires = rng.sample(range(n_qubits), template.width)
            times = _motif_times(template, depth, rng)
            motif = _make_motif(template, times, wires)
            occupancy = rng.choice((0.25, 0.5, 0.75))
            filler = _filler(rng, n_qubits, depth, set(wires), times[0], times[-1],
                             occupancy, split, use_cx=(index // len(templates)) % 2 == 1,
                             reserved_times=tuple(g.time for g in motif if g.name == "cx"))
            source = _combine(n_qubits, motif, filler)
            signature = _schedule_key(source, normalize_wires=True)
            if signature in seen:
                continue
            if excluded_by_unitary:
                key, mapping = _semantic_key(source)
                matches = excluded_by_unitary.get(key, ())
                if matches and any(verify(permute(source, mapping), other) == "equivalent"
                                   for other in matches):
                    continue
            seen.add(signature)
            break
        else:
            raise ValueError("could not draw another unique source at this width and depth")
        results.append(_example(split, seed, index, template, n_qubits, depth, motif, filler,
                                occupancy))
    return results


def make_distance_sweep(count_per_gap, seed, n_qubits=3, depth=264, gaps=DISTANCE_SWEEP):
    """Generate matched fixed-depth groups whose only edit is the inverse endpoint time."""
    gaps = tuple(gaps)
    if (count_per_gap < 0 or not 2 <= n_qubits <= 8 or depth < 6 or not gaps
            or len(set(gaps)) != len(gaps) or min(gaps) < 0 or max(gaps) > depth - 4):
        raise ValueError("expected distinct feasible gaps, width 2–8, and nonnegative count")
    split = "distance_sweep"
    template, = _TEMPLATES[split]
    rng = random.Random(f"graph-bops-diagnostic-v1:{split}:{seed}")
    results = []
    for group in range(count_per_gap):
        wire = rng.randrange(n_qubits)
        start = rng.randint(1, depth - max(gaps) - 3)
        occupancy = rng.choice((0.25, 0.5, 0.75))
        filler = _filler(rng, n_qubits, depth, {wire}, start, depth - 2, occupancy, split)
        for gap in gaps:
            motif = _make_motif(template, (start, start + gap + 1), (wire,))
            results.append(_example(split, seed, len(results), template, n_qubits, depth,
                                    motif, filler, occupancy, matched_group=group))
    return results


@dataclass(frozen=True)
class ControlAttempt:
    pass_index: int
    window_offset: int | None
    proposed_pairs: tuple[tuple[Gate, Gate], ...]
    source_size: int
    candidate_size: int
    verdict: str
    accepted: bool
    verifier_seconds: float


@dataclass(frozen=True)
class ControlResult:
    circuit: Circuit
    attempts: tuple[ControlAttempt, ...]
    rounds: int
    elapsed_seconds: float

    @property
    def verifier_calls(self) -> int:
        return len(self.attempts)

    @property
    def proposals(self) -> int:
        return len(self.attempts)


def _commutes(first: Gate, second: Gate) -> bool:
    if set(first.qubits).isdisjoint(second.qubits):
        return True
    if first.name == second.name == "cx":
        ac, at = first.qubits
        bc, bt = second.qubits
        # A control can be changed by another CX only when it is the other's target.
        return ac != bt and bc != at
    if first.name == "cx":
        return second.name in _PHASES and second.qubits[0] == first.qubits[0]
    if second.name == "cx":
        return first.name in _PHASES and first.qubits[0] == second.qubits[0]
    return first.name == second.name or first.name in _PHASES and second.name in _PHASES


def _wire_interventions(source):
    graph = build_graph(source, mode="wire")
    successors = {(edge.src, edge.wire): edge.dst for edge in graph.edges
                  if edge.kind == "wire_successor"}
    # Graph nodes follow the canonical Circuit order.
    def follow(first):
        frontier = {wire: successors.get((first, wire))
                    for wire in source.gates[first].qubits}
        while active := [node for node in frontier.values() if node is not None]:
            node = min(active)
            yield node
            for wire, pending in frontier.items():
                if pending == node:
                    frontier[wire] = successors.get((node, wire))
    return follow


def _select_pairs(source, mode, width, offset):
    gates = source.gates
    if mode == "graph_guided":
        successors = _wire_interventions(source)
    elif mode == "adjacent":
        def successors(first):
            return range(first + 1, min(len(gates), first + 2))
    else:
        def successors(first):
            return range(first + 1, len(gates))

    removed = set()
    pairs = []
    for first_id, first in enumerate(gates):
        if first_id in removed:
            continue
        for second_id in successors(first_id):
            second = gates[second_id]
            if offset is not None:
                if (first.time - offset) // width != (second.time - offset) // width:
                    break
            if second_id in removed:
                continue
            if _INVERSE[first.name] == second.name and first.qubits == second.qubits:
                removed.update((first_id, second_id))
                pairs.append((first, second))
                break
            if not _commutes(first, second):
                break
    return tuple(pairs)


def run_deterministic_control(source, mode, window_width=32, max_rounds=3,
                              max_verifier_calls=8) -> ControlResult:
    """Propose legal endpoint deletions and verify each candidate against the entire input."""
    modes = ("adjacent", "fixed32", "shifted32", "repeated", "graph_guided")
    if mode not in modes:
        raise ValueError(f"expected a control mode in {modes}")
    if window_width < 2 or max_rounds < 0 or max_verifier_calls < 0:
        raise ValueError("expected window width >= 2 and nonnegative search budgets")
    half = window_width // 2
    offsets = {
        "adjacent": (None,),
        "fixed32": (0,),
        "shifted32": (half,),
        "repeated": tuple(0 if i % 2 == 0 else half for i in range(max_rounds)),
        "graph_guided": (None,) * max_rounds,
    }[mode]

    started = perf_counter()
    current = source
    attempts = []
    rounds = stalled = 0
    for pass_index, offset in enumerate(offsets[:max_rounds]):
        if len(attempts) >= max_verifier_calls:
            break
        rounds += 1
        pairs = _select_pairs(current, mode, window_width, offset)
        accepted = False
        if pairs:
            candidate = _remove(current, (gate for pair in pairs for gate in pair))
            verification_started = perf_counter()
            verdict = verify(source, candidate)
            seconds = perf_counter() - verification_started
            accepted = verdict == "equivalent" and candidate.size < current.size
            attempts.append(ControlAttempt(pass_index, offset, pairs, current.size,
                                           candidate.size, verdict, accepted, seconds))
            if accepted:
                current = candidate
        stalled = 0 if accepted else stalled + 1
        if stalled >= (2 if mode == "repeated" else 1):
            break
    return ControlResult(current, tuple(attempts), rounds, perf_counter() - started)
