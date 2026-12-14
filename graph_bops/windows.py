"""Verified inference on a partition of a fixed-depth source token grid."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

from .engine import System, optimize
from .quantum import Circuit, from_tokens, tokens, verify


STRATEGIES = {
    "whole": ("whole",),
    "fixed32": ("fixed32",),
    "shifted32": ("shifted32",),
    "repeated": ("fixed32", "shifted32"),
}


def partition(depth: int, layout: str) -> tuple[tuple[int, int], ...]:
    """Disjoint half-open intervals. Keep the prefix even for a shifted pass."""
    if depth < 1 or layout not in {"whole", "fixed32", "shifted32"}:
        raise ValueError("expected positive depth and whole, fixed32 or shifted32")
    if layout == "whole":
        return ((0, depth),)
    first = 32 if layout == "fixed32" else 16
    cuts = [0, *range(first, depth, 32), depth]
    return tuple(zip(cuts, cuts[1:]))


def _verify(source, candidate):
    try:
        return verify(source, candidate)
    except TimeoutError:
        return "timeout"


@dataclass
class WindowResult:
    circuit: Circuit
    metrics: dict
    trace: list[dict]


def run_windows(system: System, source: Circuit, strategy: str, *, depth: int,
                nfe: int, candidates: int, seed: int) -> WindowResult:
    """Use only valid current source windows. Never reschedule untouched gates.

    Give each partition the same random streams when run alone or in a sequence.
    Each strategy starts with a cold graph cache. The sampler shares a context
    between candidate chains and across all the diffusion steps for one window.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy}")
    encoder = system.encoder
    if encoder is not None:
        encoder.clear_cache()
    started = perf_counter()
    current = source
    trace = []
    metrics = Counter(rounds=0, invocations=0, candidates=0, batched_network_calls=0,
                      candidate_nfe=0, cell_evaluations=0, graph_builds=0, graph_encodes=0,
                      graph_build_s=0., graph_encode_s=0., context_s=0., sampling_s=0.,
                      candidate_checks=0, local_rechecks=0, merge_checks=0, verify_parse_s=0.,
                      invalid=0, inequivalent=0, timeout=0, unknown=0, non_improving=0,
                      improved_candidates=0, local_edits=0, accepted_rounds=0)
    for layout in STRATEGIES[strategy]:
        merged = tokens(current, depth)
        record = dict(layout=layout, windows=[], merge="unchanged")
        trace.append(record)
        metrics["rounds"] += 1
        for index, (left, right) in enumerate(partition(depth, layout)):
            local = from_tokens(merged[:, left:right])
            # Reuse primary whole-circuit seeds. Disjoint streams per window.
            stream = {"whole": 0, "fixed32": 1, "shifted32": 2}[layout] + 3 * index
            local_seed = seed + stream * 1_000_000
            before = encoder.cache_info() if encoder is not None else {}
            generation = optimize(system, local, right-left, nfe, candidates, local_seed)
            after = encoder.cache_info() if encoder is not None else {}
            timing = generation.times
            counts = Counter(a["outcome"] for a in generation.attempts)
            calls = len(generation.attempts)
            work = dict(
                invocations=1, candidates=calls, candidate_checks=calls - counts["invalid"],
                batched_network_calls=timing["batched_network_calls"],
                candidate_nfe=timing["candidate_nfe"],
                cell_evaluations=local.n_qubits * (right-left) * timing["candidate_nfe"],
                graph_builds=after.get("topology_misses", 0) - before.get("topology_misses", 0),
                graph_encodes=after.get("activation_misses", 0) - before.get("activation_misses", 0),
                graph_build_s=after.get("topology_seconds", 0.) - before.get("topology_seconds", 0.),
                graph_encode_s=after.get("activation_seconds", 0.) - before.get("activation_seconds", 0.),
                context_s=timing["context_s"], sampling_s=timing["sampling_s"],
                verify_parse_s=sum(a["parse_verify_s"] for a in generation.attempts),
                improved_candidates=counts["improved"],
            )
            metrics.update(work)
            metrics.update({k: v for k, v in counts.items() if k != "improved"})
            selected = generation.circuit
            entry = dict(start=left, stop=right, seed=local_seed, source_gates=local.size,
                         selected_gates=selected.size, local="unchanged", work=work,
                         attempts=generation.attempts)
            record["windows"].append(entry)
            if selected.size >= local.size:
                continue
            if selected.depth > right-left or selected.n_qubits != local.n_qubits:
                entry["local"] = "out_of_bounds"
                continue
            # Independently recheck the selected local edit before reinsertion.
            begin = perf_counter()
            entry["local"] = _verify(local, selected)
            metrics["verify_parse_s"] += perf_counter() - begin
            metrics["local_rechecks"] += 1
            if entry["local"] == "equivalent":
                merged[:, left:right] = tokens(selected, right-left)
                metrics["local_edits"] += 1
        proposed = from_tokens(merged)
        if proposed.size < current.size:
            begin = perf_counter()
            record["merge"] = _verify(source, proposed)
            metrics["verify_parse_s"] += perf_counter() - begin
            metrics["merge_checks"] += 1
            if record["merge"] == "equivalent":
                current = proposed
                metrics["accepted_rounds"] += 1
            # A failed merge leaves the last verified state in place.
    metrics["verifier_calls"] = (metrics["candidate_checks"] + metrics["local_rechecks"]
                                  + metrics["merge_checks"])
    metrics["total_s"] = perf_counter() - started
    return WindowResult(current, dict(metrics), trace)
