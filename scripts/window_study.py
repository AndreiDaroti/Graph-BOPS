"""Compare frozen whole-grid and partitioned inference on six saved 8×64 sources."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from itertools import islice
import json
from pathlib import Path
from statistics import geometric_mean
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_bops.data import run_deterministic_control
from graph_bops.engine import System
from graph_bops.experiment import digest, write_csv, write_json
from graph_bops.quantum import from_tokens, to_qasm, tokens
from graph_bops.windows import STRATEGIES, run_windows


CONTROLS = ("adjacent", "fixed32", "shifted32", "repeated", "graph_guided")
MODES = ("off", "wire")
COUNT = 6
DEPTH = 64


def load_sources(path):
    sources = []
    with path.open() as stream:
        for line in islice(stream, COUNT):
            record = json.loads(line)
            grid = np.asarray(record["source"])
            if grid.shape != (8, DEPTH):
                raise ValueError("expected Q=8 D=64")
            sources.append((record["metadata"]["family"], from_tokens(grid)))
    if len(sources) != COUNT:
        raise ValueError(f"need at least {COUNT} saved cross-window sources")
    return sources


def register(circuits, circuit):
    # Order simultaneous gates by token traversal before hashing timed QASM.
    grid = tokens(circuit, DEPTH)
    text = to_qasm(from_tokens(grid))
    key = hashlib.sha256(text.encode()).hexdigest()
    circuits.setdefault(key, dict(sha256=key, qasm=text, tokens=grid.tolist()))
    return key


def report(cfg, models, controls):
    seed = cfg["seeds"][0]
    lines = [
        "# Window study on six 8-qubit circuits",
        "",
        f"Frozen miniature models from training seed {seed} ran on the first six saved "
        "cross-window sources. Each input has 64 columns. Only source tokens enter the "
        "optimizer. An improvement requires fewer gates and exact equivalence up to global phase. "
        "Each selected local edit is rechecked, then every changed merge is verified against "
        "the original circuit. Failed checks keep the last verified state, initially the source.",
        "",
        "## Sampled models",
        "",
        f"Each invocation batches {cfg['candidates']} candidates over {cfg['nfe']} denoising "
        "steps. Whole uses one invocation, fixed uses two 32-column windows, shifted uses "
        "16 + 32 + 16 columns, and repeated runs fixed then shifted. Graph caches start "
        "cold per source and strategy. The shifted and fixed passes each cover the same "
        "number of cells as whole. Repeated covers twice as many. Wall time and verifier "
        "budgets vary.",
        "",
        "| Model | Layout | Improved | Gate ratio | Candidates | Batched calls | Candidate NFEs | Graph builds | Checks | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def summarize(rows, fields):
        ratio = geometric_mean(r["input_gates"] / r["output_gates"] for r in rows)
        counts = " | ".join(str(sum(r[f] for r in rows)) for f in fields)
        wins = sum(r["improved"] for r in rows)
        seconds = sum(r["total_s"] for r in rows)
        return f"{wins}/{len(rows)} | {ratio:.4f}× | {counts} | {seconds:.3f} |"

    for mode in MODES:
        for layout in STRATEGIES:
            rows = [r for r in models if r["mode"] == mode and r["layout"] == layout]
            fields = ("candidates", "batched_network_calls", "candidate_nfe", "graph_builds", "verifier_calls")
            lines.append(f"| {mode} | {layout} | " + summarize(rows, fields))
    lines.extend([
        "",
        "## Deterministic controls",
        "",
        "These controls propose deletions from source structure and run no denoiser. "
        "Adjacent scans consecutive operations. Window controls search within a partition. "
        "Graph-guided follows wire successors without a time limit on separation. "
        "Repeated and graph-guided can run up to two rounds. Each round proposes at most "
        "one combined deletion, checked against the entire original circuit.",
        "",
        "| Control | Improved | Gate ratio | Rounds | Graph builds | Checks | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for mode in CONTROLS:
        rows = [r for r in controls if r["mode"] == mode]
        lines.append(f"| {mode} | " + summarize(rows, ("rounds", "graph_builds", "verifier_calls")))
    wins = sum(r["improved"] for r in models)
    lines.extend([
        "",
        f"The sampled models returned {wins} improvements across {len(models)} source, model "
        "and layout combinations. Each source appears in eight combinations. These repeated "
        "observations on six circuits and one seed cannot establish a general advantage. "
        "No upstream automatic transforms or learned controller were tested.",
        "",
        "Gate ratio is the geometric mean of input gates divided by returned gates, including "
        "1× for unchanged returns. Counts and wall seconds are totals across six cases. "
        "Checks include valid candidate calls and any additional local or merge checks. "
        "An NFE is one network evaluation per chain. Batched calls evaluate multiple chains "
        "together. The raw CSV files contain per-circuit costs. The trace records candidate grids "
        "as zlib-compressed row-major int8 in base64. The circuit index groups identical timed "
        "QASM and 8×64 token returns by SHA-256.",
    ])
    return "\n".join(lines) + "\n"


def write_lines(path, records):
    with path.open("w") as stream:
        for item in records:
            stream.write(json.dumps(item, allow_nan=False, sort_keys=True) + "\n")


def run(study, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("choose an empty window study output directory")
    cfg = json.loads((study / "config.json").read_text())
    manifest = json.loads((study / "manifest.json").read_text())
    seed = cfg["seeds"][0]
    path = study / "corpus" / "cross_window.jsonl"
    corpus_hash = digest(path)
    if corpus_hash != manifest["dataset_sha256"]["cross_window"]:
        raise ValueError("saved cross-window corpus digest mismatch")
    sources = load_sources(path)
    systems, weights = {}, {}
    for mode in MODES:
        path = study / f"{mode}-{seed}" / "weights.npz"
        weights[mode] = digest(path)
        if not any(r["mode"] == mode and r["seed"] == seed and
                   r["checkpoint_sha256"] == weights[mode] for r in manifest["runs"]):
            raise ValueError(f"unverified checkpoint for {mode}-{seed}")
        systems[mode] = System.load(path)
        if systems[mode].spec["mode"] != mode or systems[mode].spec["seed"] != seed:
            raise ValueError("checkpoint specification mismatch")

    models, controls, trace, circuits = [], [], [], {}
    for idx, (family, source) in enumerate(sources):
        source_id = register(circuits, source)
        sample_seed = cfg["eval_seed"] + 100000 + idx
        common = dict(idx=idx, family=family, input_gates=source.size, source_sha256=source_id)
        for mode, system in systems.items():
            for layout in STRATEGIES:
                result = run_windows(system, source, layout, depth=DEPTH, nfe=cfg["nfe"],
                                     candidates=cfg["candidates"], seed=sample_seed)
                returned = result.circuit
                models.append(dict(**common, mode=mode, layout=layout, sample_seed=sample_seed,
                                   output_gates=returned.size, improved=int(returned.size < source.size),
                                   output_sha256=register(circuits, returned), **result.metrics))
                trace.append(dict(idx=idx, method="model", mode=mode, layout=layout,
                                  rounds=result.trace))
        for mode in CONTROLS:
            control = run_deterministic_control(source, mode, max_rounds=2, max_verifier_calls=2)
            returned = control.circuit
            controls.append(dict(**common, mode=mode, output_gates=returned.size,
                                 improved=int(returned.size < source.size),
                                 output_sha256=register(circuits, returned), rounds=control.rounds,
                                 graph_builds=control.rounds if mode == "graph_guided" else 0,
                                 proposals=control.proposals, verifier_calls=control.verifier_calls,
                                 verify_s=sum(a.verifier_seconds for a in control.attempts),
                                 total_s=control.elapsed_seconds))
            trace.append(dict(idx=idx, method="control", mode=mode,
                              attempts=[asdict(a) for a in control.attempts]))

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "models.csv", models)
    write_csv(out / "controls.csv", controls)
    write_lines(out / "trace.jsonl", trace)
    write_lines(out / "circuits.jsonl", circuits.values())
    write_json(out / "manifest.json", dict(training_seed=seed, weights_sha256=weights,
               corpus_sha256=corpus_hash, source_indices=list(range(COUNT)),
               nfe=cfg["nfe"], candidates=cfg["candidates"], eval_seed=cfg["eval_seed"],
               control_max_rounds=2, control_max_verifier_calls=2))
    text = report(cfg, models, controls)
    (out / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.out)
