"""Reproducible experiments with full dataset, checkpoint and per-candidate records."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import audit_semantic_overlap, audit_split_overlap, make_dataset
from .engine import System, optimize, train
from .quantum import tokens


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    libs = {}
    for value in ["numpy", "matplotlib", "pytest", "torch", "pyzx"]:
        try:
            libs[value] = importlib.metadata.version(value)
        except importlib.metadata.PackageNotFoundError:
            libs[value] = None
    processor = platform.processor()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                processor = line.split(":", 1)[-1].strip()
                break
    return dict(python=sys.version, platform=platform.platform(), cpu=processor,
                backend="CPU NumPy", logical_cpus=os.cpu_count(), packages=libs,
                threads={key: os.environ.get(key) for key in
                         ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]})


def corpus(cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    sets = {}
    hashes = {}
    for split, count, n, d in [
        ("train",cfg["train_count"],cfg["n_qubits"],cfg["depth"]),
        ("test",cfg["test_count"],cfg["n_qubits"],cfg["depth"]),
        ("cross_window",cfg["cross_count"],cfg["cross_qubits"],cfg["cross_depth"])
    ]:
        sets[split] = [] if count == 0 else make_dataset(
            split,count,cfg["data_seed"],n,d,
            exclude_sources=(p.source for values in sets.values() for p in values))
        path = out / f"{split}.jsonl"
        with path.open("w") as stream:
            for pair in sets[split]:
                rec = dict(metadata=pair.metadata, source=tokens(pair.source,d).tolist(),
                           target=tokens(pair.target,d).tolist())
                stream.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
        hashes[split] = digest(path)
    # Recheck actual arrays and family identities, independently of generator's split labels.
    train = sets["train"]
    def canonical_source(pair):
        return (pair.source.n_qubits, tuple(sorted((g.time, g.name, g.qubits)
                for g in pair.source.gates)))
    seen = {canonical_source(p) for p in train}
    used_families = {p.metadata["family"] for p in train}
    for split in ["test","cross_window"]:
        other = sets[split]
        if any(canonical_source(p) in seen for p in other):
            raise ValueError("identical source in training and evaluation")
        if used_families & {p.metadata["family"] for p in other}:
            raise ValueError("training family in evaluation")
    if audit_split_overlap(sets) or audit_semantic_overlap(sets):
        raise ValueError("source overlap after canonical split checks")
    return sets, hashes


def evaluate(system, pairs, split, depth, cfg):
    records, candidates, outputs = [], [], []
    for idx, pair in enumerate(pairs):
        meta = pair.metadata
        seed = cfg["eval_seed"] + idx + (100000 if split=="cross_window" else 0)
        result = optimize(system, pair.source, depth, cfg["nfe"], cfg["candidates"], seed)
        returned_ops = {(g.name,g.qubits,g.time) for g in result.circuit.gates}
        certificate = meta.get("valid_rewrite_certificate")
        removed = {(g["gate"],tuple(g["qubits"]),g["time"])
                   for g in certificate["removed_gates"]} if certificate else set()
        recovered = result.circuit.size < pair.source.size and bool(removed) and removed.isdisjoint(returned_ops)
        row = dict(split=split, idx=idx, annotated_removal=int(recovered),
                   exact_target_grid=int(np.array_equal(tokens(result.circuit,depth),tokens(pair.target,depth))), family=meta["family"], hard_negative=meta["hard_negative"],
                   gap=meta["gap_temporal"], graph_distance=meta["gap_graph"],
                   source_gates=pair.source.size, output_gates=result.circuit.size,
                   source_depth=pair.source.depth, output_depth=result.circuit.depth,
                   improved=int(result.circuit.size<pair.source.size), **result.times)
        records.append(row)
        candidates.extend(dict(split=split, idx=idx, **r) for r in result.attempts)
        outputs.append(dict(split=split,idx=idx,sample_seed=seed,
                            returned=tokens(result.circuit,depth).tolist()))
    return records, candidates, outputs


def run(cfg, out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("choose an empty output directory for a new run")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"config.json",cfg)
    sets, hashes = corpus(cfg, out/"corpus")
    manifest = dict(environment=environment(), dataset_sha256=hashes, runs=[])
    write_json(out/"manifest.json",manifest)
    for seed in cfg["seeds"]:
        for mode in cfg["modes"]:
            stem = f"{mode}-{seed}"
            folder = out / stem
            folder.mkdir()
            system = System.new(mode,cfg["width"],cfg["graph_dim"],seed,cfg["steps"])
            history = train(system,sets["train"],cfg,seed)
            write_csv(folder/"loss.csv",history)
            system.save(folder/"weights.npz")
            system = System.load(folder/"weights.npz")
            rows, attempts, outputs = [], [], []
            for split,depth in [("test",cfg["depth"]),("cross_window",cfg["cross_depth"])]:
                r, a, o = evaluate(system,sets[split],split,depth,cfg)
                rows.extend(r)
                attempts.extend(a)
                outputs.extend(o)
            write_csv(folder/"circuits.csv",rows)
            write_csv(folder/"attempts.csv",attempts)
            (folder/"returned.jsonl").write_text("".join(json.dumps(o)+"\n" for o in outputs))
            summary = dict(mode=mode,seed=seed,params=sum(v.size for v in system.params.values()),
                           training_s=history[-1]["elapsed_s"],
                           peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           checkpoint_sha256=digest(folder/"weights.npz"),
                           improvements=sum(r["improved"] for r in rows), sources=len(rows))
            manifest["runs"].append(summary)
            write_json(out/"manifest.json",manifest)
            print(stem, json.dumps(summary),flush=True)
    return manifest
