"""Matched distance stress test on a fixed-width grid using frozen checkpoints."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_bops.data import make_distance_sweep, run_deterministic_control
from graph_bops.engine import System, optimize
from graph_bops.experiment import write_csv, write_json
from graph_bops.graph import build_graph
from graph_bops.quantum import tokens, verify_numeric


def main(study, out):
    cfg = json.loads((study/"config.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    pairs = make_distance_sweep(3,3215,n_qubits=3,depth=264)
    rows, traces, pool = [], [], []
    for index, pair in enumerate(pairs):
        meta = pair.metadata
        common = dict(index=index,group=meta["matched_group"],gap=meta["gap_temporal"],
                      graph_distance=meta["gap_graph"],gates=pair.source.size)
        pool.append(dict(**common,source=tokens(pair.source,264).tolist(),
                         target=tokens(pair.target,264).tolist()))
        for mode in ("adjacent","fixed32","shifted32","repeated","graph_guided"):
            result = run_deterministic_control(pair.source,mode,max_rounds=2,max_verifier_calls=2)
            assert verify_numeric(pair.source,result.circuit)=="equivalent"
            rows.append(dict(**common,mode=mode,seed="",returned=result.circuit.size,
                             improved=int(result.circuit.size<pair.source.size),wall_s=result.elapsed_seconds,
                             context_s=0.,cached_s=0.,edges="",nfe=0))
    for mode in cfg["modes"]:
        for seed in cfg["seeds"]:
            system = System.load(study/f"{mode}-{seed}"/"weights.npz")
            for item, pair in zip(pool,pairs):
                sampling_seed = 13000 + item["index"]
                result = optimize(system,pair.source,264,cfg["nfe"],cfg["candidates"],sampling_seed)
                assert verify_numeric(pair.source,result.circuit)=="equivalent"
                cached_s, edges = 0., 0
                if system.encoder:
                    start = perf_counter()
                    system.encoder.forward([pair.source],264)
                    cached_s = perf_counter()-start
                    edges = len(build_graph(pair.source,mode).edges)
                common = {k:v for k,v in item.items() if k not in ("source","target")}
                rows.append(dict(**common,mode=mode,seed=seed,returned=result.circuit.size,
                                 improved=int(result.circuit.size<pair.source.size),
                                 wall_s=result.times["total_s"],context_s=result.times["context_s"],
                                 cached_s=cached_s, edges=edges,nfe=result.times["candidate_nfe"]))
                traces.append(dict(index=item["index"],mode=mode,seed=seed,sampling_seed=sampling_seed,
                                   attempts=result.attempts,returned=tokens(result.circuit,264).tolist()))
    write_csv(out/"distances.csv",rows)
    write_json(out/"pairs.json",pool)
    write_json(out/"chains.json",traces)
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"]==mode]
        print(mode,sum(r["improved"] for r in group),len(group))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    main(args.study,args.out)
