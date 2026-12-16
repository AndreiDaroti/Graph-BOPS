"""Equal inference deadline sensitivity check. Late batches are logged and discarded."""
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_bops.engine import System, optimize
from graph_bops.experiment import write_csv
from graph_bops.quantum import from_tokens, verify_numeric


def timed(system, source, cfg, seed, budget_ms):
    if system.encoder:
        system.encoder.clear_cache()
    start=perf_counter()
    deadline=start+budget_ms/1000
    best=source
    attempts=[]
    batch=0
    completed=0
    while perf_counter()<deadline:
        result=optimize(system,source,cfg["depth"],cfg["nfe"],cfg["candidates"],seed+batch*1000000)
        finished=perf_counter()
        admitted=finished<=deadline
        attempts.extend(dict(batch=batch,in_budget=admitted,**a) for a in result.attempts)
        batch+=1
        if admitted:
            completed+=1
            if (result.circuit.size,result.circuit.depth)<(best.size,best.depth):
                best=result.circuit
    elapsed=perf_counter()-start
    if verify_numeric(source,best)!="equivalent":
        raise ValueError("timed selection failed validation")
    return dict(budget_ms=budget_ms,elapsed_ms=elapsed*1000,completed=completed,
                launched=batch,source_gates=source.size,returned=best.size,
                improved=int(best.size<source.size)),attempts


def main(root,out):
    cfg=json.loads((root/"config.json").read_text())
    sources=[from_tokens(np.asarray(json.loads(s)["source"]))
             for s in (root/"corpus"/"test.jsonl").read_text().splitlines()]
    rows,attempts=[],[]
    out.mkdir(parents=True,exist_ok=False)
    for seed in cfg["seeds"]:
        models={m:System.load(root/f"{m}-{seed}"/"weights.npz") for m in cfg["modes"]}
        for idx,source in enumerate(sources):
            modes=list(models)
            offset=idx%len(modes)
            for m in modes[offset:]+modes[:offset]:
                rec,tries=timed(models[m],source,cfg,cfg["eval_seed"]+idx,20)
                key=dict(mode=m,seed=seed,idx=idx)
                rows.append(dict(**key,**rec))
                attempts.extend(dict(**key,**a) for a in tries)
    write_csv(out/"runs.csv",rows)
    write_csv(out/"attempts.csv",attempts)
    for m in models:
        selected=[r for r in rows if r["mode"]==m]
        print(m,len(selected),sum(r["improved"] for r in selected),
              sum(r["completed"] for r in selected),sum(r["launched"] for r in selected))

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
