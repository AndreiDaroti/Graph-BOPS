"""Supplementary frozen-model probe using the paper's 128-evaluation chain length."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_bops.engine import System, optimize
from graph_bops.experiment import write_csv
from graph_bops.quantum import from_tokens, verify_numeric


def probe(root, out):
    out.mkdir(parents=True,exist_ok=False)
    rows, attempts = [], []
    corpus = (root/"corpus"/"cross_window.jsonl").read_text().splitlines()
    cfg=json.loads((root/"config.json").read_text())
    for mode in ("off","wire"):
        for seed in cfg["seeds"]:
            system=System.load(root/f"{mode}-{seed}"/"weights.npz")
            for idx,line in enumerate(corpus):
                source=from_tokens(np.asarray(json.loads(line)["source"]))
                generation=optimize(system,source,64,128,4,cfg["eval_seed"]+100000+idx)
                if verify_numeric(source,generation.circuit)!="equivalent":
                    raise RuntimeError("dense check failed")
                key=dict(mode=mode,seed=seed,index=idx)
                attempts.extend(dict(**key,**r) for r in generation.attempts)
                rows.append(dict(**key,gates=source.size,returned=generation.circuit.size,
                                 improved=int(generation.circuit.size<source.size),**generation.times))
    write_csv(out/"circuits.csv",rows)
    write_csv(out/"attempts.csv",attempts)
    print(len(rows),len(attempts),sum(row["improved"] for row in rows))


if __name__=="__main__":
    probe(Path(sys.argv[1]), Path(sys.argv[2]))
