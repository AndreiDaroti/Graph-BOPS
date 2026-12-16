"""Re-decode all recorded candidates, recompute acceptance, and check returned costs."""
import argparse
import base64
import csv
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_bops.experiment import digest
from graph_bops.quantum import from_tokens, verify, verify_numeric


def check(folder):
    folder=Path(folder)
    manifest=json.loads((folder/"manifest.json").read_text())
    corpora={}
    for split,expected in manifest["dataset_sha256"].items():
        path=folder/"corpus"/(split+".jsonl")
        if digest(path)!=expected:
            raise ValueError(f"dataset hash mismatch in {split}")
        corpora[split]=[json.loads(line) for line in path.read_text().splitlines()]
    cases=Counter()
    training_pairs=0
    for split,data in corpora.items():
        for p in data:
            source,target=(from_tokens(np.array(p[k])) for k in ("source","target"))
            if verify_numeric(source,target)!="equivalent":
                raise ValueError(f"independent dense check failed for {p['metadata']['id']}")
            training_pairs+=1
    for run in manifest["runs"]:
        arm=folder/f"{run['mode']}-{run['seed']}"
        if digest(arm/"weights.npz")!=run["checkpoint_sha256"]:
            raise ValueError(f"checkpoint digest mismatch {arm}")
        groups=defaultdict(list)
        with (arm/"attempts.csv").open() as stream:
            for r in csv.DictReader(stream):
                i,split=int(r["idx"]),r["split"]
                data=corpora[split][i]
                a=np.array(data["source"],dtype=np.int8)
                source=from_tokens(a)
                candidate=np.frombuffer(zlib.decompress(base64.b64decode(r["grid_zlib_b64"])),
                                         dtype=np.int8).reshape(a.shape)
                try:
                    b=from_tokens(candidate)
                except ValueError:
                    verdict="invalid"
                else:
                    # Independent complex128 all-basis operator check against integer decisions.
                    v=verify_numeric(source,b)
                    if v=="equivalent":
                        verdict="improved" if b.size<source.size else "non_improving"
                    else:
                        verdict=v
                    if verdict=="improved":
                        groups[split,i].append(b)
                if verdict!=r["outcome"]:
                    raise ValueError(f"candidate mismatch: {arm} {split} {i} {r} vs {verdict}")
                cases[verdict]+=1
        for line in (arm/"returned.jsonl").read_text().splitlines():
            r=json.loads(line)
            i,split=r["idx"],r["split"]
            source=from_tokens(np.array(corpora[split][i]["source"]))
            returned=from_tokens(np.array(r["returned"]))
            options=groups[split,i]
            best=min(options,key=lambda c:(c.size,c.depth)) if options else source
            if best!=returned or verify(source,returned)!="equivalent":
                raise ValueError(f"return/selection mismatch for {arm}, {split}, {i}")
    print(json.dumps(dict(runs=len(manifest["runs"]),pairs=training_pairs,
                          independent_dense_candidate_counts=cases),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    check(p.parse_args().folder)
