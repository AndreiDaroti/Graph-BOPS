"""Regenerate corpora, retrain two tiny models and reproduce every decoded candidate."""
import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_bops.engine import System, train
from graph_bops.experiment import corpus, evaluate


def replay(root):
    cfg=json.loads((root/"config.json").read_text())
    manifest=json.loads((root/"manifest.json").read_text())
    with TemporaryDirectory() as folder:
        sets, hashes=corpus(cfg,Path(folder))
    if hashes!=manifest["dataset_sha256"]:
        raise ValueError("regenerated corpus differs")
    for mode in ("off","wire"):
        seed=cfg["seeds"][0]
        saved=root/f"{mode}-{seed}"
        system=System.new(mode,cfg["width"],cfg["graph_dim"],seed,cfg["steps"])
        train(system,sets["train"],cfg,seed)
        checkpoint=System.load(saved/"weights.npz")
        for k,v in system.params.items():
            np.testing.assert_array_equal(v,checkpoint.params[k])
        with (saved/"attempts.csv").open() as stream:
            original=list(csv.DictReader(stream))
        regenerated=[]
        for split,d in (("test",cfg["depth"]),("cross_window",cfg["cross_depth"])):
            _,records,_=evaluate(system,sets[split],split,d,cfg)
            regenerated.extend(records)
        for a,b in zip(original,regenerated,strict=True):
            if any(a[key]!=str(b[key]) for key in ("split","idx","candidate","outcome","grid_zlib_b64")):
                raise ValueError("replayed candidate differs")
        print(mode,seed,len(system.params),"identical tensors,",len(original),"identical candidate grids")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    replay(parser.parse_args().study)
