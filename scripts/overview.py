"""Create a publication-style descriptive overview and aggregate budget table."""
from collections import Counter
from pathlib import Path
import csv
import json
from statistics import geometric_mean, mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graph_bops.experiment import write_csv

def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def aggregate(root):
    config=json.loads((root/"config.json").read_text())
    runs=json.loads((root/"manifest.json").read_text())["runs"]
    for mode in config["modes"]:
        models=[x for x in runs if x["mode"]==mode]
        paths=[root/f"{mode}-{x['seed']}" for x in models]
        rows=[r for p in paths for r in records(p/"circuits.csv")]
        tries=[r for p in paths for r in records(p/"attempts.csv")]
        for split in ["test","cross_window"]:
            part=[r for r in rows if r["split"]==split]
            outcomes=Counter(r["outcome"] for r in tries if r["split"]==split)
            yield dict(study=root.name,split=split,mode=mode,
                       source_seed_runs=len(part),improved=sum(int(r["improved"]) for r in part),
                       inputs=len({r["idx"] for r in part}),
                       gate_factor=geometric_mean(int(r["source_gates"])/int(r["output_gates"]) for r in part),
                       depth_factor=geometric_mean(int(r["source_depth"])/int(r["output_depth"]) for r in part),
                       candidates=outcomes.total(),verifier_calls=outcomes.total()-outcomes["invalid"],
                       nfe=sum(int(r["candidate_nfe"]) for r in part),
                       training_s_per_seed=mean(m["training_s"] for m in models),
                       inference_ms=1000*mean(float(r["total_s"]) for r in part),
                       graph_ms=1000*mean(float(r["context_s"]) for r in part),
                       **{k+"_candidates":outcomes[k] for k in
                          ("invalid","inequivalent","improved","non_improving","unknown","timeout")})

def main():
    root=Path("results")
    rows=[r for name in ["study","q8t64"] for r in aggregate(root/name)]
    write_csv(root/"aggregate.csv",rows)
    modes=["off","wire","safe","shuffled","capacity"]
    titles=["Graph off","Wire","Wire + safe","Shuffled","Capacity"]
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.7),layout="constrained")
    fig.suptitle("Verified reductions were confined to three short circuits",fontsize=16,fontweight="bold")
    ax=axes[0]
    y=np.arange(len(modes))
    for j,(seed,color) in enumerate([(17,"#00776e"),(29,"#cc641a")]):
        values=[]
        for m in modes:
            circuits=records(root/"study"/f"{m}-{seed}"/"circuits.csv")
            values.append(sum(int(r["improved"]) for r in circuits if r["split"]=="test"))
        ax.scatter(values,y+(.12 if j else -.12),s=72,label=f"Seed {seed}",color=color,zorder=3)
    ax.set_yticks(y,titles)
    ax.set_xticks(range(5))
    ax.set_xlim(-.25,4.2)
    ax.set_ylim(4.6,-.6)
    ax.set_title("3 qubits × 16 columns",loc="left")
    ax.set_xlabel("Improved sources out of 32 per seed")
    ax.grid(axis="x",alpha=.23)
    ax.legend(frameon=False,loc="lower right")
    ax=axes[1]
    vals=[r for r in rows if r["study"]=="q8t64"]
    left=np.zeros(len(modes))
    for key,title,color in [("invalid","Invalid CX","#d3dce7"),("inequivalent","Inequivalent","#385479"),("non_improving","Equivalent, no gain","#bd5f23")]:
        lengths=np.array([sum(r[key+"_candidates"] for r in vals if r["mode"]==m) for m in modes])
        ax.barh(y,lengths,left=left,height=.6,color=color,label=title)
        left+=lengths
    ax.set_yticks(y,titles)
    ax.invert_yaxis()
    ax.set_xlim(0,320)
    ax.set_xlabel("Candidate count across both seeds and cohorts")
    ax.set_title("8 qubits × 64 columns · zero reductions",loc="left")
    ax.legend(frameon=False,fontsize=9,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=3)
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    folder=Path("reports/figures")
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/"outcomes.png",dpi=175)

if __name__=="__main__":
    main()
