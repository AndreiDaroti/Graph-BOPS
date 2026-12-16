#!/usr/bin/env python3
"""Summarize a complete graph_bops experiment directory."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def num(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def mean(xs):
    xs = [x for x in xs if math.isfinite(x)]
    return sum(xs) / len(xs) if xs else math.nan


def geo_mean(xs):
    xs = [x for x in xs if math.isfinite(x) and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", type=Path, help="completed experiment directory")
    args = ap.parse_args()
    root = args.study.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    cfg = json.loads((root / "config.json").read_text())
    expected = {(m, str(s)) for m in cfg["modes"] for s in cfg["seeds"]}
    found = {(r["mode"], str(r["seed"])) for r in manifest.get("runs", [])}
    if expected != found:
        raise SystemExit(f"Refusing incomplete study: expected {len(expected)} runs, found {len(found)}")
    run_data = {}
    for mode, seed in sorted(expected):
        folder = root / f"{mode}-{seed}"
        paths = [folder / x for x in ("circuits.csv", "attempts.csv", "loss.csv")]
        if not all(p.is_file() and p.stat().st_size for p in paths):
            raise SystemExit(f"Refusing incomplete study: missing/empty file in {folder}")
        circuits, attempts, loss = map(read_csv, paths)
        expected_n = cfg["test_count"] + cfg["cross_count"]
        if len(circuits) != expected_n or len(loss) != cfg["updates"]:
            raise SystemExit(f"Refusing incomplete study: empty records in {folder}")
        for split, count in (("test", cfg["test_count"]), ("cross_window", cfg["cross_count"])):
            subset = [r for r in circuits if r["split"] == split]
            wanted = set(range(count))
            if len(subset) != count or {int(r["idx"]) for r in subset} != wanted:
                raise SystemExit(f"Refusing incomplete study: {mode}-{seed} {split} source indices incomplete")
            if len([a for a in attempts if a["split"] == split]) != count * cfg["candidates"]:
                raise SystemExit(f"Refusing incomplete study: {mode}-{seed} {split} attempts incomplete")
        run_data[(mode, seed)] = (circuits, attempts, loss)

    targets = {}
    for split in ("test","cross_window"):
        data = (root/"corpus"/(split+".jsonl")).read_text().splitlines()
        targets[split] = [json.loads(line)["metadata"]["target_gate_count"] for line in data]
    arm_rows, strata_rows, failure_rows, paired_rows = [], [], [], []
    for (mode, seed), (rows, attempts, loss) in run_data.items():
        for split in sorted({r["split"] for r in rows}):
            sub = [r for r in rows if r["split"] == split]
            statuses = Counter(a["outcome"] for a in attempts if a["split"] == split)
            total_attempts = sum(statuses.values())
            confirmed = {a["idx"] for a in attempts if a["split"] == split
                         and a["outcome"] in ("improved","non_improving")}
            positives = [r for r in sub if r["hard_negative"] == "False"]
            def matched(row):
                return targets[split][int(row["idx"])]
            def reduction(measure):
                ratios = []
                for row in sub:
                    denom = int(row["output_" + measure])
                    if denom == 0:
                        return None
                    ratios.append(int(row["source_" + measure]) / denom)
                return geo_mean(ratios)
            failure_rows.append(dict(mode=mode, seed=seed, split=split, attempts=total_attempts,
                                     **{k: statuses[k] for k in ("improved", "non_improving", "inequivalent", "invalid", "unknown", "timeout")},
                                     outcome_distribution="; ".join(f"{k}={v}" for k,v in sorted(statuses.items()))))
            arm_rows.append(dict(mode=mode, seed=seed, split=split, n_sources=len(sub),
                improved_rate=mean([num(r,"improved") for r in sub]),
                no_verified_candidate=len(sub)-len(confirmed),
                gate_reduction_x=reduction("gates"), depth_reduction_x=reduction("depth"),
                positives=len(positives),
                target_grid_matches=sum(int(r["exact_target_grid"]) for r in positives),
                annotated_removals=sum(int(r["annotated_removal"]) for r in positives),
                target_cost_reached=sum(int(r["output_gates"]) <= matched(r) for r in positives),
                target_cost_beaten=sum(int(r["output_gates"]) < matched(r) for r in positives),
                output_source_gate_ratio=geo_mean([num(r,"output_gates")/num(r,"source_gates") for r in sub if num(r,"source_gates")>0 and num(r,"output_gates")>0]),
                output_source_depth_ratio=geo_mean([num(r,"output_depth")/num(r,"source_depth") for r in sub if num(r,"source_depth")>0 and num(r,"output_depth")>0]),
                context_s=mean([num(r,"context_s") for r in sub]),
                sampler_s=mean([num(r,"sampling_s") for r in sub]),
                verifier_s=mean([num(r,"verify_and_parse_s") for r in sub]),
                train_s=next((r["training_s"] for r in manifest["runs"] if r["mode"]==mode and str(r["seed"])==seed),""),
                wall_s=mean([num(r,"total_s") for r in sub]),
                loss_initial=num(loss[0],"loss"), loss_final=num(loss[-1],"loss"),
                loss_first25_mean=mean([num(x,"loss") for x in loss[:25]]),
                loss_last25_mean=mean([num(x,"loss") for x in loss[-25:]]),
                parameters=next((r["params"] for r in manifest["runs"] if r["mode"]==mode and str(r["seed"])==seed),"")))
            # Descriptive bins; avoid implying inferential subgroup effects.
            groups = defaultdict(list)
            for r in sub:
                dist, gates, gap = num(r,"graph_distance"), num(r,"source_gates"), num(r,"gap")
                db = "unknown" if not math.isfinite(dist) else ("0" if dist == 0 else ("1-2" if dist <= 2 else "3+"))
                cb = "unknown" if not math.isfinite(gates) else ("small" if gates <= 12 else ("medium" if gates <= 24 else "large"))
                tb = "unknown" if not math.isfinite(gap) else ("0" if gap == 0 else ("1-4" if gap <= 4 else ("5-8" if gap <= 8 else "9+")))
                groups[(db,cb,tb,r.get("family","unknown"),r.get("hard_negative","unknown"))].append(r)
            for (db,cb,tb,family,hard_negative), vals in sorted(groups.items()):
                strata_rows.append(dict(mode=mode,seed=seed,split=split,graph_distance_bin=db,source_gate_bin=cb,temporal_gap_bin=tb,family=family,hard_negative=hard_negative,n_sources=len(vals),
                    improved_rate=mean([num(r,"improved") for r in vals]),
                    gate_ratio=geo_mean([num(r,"output_gates")/num(r,"source_gates") for r in vals if num(r,"output_gates")>0 and num(r,"source_gates")>0]),
                    depth_ratio=geo_mean([num(r,"output_depth")/num(r,"source_depth") for r in vals if num(r,"output_depth")>0 and num(r,"source_depth")>0])))

    # Paired source bootstrap: resample source indices once and average within-seed paired contrasts.
    import random
    reference = cfg["modes"][0]
    for other in cfg["modes"][1:]:
        for split in ("test", "cross_window"):
            byseed = {}
            for seed in map(str,cfg["seeds"]):
                a = {int(r["idx"]): num(r,"improved") for r in run_data[(reference,seed)][0] if r["split"]==split}
                b = {int(r["idx"]): num(r,"improved") for r in run_data[(other,seed)][0] if r["split"]==split}
                common = sorted(a.keys() & b.keys()); byseed[seed] = [b[i]-a[i] for i in common]
            n = min(map(len, byseed.values()))
            if not n: continue
            obs = mean([mean(v) for v in byseed.values()])
            rng = random.Random(8021 + sum(map(ord, other+split)))
            draws=[]
            for _ in range(2000):
                ix=[rng.randrange(n) for _ in range(n)]
                draws.append(mean([mean([byseed[s][i] for i in ix]) for s in byseed]))
            draws.sort()
            paired_rows.append(dict(reference=reference,mode=other,split=split,n_sources=n,n_seeds=len(byseed),
                mean_paired_improved_rate_delta=obs,source_bootstrap_95_low=draws[49],source_bootstrap_95_high=draws[1949],
                interpretation="descriptive source-resampling interval; two seeds are not independent population replicates"))

    out= root/"reports"; (out/"figures").mkdir(parents=True,exist_ok=True)
    write_csv(root/"summary.csv",arm_rows,list(arm_rows[0]))
    write_csv(root/"strata.csv",strata_rows,list(strata_rows[0]) if strata_rows else ["mode","seed","split","graph_distance_bin","source_gate_bin","n_sources","improved_rate","gate_ratio","depth_ratio"])
    write_csv(root/"failures.csv",failure_rows,list(failure_rows[0]))
    write_csv(root/"paired.csv",paired_rows,list(paired_rows[0]) if paired_rows else ["reference","mode","split","n_sources","n_seeds","mean_paired_improved_rate_delta","source_bootstrap_95_low","source_bootstrap_95_high","interpretation"])
    lines=["# Experiment results", "", "## Design", "", f"Modes: {', '.join(cfg['modes'])}; seeds: {', '.join(map(str,cfg['seeds']))}.",
           f"Training examples: {cfg['train_count']}; test sources: {cfg['test_count']}; cross-window sources: {cfg['cross_count']}. Model width {cfg['width']}, graph dimension {cfg['graph_dim']}, steps {cfg['steps']}, updates {cfg['updates']}, batch size {cfg['batch_size']}, learning rate {cfg['lr']}, NFE {cfg['nfe']}, candidates {cfg['candidates']}.",
           "Each source is evaluated once per arm and seed. Reported means are descriptive; the source-bootstrap intervals resample matched source indices and average the two seed-specific contrasts. They do not treat seed runs or per-candidate attempts as independent circuit samples.","",
           "## Results", "", "See `summary.csv` for per-seed split metrics, `failures.csv` for the complete verifier outcome counts, `strata.csv` for descriptive graph-distance/source-size bins, and `paired.csv` for paired source-resampling intervals.","",
           "Reduction factors are geometric input/output means including unchanged sources, undefined for any empty return. Inverse ratios use positive counts. Target counts exclude hard negatives. Timing columns report graph context, sampler, verifier/parse, and training seconds separately; wall time is total per source. These summaries describe this implementation and machine only.","",
           "Graph-distance strata are descriptive properties of this generated corpus. They do not establish that graph structure caused an outcome or that graph guidance generalizes beyond these cohorts.","", "## Figure", "", "![Loss and outcome rates](figures/results.png)",""]
    (out/"results.md").write_text("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        for mode in cfg["modes"]:
            curves=[]
            for seed in map(str,cfg["seeds"]):
                loss=run_data[(mode,seed)][2]
                curves.append([num(x,"loss") for x in loss])
            length=min(map(len,curves))
            steps = range(20, length + 1, 10)
            ax[0].plot(steps,[mean([mean(c[i-20:i]) for c in curves]) for i in steps],label=mode)
            for split,marker in (("test","o"),("cross_window","s")):
                vals=[r["improved_rate"] for r in arm_rows if r["mode"]==mode and r["split"]==split]
                ax[1].scatter([mode]*len(vals),vals,marker=marker,label=split if mode==cfg["modes"][0] else None)
        ax[0].set(title="Training loss (20-step seed mean)",xlabel="update",ylabel="loss"); ax[0].legend(fontsize=8)
        ax[1].set(title="Improved circuit fraction by seed",ylabel="fraction",ylim=(-.008,max(.12,1.1*max(r["improved_rate"] for r in arm_rows)))); ax[1].tick_params(axis="x",rotation=30); ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out/"figures"/"results.png",dpi=160); plt.close(fig)
    except ImportError:
        raise SystemExit("matplotlib is required to create reports/figures/results.png")


if __name__ == "__main__": main()
