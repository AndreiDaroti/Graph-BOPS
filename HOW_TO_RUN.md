# Reproducing Graph-BOPS

Unzip and enter the Graph-BOPS directory. Use Python 3.12 on Linux to match this run. The core needs NumPy only. Plotting needs Matplotlib. The tested versions are pinned in requirements.txt. The standard-library test runner needs no pytest installation. Optional PyZX is relevant only above eight qubits.

## Run a trained optimizer

In an environment with those packages installed, use the project root directly. To prepare a new environment on a networked computer, first run the following.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Then run these commands from the project root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m graph_bops.cli inspect-graph examples/crossing.qasm --mode wire
python -m graph_bops.cli optimize results/study/wire-17/weights.npz examples/heldout.qasm --out reproduced.qasm
python -m graph_bops.cli verify examples/heldout.qasm reproduced.qasm
```

The saved wire checkpoint and default inference seed 6701 returned 24 gates from 26. The verifier printed `equivalent`. Compare with examples/optimized.qasm. Use results/study/off-17/weights.npz to run the independent graph-off model. The distributed checkpoint files are NumPy archives loaded with pickle disabled. A failed or inconclusive proposal leaves the source intact. The verify command exits 0 on equivalent, 1 on inequivalent and 2 on unresolved. An unchanged source also verifies, so check the gate counts in the optimizer output.

Supported input is flat OpenQASM 2 with one quantum register and indexed lowercase h, s, sdg, t, tdg, cx operations. The optional qelib1.inc declaration is supported. Timing comments such as `// bops-column=3` preserve parallel disjoint gates and idle columns. Otherwise statements occupy successive columns. At most one CX pair per column is representable. Use `--depth 64` for the 8×64 models. The grid must include all source operations. The CLI defaults to at least 16 columns. The default sampler uses eight network evaluations on each of four chains. The output path is written after selection.

## Train and evaluate again

Choose empty output directories. The commands used for the furnished runs appear below with fresh destinations so the supplied records stay available. Runtime on a different CPU can vary, especially during independent all-basis checks. The main configuration runs all five arms. Append `--mode off` to a study command for graph-off only, or select wire, safe, shuffled or capacity.

```bash
python -m graph_bops.cli study --config configs/tiny.json --out rerun/study
python -m graph_bops.cli study --config configs/q8t64.json --out rerun/q8t64
python scripts/summarize.py rerun/study
python scripts/summarize.py rerun/q8t64
python scripts/replay.py rerun/study
python scripts/check_run.py rerun/study
python scripts/check_run.py rerun/q8t64
python scripts/positive_control.py rerun/positive_control
python scripts/window_study.py rerun/study --out rerun/windows
python scripts/window_study.py rerun/q8t64 --out rerun/windows8
python scripts/distance.py rerun/study --out rerun/distance
python scripts/budget_probe.py rerun/q8t64 rerun/nfe128
python scripts/time_budget.py rerun/study rerun/timed
```

For the combined overview, `python scripts/overview.py` reads the two furnished results directories from the project root and regenerates results/aggregate.csv and reports/figures/outcomes.png. To regenerate against fresh experiments, use a fresh source checkout with those two runs under results/study and results/q8t64. The time-budget comparison is intentionally hardware dependent. Fixed-seed sample grids should replay in the recorded environment. Timing fields and process memory naturally vary. Exact numerical parity across BLAS implementations is untested.

## Audit the supplied evidence

```bash
python -c 'from tests.test_independent import audit_study; print(audit_study("results/study", replay=True)); print(audit_study("results/q8t64", replay=True))'
python scripts/check_run.py results/study
python scripts/check_run.py results/q8t64
python scripts/replay.py results/study
```

The first command checks hashes, model keys, row joins, declared budgets, outcomes, target hits and fallback, then reruns all 20 checkpoints. Assertions must be enabled. The dense cross-checks use complex128 and can take several minutes. The final command regenerates the corpus and retrains seed 17 off and wire from scratch. See [review](reports/independent_review.md), [equations](reports/bridge_math.md), [protocol](reports/benchmark_protocol.md), [source provenance](reports/provenance.md) and [build evidence](project/EVIDENCE.jsonl).

Each attempts.csv carries a base64-encoded zlib stream of row-major signed int8 tokens in grid_zlib_b64. Reshape to the corresponding source grid in corpus/SPLIT.jsonl. The selected outputs are in returned.jsonl. Loss rows include the gradient norm for the encoder. The manifest records checkpoint and corpus SHA-256, CPU, dependency versions, wall seconds and Linux peak process RSS in KiB. Peak RSS accumulates across runs in one process.
