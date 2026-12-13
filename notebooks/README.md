# Notebooks

Executed walkthroughs of the Graph-BOPS prototype, with plots. They import the `graph_bops` package and read the saved files in `results/`, so run them from a full checkout.

| Notebook | What it shows |
|---|---|
| [01_quickstart.ipynb](01_quickstart.ipynb) | Token grid, nine-channel embedding, source graph, running a saved checkpoint and verifying the 26 → 24 gate reduction |
| [02_bridge_math.ipynb](02_bridge_math.ipynb) | Noise schedule, sampled moments vs closed form, decoding along the bridge, oracle sampler check, trained-model sampling traces |
| [03_results.ipynb](03_results.ipynb) | Matched five-arm comparison: improved inputs, paired intervals, candidate outcomes, loss curves, cost, equal-time check |
| [04_windows_and_distance.ipynb](04_windows_and_distance.ipynb) | Cross-window example, distance sweep, graph-context caching, window layouts, positive control |

```bash
python -m pip install -r requirements.txt pandas jupyter
jupyter lab notebooks/
```

The notebooks are extras. They aren't part of `MANIFEST.json`, and the scripts in `scripts/` remain the reference way to reproduce the results.
