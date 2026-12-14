# Reproduce the tables and figure

From the repository root, run `python3 analysis/report.py` for the
[current comparison](../results/README.md) or `python3 analysis/history.py`
for the [earlier experiments](../history/README.md). Neither command
runs a solver.

To plot the held-out results, install Matplotlib in a separate environment.

```sh
uv venv --python 3.12 .venv-plot
uv pip install --python .venv-plot/bin/python -r analysis/requirements.txt
.venv-plot/bin/python analysis/plot.py
```

The script writes `figures/convergence.pdf` and `figures/convergence.png`.
Each curve starts after 128 initial observations. Each step adds 128
evaluations. The bands show one standard error of the mean across ten
seeds at each length.
