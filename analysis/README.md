# Reproducing the figure

Run these commands from the repository root. Plotting needs only
Matplotlib and the saved measurements. Use a separate environment
to keep the host scorer unchanged.

```sh
uv venv --python 3.12 .venv-plot
uv pip install --python .venv-plot/bin/python -r analysis/requirements.txt
.venv-plot/bin/python analysis/plot.py
```

The script writes `figures/convergence.pdf` and `figures/convergence.png`.
The horizontal axis counts paid evaluations. Round zero starts after the
128 initial observations. Each step covers one batch of 128. Lines show
means over ten seeds at each length and bands show one standard error
of each mean. The overall paired interval in `report.py` uses one
difference per seed averaged across lengths.
