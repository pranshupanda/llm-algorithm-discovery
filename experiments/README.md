# Rerunning the comparison

From the repository root, use Docker with at least eight CPUs and 3 GiB
available to a worker. The original worker ran on Linux ARM64. The scorer
runs on the host with Python 3.11. These commands use uv.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
docker build -t llm-worker:local benchmark
.venv/bin/python -m unittest discover -s experiments
.venv/bin/python experiments/evaluate.py runs/practice
```

The worker has no network or host mounts. Each session has a 300-second
limit after startup. The Dockerfile preserves the original image recipe.
The submissions use Python, NumPy, SciPy and CPU PyTorch. The host screens
the source and checks the shape and range of every batch. The static
screen alone does not establish isolation.

Practice uses seeds 1, 2 and 3 at lengths 15, 32 and 64. The runner checks
that programs receive identical initial observations. It records 33 regret
values per run, starting before batch one. A failed instance invalidates the
split mean for that method. A proposal qualifies for final evaluation only if it completes all nine
instances and beats the starter by more than 1e-9 on average. This rule
applies to both Astra and [local model runs](../agent/local.md).

The following optional commands include both conventional baselines.
Use a new output directory each time. The final commands require a
successful practice comparison with the same source hashes and image.

```sh
.venv/bin/python experiments/evaluate.py runs/all --methods starter astra hill_climb genetic
.venv/bin/python experiments/evaluate.py runs/released --split paper --practice runs/all --methods starter astra hill_climb genetic
.venv/bin/python experiments/evaluate.py ../private-eval --split fresh --practice runs/all --methods starter astra hill_climb genetic
```

The released and fresh splits answer different questions. The former uses
the five GenBO seeds. The latter samples ten new seeds *after* freezing all
programs. It cannot regenerate the original private instances. Keep the
fresh directory private. Each run saves source snapshots, a seed list,
the evaluation setup, individual records and a summary. Only the host
reads the seeds.

Use the same hardware and image for timing comparisons. A rebuild can
change dependency versions, timing or floating-point behavior.

## Optional controls

The [two controls](controls.py) are for future experiments. Neither
contributed to the published files in `results/`. Both start with the
same frozen source and retain the original prediction computations.

- `random_batch` replaces the final 128 choices with a uniform sample
  without replacement from that round's candidate pool. A separate
  random generator picks the batch. The models still guide the pool,
  which can diverge across runs once the programs receive different replies.
- `no_feasibility` zeros the learned feasibility model's contribution to
  mutation gains and the acquisition penalty. The program still recognizes
  infeasible replies and retains the separate unseen-symbol penalty.

```sh
.venv/bin/python experiments/evaluate.py runs/controls --methods starter astra random_batch no_feasibility
```

The runner saves the exact generated Python files under `frozen/`.
These tests address the effect of using the predictions. They do not
measure the time saved by eliminating the computations.
