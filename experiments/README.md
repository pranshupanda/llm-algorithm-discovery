# Score the saved programs

You can reproduce the practice results without a model login. The host
runs the scorer with Python 3.11. Docker runs each program on CPU.
The original worker used Linux ARM64, eight CPUs and 3 GiB of memory.

## Set up the scorer

From the repository root, start Docker and run the commands below.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
docker build -t llm-worker:local benchmark
.venv/bin/python -m unittest discover -s experiments
```

## Reproduce the practice table

```sh
.venv/bin/python experiments/evaluate.py runs/all \
  --methods starter astra gpt_oss hill_climb genetic
python3 analysis/report.py --check-comparison runs/all
```

The check compares all 45 regret curves and counts of infeasible sequences
against the [saved results](../results/README.md). Use a new directory
for each run. To check only the original starter and Astra comparison, run

```sh
.venv/bin/python run.py --backend replay
python3 analysis/report.py --check-practice runs/replay/practice
```

The evaluator uses seeds 1, 2 and 3 at each length. It verifies that all
programs receive the same starting sequences and objective values.
Only the host can generate starting examples. The offline worker sends
batches to the host and receives objective values in return.

Each program has 300 seconds per problem after the worker starts.
The evaluator leaves the mean undefined if any problem fails.
For each model, the program must complete all nine problems and beat
the starter's mean regret by more than 1e-9 to qualify for a final test.

## Run a new comparison

Use the same programs and Docker image as the practice run. The first
command uses the five released GenBO seeds. The second draws ten new
seeds after saving the programs. Each command tests all five programs
on the same problems within that run.

```sh
.venv/bin/python experiments/evaluate.py runs/released \
  --split paper --practice runs/all --methods starter astra gpt_oss hill_climb genetic
.venv/bin/python experiments/evaluate.py ../private-eval \
  --split fresh --practice runs/all --methods starter astra gpt_oss hill_climb genetic
```

Keep the private directory outside the repository. It contains the
seeds and program copies. A new run cannot reproduce the original private
instances. Use the [saved records](../results/heldout.jsonl) to check
the original test statistics.

## Optional controls

We prepared [two changes](controls.py) to the Astra program for future
experiments. Neither appears in the reported results.

- `random_batch` chooses 128 distinct candidates uniformly from the pool
  in each round. The models still guide how the program builds the pool.
  Later pools may differ because the program observes different scores.
- `no_feasibility` removes the learned feasibility estimate from edit
  selection and batch ranking. The program still recognizes infeasible
  replies and penalizes symbols it has never seen at a position.

Both programs keep the original prediction calculations. The controls
test the effect of using the predictions on regret. They cannot measure
the time saved by skipping the calculations.

```sh
.venv/bin/python experiments/evaluate.py runs/controls \
  --methods starter astra random_batch no_feasibility
```
