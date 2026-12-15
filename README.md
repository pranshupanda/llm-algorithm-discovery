# Algorithm Discovery or Benchmark Exploitation? Sample-Efficient Protein Design via LLM-Based Optimization

We asked whether language models could improve a Bayesian optimizer for
a synthetic protein design benchmark. Astra's programs outperformed the
starter on unseen problems. A separate Astra solver with access to the
scoring rule found an optimum on 38 of 40 problems. When we changed how
partial matches earned credit, it solved none. The optimal sequences
stayed the same.

## Check the results

From the repository root, run the following with Python 3.11 or later.
You need no model account, GPU or extra packages.

```sh
python3 analysis/report.py
```

The command checks the archive and prints the results. You can also
rerun the restricted comparison in Docker.

## Task and evaluation

[Ehrlich functions](https://arxiv.org/abs/2407.00236) simulate sequence
design over 20 symbols. Certain adjacent pairs are forbidden. For each
hidden pattern, called a motif, the evaluator finds the best match at any
position with the specified gaps. It multiplies the fractions of matching
symbols. A feasible sequence that matches every motif scores 1.

The language model proposed code. Our evaluator ran the code on practice
problems. A fixed rule kept a proposal only if its mean score improved.
We froze the selected programs before testing them on unseen problems.

## How much did the programs improve?

We ran five searches per model with 40 proposals each. The starting
program used a Gaussian process and an upper confidence bound to pick
sequences. We used four practice problems and 40 test problems of length
128. Each program received ten scored sequences and up to 100 further
evaluations per problem. The optimizer had 60 seconds per problem.

**Gain** is the program's best value minus the best from feasible random
search with the same start and budget. Higher is better. The budget
excludes the evaluations used to develop the programs.

| Method | Mean gain | Sample SD |
| --- | ---: | ---: |
| GPT-6 Astra | 0.1201 | 0.0353 |
| Qwen3.8-Flash-Next | 0.0692 | 0.0128 |
| GPT-OSS 20B | 0.0542 | 0.0326 |
| Original Bayesian optimizer | 0.0324 | — |
| Random search over optimizer constants | 0.0280 | 0.0187 |
| Hill climbing | 0.0194 | 0.0034 |
| Genetic algorithm | 0.0067 | 0.0108 |

The standard deviation covers five searches or five random seeds.
We ran the original optimizer once. Generation settings and hardware
differed across models.

### What the query budget left out

The prompt encouraged free draws of feasible sequences without scores.
The original optimizer, hill climbing and the genetic algorithm all used
the sampler. All 15 selected programs contain sampler calls outside
initialization. One GPT-OSS search kept the original program.

For example, `history/search/programs/astra_44.py` requests 2,048 sequences
before spending a query. Each has 127 adjacent pairs. The program uses
those 260,096 observations, including repeats, to filter out edits with
unseen pairs. It then ranks candidates with an ensemble of Gaussian
processes. We did not isolate the effect of free sampling on performance.

## How much did the scoring rule matter?

![Five searches per disclosure level and a separate transfer test with one fixed solver](docs/specialization.png)

**a. Information given to Astra.** In a separate experiment, GPT-6.2 Astra
started from feasible random search. We compared the groups after nine
proposals per search. All had the sampler, 12 practice problems and the same 40
test problems. Each dot represents a selected program. The horizontal
lines show the mean across five searches.

Mean gain rose from 0.1332 with the interface and practice feedback to
0.7402 with the paper and formula. Adding the generator code raised the
mean to 0.7647. We cannot separate the effects of the paper and formula.
The code examples in `history/disclosure/` show the highest scoring program
on the test set in each group. The averages include all five programs.

**b. Changing the scoring rule.** Astra could inspect the generator and
scorer when writing this solver. We replaced the product with the
arithmetic mean and kept the code, motifs and starts fixed for 40 pairs.

| Rule | Solver's mean best value | Random search | Mean gain | Optima |
| --- | ---: | ---: | ---: | ---: |
| Product | 0.9879 | 0.1761 | 0.81181 | 38/40 |
| Arithmetic mean | 0.6258 | 0.6070 | 0.01875 | 0/40 |

In `full_disclosure.py`, the solver leaves out groups of symbols and uses
a positive product to infer that every motif still has at least one match.
Under the new rule, motif scores of 1 and 0 give a positive mean of 0.5.
The same inference can now eliminate a correct hypothesis. Both rules
award 1 to the same sequences, so the optimum count remains comparable.

## What happened without the sampler?

We switched to the [GenBO settings](https://arxiv.org/abs/2510.25240).
Each program received 128 scored examples and submitted 32 batches of 128
sequences. The host kept the generator separate. Repeats and infeasible
sequences counted toward the 4,096 evaluations. **Simple regret** is 1
minus the best value observed, including the starting examples. Lower is
better. The problems and budget changed, so we cannot attribute any
difference from the earlier results to sampler access alone.

### Search with practice feedback

In a five-proposal search, Astra tested whether positive scores fit
$(3/4)^a(1/2)^b$ for nonnegative integers $a$ and $b$. The first prompt
omitted the formula. The selected program, `history/feedback/proposal-03.py`,
solved all 15 public instances. Hill climbing solved three and a genetic
algorithm solved one. The code shows which rule Astra tested, but cannot
establish its origin.

### Restricted comparison

We then asked Astra and GPT-OSS for one Python program each, without
tools or practice feedback. The prompt prohibited reconstructing the
formula. Astra fit two kernel ridge regressions to predict objective
values and a separate model to estimate feasibility. GPT-OSS wrote a
genetic algorithm. The earlier search also allowed C and multiple
revisions, so the results do not isolate the effect of that instruction.

Hill climbing had the lowest mean regret on nine practice problems
(0.3588), ahead of Astra (0.4038). Only Astra and the starter ran on the
same 30 new problems. The starter changes one symbol of the best sequence
at a time. The report prints the practice results for all five programs.

| Length | Motifs | Starter regret | Astra regret |
| ---: | ---: | ---: | ---: |
| 15 | 2 | 0.3438 | 0.0688 |
| 32 | 2 | 0.2875 | 0.1250 |
| 64 | 8 | 0.7473 | 0.7851 |
| Overall | | 0.4595 | 0.3263 |

![Held-out regret by evaluation count for the mutation starter and Astra](docs/convergence.png)

Astra reduced mean regret by 29% but took 4.53 seconds per problem versus
0.23 for the starter. The starter did better on average at length 64,
where the motif count also increased. Bands show one standard error
across ten seeds.

We averaged paired differences across lengths within each seed. The
mean reduction was 0.1332 with a 95% t interval of 0.0638 to 0.2027.
The interval describes variation across problems for one Astra program.

## Reproduction

`history/search/` contains the selected programs and gains from the
40-proposal searches. The fixed baselines and transfer test have summary
records only. The report checks the archived results without executing
old programs that require a sampler or a C compiler.

### Run the restricted comparison

Start Docker and install uv. Use a fresh output directory for each run.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
docker build -t llm-worker:local benchmark
.venv/bin/python -m unittest discover -s experiments
.venv/bin/python experiments/evaluate.py runs/all \
  --methods starter astra gpt_oss hill_climb genetic
python3 analysis/report.py --check-comparison runs/all
```

The last command compares all 45 practice curves and infeasible counts
with the saved records. The original worker used Linux ARM64, eight CPUs,
3 GiB of memory and 300 seconds per problem. The private seeds are withheld.
Use `results/heldout.jsonl` to verify the original paired statistics.

To test all five programs on fresh problems, keep the same worker image
and save the private seeds outside the repository.

```sh
.venv/bin/python experiments/evaluate.py ../private-eval \
  --split fresh --practice runs/all --methods starter astra gpt_oss hill_climb genetic
```

### Rebuild the figures

```sh
uv venv --python 3.12 .venv-plot
uv pip install --python .venv-plot/bin/python -r analysis/requirements.txt
.venv-plot/bin/python analysis/plot.py
```

The script writes PDF and PNG files to `figures/`.

### Generate a new proposal locally

The restricted prompt is in `agent/task/instruction.md`. With
`gpt-oss:20b` installed, start Ollama in another terminal.

```sh
OLLAMA_HOST=127.0.0.1:18434 OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 \
  OLLAMA_CONTEXT_LENGTH=20480 ollama serve
```

In the first terminal, generate and grade the proposal.

```sh
python3 run.py --backend vllm --model gpt-oss:20b --port 18434 \
  --generate-only --output runs/gpt
.venv/bin/python run.py --from-run runs/gpt --output runs/graded
```

We tested the local client with Ollama. It also accepts a vLLM server
on localhost with `--model openai/gpt-oss-20b --port 8000`. We have not
tested that server here. A new proposal can differ from the saved one.

### Optional Harbor replay on Apple Silicon

After setting up the Docker scorer, use Harbor to replay the saved Astra
submission on the nine practice problems. The expected reward is 0.59625,
which equals 1 minus mean regret.

```sh
uv venv --python 3.12 .venv-harbor
uv pip sync --python .venv-harbor/bin/python agent/requirements-macos-arm64.txt
HARBOR_TELEMETRY=0 PYTHONPATH=agent .venv-harbor/bin/harbor run \
  --path agent/task --agent astra_trial:Replay --verifier astra_trial:Practice \
  --n-attempts 1 --max-retries 0 --n-concurrent 1 --no-stream --yes \
  --jobs-dir runs/harbor --job-name replay
```

### Sources

We adapted the experiments from the collaborative
[protein-design-bo project](https://github.com/pranshupanda/protein-design-bo/tree/963103837403f1fb70bc9fe03d244aaa0a4e0318)
for CSCI 5144. The search records in `history/search/` come from
`astra-loop/results/`, `results/tables/` and `results/analysis/` in that
repository. The separate disclosure and feedback records are in
`history/disclosure/` and `history/feedback/` here.
