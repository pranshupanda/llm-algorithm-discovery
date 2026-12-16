# Algorithm Discovery or Benchmark Reverse Engineering?

*Sample-Efficient Protein Design via LLM-Based Bayesian Optimization*

We tested whether language models could improve a Bayesian optimizer for
simulated protein design. Three models proposed **600 edits**. An automated
evaluator scored each proposal and applied a fixed selection rule.
GPT-6 Astra had the lowest mean test regret of the three models.

## Quick start

Run either command from the repository root. Both work on a CPU without
an LLM account.

**Verify the archived results.** This checks the files and replays selection
across all 30 searches using only the Python 3.11+ standard library.

```sh
make report
```

Expected held-out results (first three rows)

```text
Program          n   Regret       SD     Gain
astra            5   0.7160   0.0353   0.1201
qwen             5   0.7668   0.0128   0.0692
gptoss           5   0.7819   0.0326   0.0542
```

Without Make, run `python3 analysis/report.py` directly.

**Run a live evaluation.** On macOS or Linux, use Make and `uv` to set up
`.venv`, check the starter, run Astra's full disclosure solver and run the tests.

```sh
make reproduce
```

Example output for `s128_easy`, seed 1 (condensed from JSON)

```text
Rule       Best    Gain  Failures
product    1.00  +0.625         0
mean       0.50  -0.125         0
```

A successful run prints `Starter matches the reference result.` and ends
with `OK` after 16 tests.

## Problem setup and evaluation protocol

A **problem** is one instance of an [Ehrlich function](https://arxiv.org/abs/2407.00236),
defined by a problem type and a random seed. On each problem, the program
started with ten scored sequences and had 60 seconds to request up to 100
more scores.

- **Development problems** are the fixed instances we reused to score each
  proposal. The model received feedback from these scores. The evaluator
  kept an edit only if it improved mean gain over random search.
- **Held-out test problems** are separate instances of the same four types,
  generated with different seeds. We ran the selected programs on 40 test
  problems per study, ten per type. Test scores never entered the model's
  feedback or the selection rule.

## Objective function and evaluation metrics

Each sequence has 128 positions and 20 possible symbols per position.
Some adjacent pairs are forbidden. For each hidden pattern, or motif,
the evaluator finds the highest fraction of matching symbols at the
required spacing. The objective $f(x)$ for a valid sequence $x$ is the
product of these fractions. The maximum value is 1. An invalid sequence
receives a score of $-\infty$ and still consumes one query.

**Simple regret** measures the gap between the optimum and the best
objective value observed. Let $\mathcal{D}_0$ be the ten starting sequences
and $\mathcal{D}_T$ the sequences evaluated in $T$ additional queries
($T \leq 100$).

$$
r_T = 1 - \max_{x \in \mathcal{D}_0 \cup \mathcal{D}_T} f(x)
$$

A simple regret of zero indicates a global optimum.

**Gain over random search** is the optimizer's best objective value minus
the best value from random search with the same starting sequences and
query budget. The random baseline is fixed for each problem, so higher
mean gain corresponds to lower mean regret on the same problem set.

## Experimental results

![Mean simple regret on development problems (left) and held-out test problems (right). At proposal 40, GPT-6 Astra averaged 0.663 and 0.716. At proposal 9, GPT-6.2 Astra with the paper and formula averaged 0.008 and 0.095.](figures/simple_regret.png)

The horizontal axis counts program proposals. Each program has its own
query budget per problem. Black dots mark the starting programs.
The left panel tracks the program kept after each proposal. The right
panel connects only the measured checkpoints. Colored markers show
means across five searches.

**Model comparison.** Each model edited the same Bayesian optimizer (GP-UCB).
It uses a Gaussian process to predict scores and an upper confidence bound
to choose sequences. We used seed 1 for development (four problems) and
seeds 4 through 13 for testing after 40 proposals.

Horizontal lines show reference methods on the same problems. Only random
search (0.863) and GP-UCB (0.788) have recorded development scores.

**Disclosure study.** GPT-6.2 Astra started from feasible random search.
All three groups used the same 12 development problems. We tested the
programs after proposals 2 and 9. Proposal 9 was the last checkpoint all
15 searches completed before the deadline.

**Feasibility check.** We used two settings to test whether Astra could
write an optimizer that finds exact solutions given the scoring rule.
At proposal 9, programs written with the paper and formula found an
optimum on 32.8 of 40 test problems on average. That average was 33.6
with the generator code as well and 1.4 with the interface alone.

### Held-out test results

We report mean simple regret across 40 test problems. For replicated
experiments, the table gives the mean and sample standard deviation (SD)
across five searches or random seeds.

| Experiment | Method | Regret ↓ | SD |
| --- | --- | ---: | ---: |
| 40 proposals | GPT-6 Astra | 0.716 | 0.035 |
| | Qwen3.8-Flash-Next | 0.767 | 0.013 |
| | GPT-OSS 20B | 0.782 | 0.033 |
| Same test set | Original Bayesian optimizer (GP-UCB) | 0.804 | — |
| | Random tuning of constants | 0.808 | 0.019 |
| | Hill climbing | 0.817 | 0.003 |
| | Genetic algorithm | 0.829 | 0.011 |
| | Feasible random search | 0.836 | — |
| 9 proposals | Interface only | 0.702 | 0.020 |
| | Paper and formula | 0.095 | 0.054 |
| | Paper, formula and generator code | 0.070 | 0.052 |
| Separate test | Astra with full disclosure | 0.012 | — |

With the paper and formula, development regret fell from 0.147 to 0.008
between proposals 2 and 9. Test regret fell from 0.182 to 0.095.
For illustration, `solvers/disclosure/` includes the program with the lowest
test regret in each group. All five searches per group contribute to the
reported means.

### Sampling outside the query budget

The evaluation interface allowed programs to sample valid sequences
without requesting their scores. These draws did not count toward the
100 queries. All 15 selected optimizers in the model comparison include
calls to this sampler, as do GP-UCB, hill climbing and the genetic algorithm.

For example, `solvers/search/astra_44.py` requests 2,048 sequences before
its first objective query. This provides 260,096 adjacent symbol pairs,
including repeats. The program rejects edits that introduce unseen pairs.

## Sensitivity to the scoring rule

Astra saw the generator and scoring code when writing `full_disclosure.py`.
We ran that program twice on each of 40 problems, changing only how the
evaluator combined motif scores.

| Rule | Solver's mean best value | Random search | Mean gain | Optima |
| --- | ---: | ---: | ---: | ---: |
| Product | 0.9879 | 0.1761 | 0.81181 | 38/40 |
| Arithmetic mean | 0.6258 | 0.6070 | 0.01875 | 0/40 |

The program removes groups of symbols. A positive product means every
motif still has at least one match. An arithmetic mean of 0.5 can come
from motif scores of 1 and 0, so the program can discard a symbol it
needs. Both rules award 1 to the same sequences, which makes the number
of optima comparable.

## Limitations

The contribution of unscored sampling remains unquantified. Hardware and
generation settings varied across models. The studies used different starting
programs and problem sets. We report results after 40 proposals in the
model comparison and 9 in the disclosure study. These differences limit
direct comparisons across studies.

## Reproducing evaluations with saved optimizers

The 20-query check in `make reproduce` should give a gain of 0.015625
and a best objective value of 0.140625. The Astra example uses the
`s128_easy` problem with seed 1. The original disclosure and scoring rule
experiments used private test seeds, so their scores can differ.

### Optional replay on all 40 public test problems

After `make reproduce`, run one saved Astra optimizer on all four problem
types with seeds 4 through 13.

```sh
.venv/bin/python run.py astra_44 --heldout
```

This evaluates one of the five programs behind the GPT-6 Astra mean.
Run `.venv/bin/python run.py --help` to list other saved programs.
The repository does not include a single command to rerun every method.

The runner executes saved code locally. Three examples compile C helpers
with `cc`. The original runs used Python 3.10 and PyTorch 2.11. To rebuild
the figure, install `analysis/requirements.txt` and run `python analysis/plot.py`.

### Archived results

The archive calls the development set `practice`.
Where only gains were recorded, `analysis/report.py` computes mean regret as
`1 − mean random best − mean gain`.

`results/random_best.json` contains the random search means for the model
comparison and the disclosure development set. We recovered the first
two from the best scores and gains of all five selected Astra programs.
The disclosure test results are in `results/disclosure_checkpoint2.csv` and
`results/disclosure.json`. We report regret to three decimal places because
some archived gains were rounded to four.

We adapted the evaluators, saved programs and results from the collaborative
[protein-design-bo project](https://github.com/pranshupanda/protein-design-bo)
for CSCI 5144. The saved task instructions are in `prompts/`.
