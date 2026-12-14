# Sequence optimization with programs written by language models

We asked Astra and GPT-OSS to improve a simple search algorithm. The
starter changes one symbol at a time in the best sequence found so far.
Astra wrote a program that predicts which edits will help. GPT-OSS wrote
a genetic algorithm that combines parts of earlier sequences.

Hill climbing performed best across nine practice problems. Both programs
written by the models also improved on the starter. On 30 new problems,
Astra reduced mean regret by 29% compared with the starter. The starter
still performed better on the longest sequences.

## How we measured performance

We used [Ehrlich functions](https://arxiv.org/abs/2407.00236), a synthetic
benchmark for sequence design. Each sequence uses an alphabet of 20 symbols.
A sequence is feasible if it contains no forbidden adjacent pairs.

Each hidden pattern, or motif, specifies four symbols and the gaps between
them. The scorer tries every possible starting position and keeps the
largest fraction of matching symbols for each motif. It multiplies the
fractions to score a feasible sequence. For example, matching three of
four symbols in one motif and two of four in the other gives
$0.75 \times 0.5 = 0.375$.

The models received the [task instructions and starter](agent/README.md)
without the motif rule or any practice results. Each wrote one program.

Every program received the same 128 scored examples for each problem.
It then proposed 32 batches of 128 sequences. Repeated and infeasible
sequences counted toward the 4,096 evaluations. The evaluator gave an
infeasible sequence a value of −1.

We report mean final simple regret. Regret is 1 minus the best objective
value seen, including the starting examples. Lower is better. A regret of
zero means the program found an optimum.

## Practice results

We ran each [program](solvers/README.md) on three problems at each length.
Sequences of length 15 and 32 had two motifs. Sequences of length 64
had eight, so the last setting changes both length and motif count.

| Program | Length 15 | Length 32 | Length 64 | Mean regret |
| --- | ---: | ---: | ---: | ---: |
| Starter | 0.3750 | 0.3333 | 0.5918 | 0.4334 |
| Hill climbing | 0.2292 | 0.2292 | 0.6182 | 0.3588 |
| Genetic algorithm | 0.3750 | 0.4375 | 0.9506 | 0.5877 |
| Astra | 0.0833 | 0.3125 | 0.8154 | 0.4038 |
| GPT-OSS 20B | 0.0000 | 0.3125 | 0.9333 | 0.4153 |

The evaluator checked each proposal against the starter. Both qualified
for further testing. The two genetic algorithms use different rules for
choosing parents and keeping candidates. See the [program descriptions](solvers/README.md).

## Held-out results

We fixed the Astra program and starter before drawing ten new seeds.
We used each seed at every length. Both programs finished all 30 problems.

| Sequence length | Starter | Astra | Astra wins / ties / losses |
| --- | ---: | ---: | ---: |
| 15 | 0.3438 | 0.0688 | 7 / 3 / 0 |
| 32 | 0.2875 | 0.1250 | 5 / 4 / 1 |
| 64 | 0.7473 | 0.7851 | 5 / 1 / 4 |
| Overall | 0.4595 | 0.3263 | 17 / 8 / 5 |

![Mean regret over 32 batches for the starter and Astra at each sequence length](docs/convergence.png)

The bands show one standard error across seeds. Astra reduced mean regret
by 0.1332. The paired 95% confidence interval was 0.0638 to 0.2027.
Mean time per problem rose from 0.23 to 4.53 seconds.

The interval measures variation across problems for one Astra program.
We have no results for the other three programs on the same private test.
The practice ranking alone cannot establish which method generalizes best.

## How much did the programs rely on the scoring rule?

In an [earlier search](history/README.md), Astra could revise its program
after seeing practice results. The winning program tested whether scores
were products of powers of 0.75 and 0.5. The first prompt gave no formula.

In a separate experiment, a program written with access to the formula
found 38 optima in 40 problems. When we replaced the product of motif
scores with their arithmetic mean, the same program found none.
Random search also improved under the new rule. We report the
[results for both scoring rules](history/README.md#what-happened-when-we-changed-the-scoring-rule)
separately from the current comparison.

## Check the results

Run the commands from the repository root with Python 3.11 or later.
They read saved measurements and require only the standard library.

```sh
python3 analysis/report.py
python3 analysis/history.py
```

The first command checks the [current results](results/README.md).
The second checks the earlier experiments on the scoring rule.

To run the code, [score the saved programs](experiments/README.md),
[generate a new program locally](agent/local.md) or
[recreate the figure](analysis/README.md). Replaying saved programs
requires no model subscription.

The [benchmark settings](benchmark/genbo.py) follow
[GenBO, Section 6.2](https://arxiv.org/abs/2510.25240). We adapted
the code and selected experiments from the collaborative
[protein-design-bo project](https://github.com/pranshupanda/protein-design-bo)
for CSCI 5144.
