# Algorithm Discovery or Benchmark Exploitation? Sample-Efficient Protein Design via LLM-Based Optimization

We built a Python system to test whether language models can improve a
search algorithm for simulated protein design. Each program could test
100 new sequences to find one that matched a set of hidden patterns.

Three models proposed **600 edits** to a Bayesian optimizer. Our evaluator
scored the programs and selected the winners. GPT-6 Astra had the lowest
average simple regret on held-out test problems among the three models.

## How the programs compared

Each program started with ten scored examples and had 60 seconds to request
up to 100 more scores. **Simple regret** is the gap between the optimum
(1) and the best objective value the program found, including the starting
examples. Lower is better. Zero means the program found an optimum.

![Mean simple regret on development problems (left) and held-out test problems (right). At proposal 40, GPT-6 Astra averaged 0.663 and 0.716. At proposal 9, GPT-6.2 Astra with the paper and formula averaged 0.008 and 0.095.](figures/simple_regret.png)

Black dots mark the starting programs. Colored markers show the mean
across five searches. The left panel tracks the program we kept after
each proposal based on its development score. The right panel connects
the checkpoints where we tested those programs on held-out problems.

The **reference methods** use the same problems as the model searches.
The legend lists them in the order their horizontal lines appear on the
right, from top to bottom. Only random search (0.863) and the original
Bayesian optimizer (GP-UCB, 0.788) have recorded development scores.

**Model searches.** Three models edited the same Bayesian optimizer, which
used a Gaussian process to predict scores and an upper confidence bound
to choose sequences. Each search used four development problems. We tested
the program retained after 40 proposals. Hardware and generation settings
differed across models. Random tuning varied the optimizer's constants.
Random search sampled valid sequences directly.

**Information given to Astra.** GPT-6.2 Astra started from random search
over valid sequences. All three groups received feedback on the same 12
development problems. We tested the programs after proposals 2 and 9 on
the same 40 held-out test problems. Proposal 9 was the last checkpoint
all 15 searches completed before the deadline.

**Feasibility check.** We report the two settings with the scoring formula
as reference points for whether Astra could write an optimizer that finds
exact solutions. At proposal 9, programs written with the paper and formula
found an optimum on 32.8 of 40 test problems on average. That average was
33.6 when Astra also saw the generator code and 1.4 with the interface alone.

### Results on held-out test problems

We tested each final program on 40 held-out problems. The table reports mean
simple regret and sample standard deviation (SD) across five searches or
random seeds. We omit SD for single runs. Compare results within each
experiment because the development problems, starters and test sets differed.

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

With the paper and formula, mean development regret fell from 0.147 to 0.008
between proposals 2 and 9. Test regret also improved, from 0.182 to
0.095. The gap widened even as both scores improved. The examples in
`solvers/disclosure/` include the program with the lowest test regret from
each group. All five searches per group count toward the averages.

## How we evaluated the programs

We used [Ehrlich functions](https://arxiv.org/abs/2407.00236). Each sequence
has 128 positions and 20 possible symbols per position. Some adjacent
pairs are forbidden. For each hidden pattern, called a motif, the evaluator
finds the best match anywhere in the sequence, with the specified gaps.
It multiplies the fractions of matching symbols across motifs. A sequence
that obeys the constraints and matches every motif scores 1.

The search kept edits that improved **gain over random search**.
Gain equals the program's best score minus the best score from random
search with the same starts and budget. On a fixed set of problems, the
random scores stay constant, so higher gain means lower simple regret.
We kept the original selections and converted the scores for this report.

### What the query budget left out

Every program could request extra valid sequences for free. The sampler
returned sequences without scores. All 15 winners from the model searches
call this sampler beyond the starting examples. The original optimizer,
hill climbing and the genetic algorithm also used it.

For example, `solvers/search/astra_44.py` requests 2,048 sequences before
its first paid query. Each has 127 adjacent pairs, giving 260,096
observations including repeats. The program filters out edits that introduce
unseen pairs. We did not measure how much free sampling helped.

## Why the scoring rule mattered

Astra could inspect both the generator and the scoring code when writing
`full_disclosure.py`. We ran this program twice on each of 40 problems,
keeping the motifs and starting sequences fixed. Only the way we combined
motif scores changed.

| Rule | Solver's mean best value | Random search | Mean gain | Optima |
| --- | ---: | ---: | ---: | ---: |
| Product | 0.9879 | 0.1761 | 0.81181 | 38/40 |
| Arithmetic mean | 0.6258 | 0.6070 | 0.01875 | 0/40 |

The program leaves out groups of symbols. A positive product tells it that
every motif still has at least one match. Under the arithmetic mean, motif
scores of 1 and 0 give a positive value of 0.5. The program can then
discard a correct guess about which symbols a motif needs. Both rules
award 1 to the same sequences, so the optimum count remains comparable.

## Check the results

From the repository root, run the following with Python 3.11 or later.
No extra packages, GPU or model account are required.

```sh
python3 analysis/report.py
```

The script checks file hashes and replays the selections in all 30
searches. It recovers mean simple regret as `1 − mean random best − mean gain`
where only gains were recorded. The archived files use `practice` for the
development set. The model searches used four development problems and
40 test problems. For each set, we recovered the mean random best from
the archived best scores and gains of all five Astra winners. For the 12
development problems in the disclosure study, we used the recorded random
scores directly. These three means are in `results/random_best.json`.
For the disclosure study, `results/disclosure_checkpoint2.csv` and
`results/disclosure.json` give the held-out results after 2 and 9 proposals.
The reference scores use `results/baselines.csv`, `results/random_constants.csv`,
the starter scores in `results/practice.csv` and the same random search means.
The disclosure study used a different set of problems. Its random search
score equals the mean best value minus mean gain in `results/disclosure.json`.
We report regret to three decimal places because some archived gains were
rounded to four.

## Run a saved program

Use Python 3.11 and uv on macOS or Linux. The 20-query check should give
a gain of 0.015625 and a best value of 0.140625. The next example runs
Astra's full disclosure solver under both rules on one public problem.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run.py starter --smoke
.venv/bin/python run.py full_disclosure --preset s128_easy --rule both
.venv/bin/python -m unittest discover -s tests
```

Run `.venv/bin/python run.py --help` to list the saved programs. Use
`.venv/bin/python run.py astra_44 --heldout` for the four problem types
on seeds 4 through 13. The disclosure and scoring rule tests used private
seeds. Public replays use seed 1 by default and can give different results.

The runner executes saved code locally. Three examples compile C helpers
with `cc`. The original runs used Python 3.10 and PyTorch 2.11. To rebuild
the figure, install `analysis/requirements.txt` and run `python analysis/plot.py`.

We adapted the evaluators, saved programs and results from the collaborative
[protein-design-bo project](https://github.com/pranshupanda/protein-design-bo)
for CSCI 5144. The saved task instructions are in `prompts/`.
