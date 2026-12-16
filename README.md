# Algorithm Discovery or Benchmark Exploitation? Sample-Efficient Protein Design via LLM-Based Optimization

We built a Python system to test whether language models can improve a
search algorithm for simulated protein design. Each program could test
100 new sequences to find one that matched a set of hidden patterns.

Three models proposed **600 edits** to a Bayesian optimizer. Our evaluator
scored the programs and selected the winners. GPT-6 Astra's programs
had the highest average gain over random search among the three models.

## How the programs compared

Each program started with ten scored examples and had 60 seconds to request
up to 100 more scores. **Gain** is its best score minus the best score from
random search over valid sequences with the same start and budget. We
tested each final program on 40 unseen problems. Higher is better. The
query budget excludes the cost of developing each program.

![Mean practice gain by proposal. GPT-6 Astra ends at 0.2004, Qwen at 0.1413 and GPT-OSS at 0.1007. In the separate nine-proposal experiment, Astra ends at 0.1634 with the interface, 0.8554 with the paper and formula, and 0.8513 with the generator code added.](figures/performance.png)

**Lines show practice gain.** After each proposal, we averaged the
practice gains of the five programs the evaluator kept, one per search.
Proposal zero is the starting program. Solid lines cover 40 proposals.
Dashed lines stop at nine.

**The legend shows test gain** on unseen problems. The sample standard
deviation (SD) measures variation across five searches or random seeds.
We omit SD for single runs. Compare methods within each experiment because
the starting programs, practice problems and test sets differed.

**Model searches.** Each model ran five searches of 40 proposals. The
starting optimizer used a Gaussian process to predict scores and an upper
confidence bound to choose sequences. We kept an edit only if it improved
mean gain on four practice problems. Hardware and generation settings
differed across models.

**What Astra knew.** GPT-6.2 Astra started from random search over valid
sequences. All three groups had the same interface, 12 practice problems
and 40 test problems. After nine proposals per search, mean test gain was
0.1332 with the interface and practice feedback alone. Providing the paper
and formula together raised it to 0.7402. Adding the generator code brought
it to 0.7647. We saved the program with the highest test gain from each
group in `solvers/disclosure/`.

**Full disclosure.** Astra could inspect both the generator and the scoring
code. We tested this one program on a separate set of 40 problems. It
found the optimum on **38 of 40** under the original rule and **none**
when we changed how partial matches earned credit.

## How we evaluated the programs

We used [Ehrlich functions](https://arxiv.org/abs/2407.00236). Each sequence
has 128 positions and 20 possible symbols per position. Some adjacent
pairs are forbidden. For each hidden pattern, called a motif, the evaluator
finds the best match anywhere in the sequence, with the specified gaps.
It multiplies the fractions of matching symbols across motifs. A sequence
that obeys the constraints and matches every motif scores 1.

### What the query budget left out

Every program could request extra valid sequences for free. The sampler
returned sequences without scores. All 15 winners contain calls to this
sampler beyond the starting examples. The original optimizer, hill
climbing and the genetic algorithm also used it.

For example, `solvers/search/astra_44.py` requests 2,048 sequences before
its first paid query. Each has 127 adjacent pairs, giving 260,096
observations including repeats. The program filters out edits that introduce
unseen pairs. We did not measure how much free sampling helped.

## Why the scoring rule mattered

We ran `full_disclosure.py` twice on each problem, keeping the motifs and
starting sequences fixed. Only the way we combined motif scores changed.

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

The script checks file hashes and replays the 15 model searches and 15
disclosure searches from `results/practice.csv` and
`results/disclosure_practice.csv`. It reads the baseline and transfer
results from saved summaries. See `analysis/report.py` for the selection
rule and `benchmark/evaluator.py` for scoring.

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
