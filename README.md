# Algorithm Discovery or Benchmark Exploitation? Sample-Efficient Protein Design via LLM-Based Optimization

We built a Python system to test whether language models can improve a
search algorithm for simulated protein design. Each program could test
100 new sequences to find one that matched a set of hidden patterns.

Three models made **600 attempts** to improve the starting program. Our
evaluator scored the programs and selected the winners. Astra's programs
had the highest average gain over random search on unseen problems.

In a separate experiment, Astra saw the scoring rule before writing its
program. The program solved **38 of 40 problems**. When we changed how
partial matches earned credit, it solved **none**. The optimal sequences
stayed the same.

## Check the results

From the repository root, run the following with Python 3.11 or later.
No extra packages, GPU or model account are required.

```sh
python3 analysis/report.py
```

The script checks file hashes and reproduces all 15 selections from the
recorded practice scores. It reads the fixed baseline and transfer results
from saved summaries. See `analysis/report.py` for the selection rule and
`benchmark/evaluator.py` for scoring.

## How we evaluated the programs

We used [Ehrlich functions](https://arxiv.org/abs/2407.00236). Each sequence
has 128 positions and 20 possible symbols per position. Some adjacent
pairs are forbidden. For each hidden pattern, called a motif, the evaluator
finds the best match anywhere in the sequence, with the specified gaps.
It multiplies the fractions of matching symbols across motifs. A sequence
that obeys the constraints and matches every motif scores 1.

Each program started with ten scored examples and had 60 seconds to
request up to 100 more scores. **Gain** is the program's best score minus
the best from random search over valid sequences with the same start
and budget. Higher is better. The budget excludes development costs.

## How the programs compared

The models edited a Bayesian optimizer that used a Gaussian process to
predict scores and an upper confidence bound to choose sequences.
We kept an edit only if it improved mean gain on four practice problems.
We then tested each final program on 40 unseen problems.

| Method | Mean gain | Sample SD |
| --- | ---: | ---: |
| GPT-6 Astra | 0.1201 | 0.0353 |
| Qwen3.8-Flash-Next | 0.0692 | 0.0128 |
| GPT-OSS 20B | 0.0542 | 0.0326 |
| Original Bayesian optimizer | 0.0324 | — |
| Random search over optimizer constants | 0.0280 | 0.0187 |
| Hill climbing | 0.0194 | 0.0034 |
| Genetic algorithm | 0.0067 | 0.0108 |

Each model ran five searches of 40 proposals. The standard deviation
measures variation across searches or random seeds. We ran the original
optimizer once. Hardware and generation settings differed across models.

### What the query budget left out

Every program could request extra valid sequences for free. The sampler
returned sequences without scores. All 15 winners contain calls to this
sampler beyond the starting examples. The original optimizer, hill
climbing and the genetic algorithm also used it.

For example, `solvers/search/astra_44.py` requests 2,048 sequences before
its first paid query. Each has 127 adjacent pairs, giving 260,096
observations including repeats. The program filters out edits that introduce
unseen pairs. We did not measure how much free sampling helped.

## How much did the scoring rule matter?

![Optima found under three disclosure levels and two scoring rules](figures/specialization.png)

**A. Information given to Astra.** In a separate experiment, GPT-6.2 Astra
started from feasible random search. All groups had the sampler, 12 practice
problems and the same 40 test problems. Each point represents the program
selected after nine proposals. Lines show the mean over five searches.

Mean gain rose from 0.1332 with the interface and practice feedback to
0.7402 with the paper and formula together. Adding the generator code
brought the mean to 0.7647. We included the top test performer from each
group in `solvers/disclosure/` as an example.

**B. Changing the scoring rule.** Astra could inspect the generator and
scorer when writing `full_disclosure.py`. We kept the program, motifs and
starting sequences fixed across 40 pairs.

| Rule | Solver's mean best value | Random search | Mean gain | Optima |
| --- | ---: | ---: | ---: | ---: |
| Product | 0.9879 | 0.1761 | 0.81181 | 38/40 |
| Arithmetic mean | 0.6258 | 0.6070 | 0.01875 | 0/40 |

The program leaves out groups of symbols. A positive product tells it that
every motif still has at least one match. Under the arithmetic mean, motif
scores of 1 and 0 give a positive value of 0.5. The program can then
discard a correct guess about which symbols a motif needs. Both rules
award 1 to the same sequences, so the optimum count remains comparable.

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
