# LLM algorithm discovery

Can a program written by an LLM improve on single-site mutation when both
programs get the same number of objective evaluations?

For this CSCI 5144 project, GPT-6.2 Astra wrote [one Python optimizer](solvers/astra.py)
from a [task description and starter program](agent/task/instruction.md).
A separate evaluator scored it and applied a fixed selection rule.
The model had no tools and saw no practice scores. All subsequent
optimization ran on CPU without an LLM.

## Reproduce the results

From the repository root, run this with Python 3.11 or later.

```sh
python3 analysis/report.py
```

This checks the frozen files and recomputes both tables and the paired
confidence interval from the [saved measurements](results/). It uses only
the Python standard library. No Docker, API key or model subscription is needed.

| Held-out setting | Single-site mutation | Astra | Astra wins / ties / losses |
| --- | ---: | ---: | ---: |
| 15 symbols, 2 motifs | 0.3438 | 0.0688 | 7 / 3 / 0 |
| 32 symbols, 2 motifs | 0.2875 | 0.1250 | 5 / 4 / 1 |
| 64 symbols, 8 motifs | 0.7473 | 0.7851 | 5 / 1 / 4 |
| Mean across settings | 0.4595 | 0.3263 | 17 / 8 / 5 |

The entries are mean final simple regret. Lower is better. Both programs
completed all 30 held-out instances. Astra reduced average regret by 0.1332,
but had higher mean regret on the 64-position setting. Mean elapsed time
per instance increased from 0.23 to 4.53 seconds, including worker startup
and scoring. These measurements describe one generated program.

![Mean simple regret by sequence length and query count](docs/convergence.png)

Each panel averages ten paired instances. Bands show one standard error.
The same ten seeds recur across the three lengths. The overall paired
95% t interval for the reduction in regret is 0.0638 to 0.2027, using one
average difference per seed.

## Run the code

After [setting up the Docker worker](experiments/README.md), choose one path.
Replay uses the saved Astra program. The second command sends one request
to a [local vLLM server](agent/local.md) on port 8000. Both grade the program
against the same starter on nine practice instances.

```sh
.venv/bin/python run.py --backend replay
.venv/bin/python run.py --backend vllm --model openai/gpt-oss-20b
```

The local model is optional. Its results stay under `runs/` and do not
change the comparison above. Use `--generate-only` on a GPU node if Docker
is available only on the evaluation machine.

## Other ways to reproduce the experiment

- [Replay the public practice split](experiments/README.md) in Docker.
  After the default run, use `python3 analysis/report.py --check-practice runs/practice`
  to compare all 18 trajectories and infeasible counts with the archive.
- [Replay the Harbor task](agent/README.md) to check the saved response,
  artifact transfer and host verifier without calling Astra.
- [Regenerate the figure](analysis/README.md) as a PDF and PNG.
- [Compare conventional optimizers](solvers/README.md) or try the
  [two component controls](experiments/README.md#optional-controls).
  These follow-up methods are outside the table above.

## Evaluation protocol

The synthetic [Ehrlich functions](https://arxiv.org/abs/2407.00236) use a
20-symbol alphabet. The [settings](benchmark/genbo.py) follow
[GenBO, Section 6.2](https://arxiv.org/abs/2510.25240). Each program
starts with the same 128 scored sequences for an instance. It submits
32 batches of 128 candidates. Repeated and infeasible candidates count.
Only the host can sample starting sequences. Simple regret is one minus
the best objective value seen, including the initial observations.

The [selection rule](experiments/evaluate.py) requires nine completed practice
instances and a reduction in mean regret greater than 1e-9. Mean practice
regret fell from 0.4334 to 0.4038. Both programs were frozen before drawing
the private evaluation seeds. The archive contains matched pair IDs and
initial data hashes. New private runs draw new instances. The five released
GenBO seeds form a separate comparison split.

The scorer, worker, prompt, trial records and baseline code come from the
collaborative [protein-design-bo project](https://github.com/pranshupanda/protein-design-bo).
The [selection record](results/selection.json) identifies the original
source hashes and Docker image. The course runner preserves the scoring
code and isolates each submission in an offline worker.
