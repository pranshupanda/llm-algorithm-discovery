# Optimizers

Each file defines a self-contained `solve(initial, evaluate)`. The worker
loads one file at a time. The two baselines share mutation code because
each submission must run without importing any other files from this repo.

| File | How it chooses candidates | In the original paired trial |
| --- | --- | --- |
| [starter.py](starter.py) | Change one symbol of the best sequence so far. Keep strict improvements. | Yes |
| [astra.py](astra.py) | Combine two kernel regressors using recent prediction errors. Guide edits and crossover with predictions, penalize likely infeasibility and diversify the batch. | Yes |
| [hill_climb.py](hill_climb.py) | Restrict edits to observed adjacent pairs and increase the number of edits after stalls. | No |
| [genetic.py](genetic.py) | Use tournament selection, one-point crossover and mutation with the same adjacent-pair filter. | No |

The first two files are byte-for-byte copies of the frozen trial entries.
The last two come from the earlier conventional comparison in the research
project. They are available for follow-up comparisons on a common split.
Run `shasum -a 256 -c solvers/SHA256SUMS` from the repository root to
check all four files.
