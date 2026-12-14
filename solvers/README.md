# How the programs choose sequences

Each program implements `solve(initial, evaluate)`. The input contains
128 sequences of length L and their objective values. In each round,
the program sends 128 sequences to `evaluate` and receives 128 values
in the same order. The evaluator records the best value across all rounds.

## Programs written by the models

### Astra

The [Astra program](astra.py#L74) estimates how much each edit could help.
It uses the estimates twice, first to propose candidates and then to
choose which candidates to evaluate.

1. [Fit two kernel ridge regressions](astra.py#L93) on feasible sequences.
   Both use the fraction of positions where two sequences agree.
   One model gives more weight to close matches. A third model predicts
   feasibility once the program has seen an infeasible sequence.
2. [Propose edits](astra.py#L161) to sequences with high scores and combine
   parts of different parents. The program estimates how changing a
   single symbol would affect the predicted objective. It adds randomness
   to explore combinations of edits.
3. [Choose a batch](astra.py#L277) using the predicted values and randomized
   predictions. The program penalizes likely constraint violations and
   candidates similar to others already in the batch.
4. [Update the model weights](astra.py#L309) from prediction errors on
   the new feasible sequences. If at least four are feasible, the program
   updates a running comparison of the two models' errors. Lower recent
   error gives a model more weight in the next round.

The [component tests](../experiments/README.md#optional-controls) change
how the program uses its predictions. We have yet to measure how much
each step contributes.

### GPT-OSS 20B

The [GPT-OSS program](gpt_oss.py#L40) keeps the best 128 sequences seen so
far. It samples parents uniformly from that group. For each candidate it
chooses a random symbol replacement with probability 0.4, a single cut
between two parents with probability 0.3 or a new random sequence with
probability 0.3. A replacement can leave the symbol unchanged.

## Conventional programs

| Program | How it searches |
| --- | --- |
| [Starter](starter.py) | Change one symbol in the current best sequence. Replace the parent only after a strict improvement. |
| [Hill climbing](hill_climb.py) | Add one more edit after every two rounds without an improvement. Allow a new parent with the same value. |
| [Genetic algorithm](genetic.py) | Pick the best of three sampled parents for each side of a crossover. Apply one or two edits and retain the full history. |

Hill climbing and the conventional genetic algorithm restrict replacements
to adjacent pairs observed in the starting examples. Both retry duplicates
up to a fixed limit. GPT-OSS uses neither restriction. The two genetic
algorithms also differ in how they select parents and retain sequences.

Run `shasum -a 256 -c solvers/SHA256SUMS` from the repository root to
check all five files against the saved copies.
