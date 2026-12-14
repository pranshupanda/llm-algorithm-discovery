# How to read the results

Run `python3 analysis/report.py` from the repository root. The script
checks the saved program and scorer hashes before computing the means.

## Practice

The [original practice records](practice.jsonl) contain the starter and
Astra results used for [selection](selection.json). The evaluator kept the
Astra program because it finished all nine problems and reduced mean
regret by more than 0.000000001.

We then [replayed all five programs](comparison/records.jsonl) with
[identical settings](comparison/setup.json). The replay records include
hashes of the starting sequences and scores. The hashes match across
all five programs within each problem. The original Astra and starter
records have no input hashes, but every regret value and infeasible
count matched the replay.

Each line records one program on one problem. The pair number identifies
the practice seed. The first value in `regret_by_round` uses only the
starting examples. The last value includes batch 32. Each program used
4,096 evaluations. The evaluator counted every infeasible submission.

## Held-out test

The [test records](heldout.jsonl) contain ten pairs at each length.
Pair numbers replace private seeds. Each pair has the same input hash
for both programs. You can recompute the statistics from the records.
Rerunning the private evaluation draws new instances.

For each seed, we subtracted Astra's regret from the starter's regret at
each length. We averaged the three differences to get one value per seed.
We used the ten values to compute a paired t interval with nine degrees of
freedom. The interval describes variation across seeds for one program.

The recorded time includes worker startup and scoring. It excludes the
time the model spent writing the program. The original driver hashes in
`selection.json` refer to the research repository. The course runner
uses the same scorer, problem settings and worker.
