# One frozen proposal

Each JSON line is one complete instance. Group rows by `pair` and
`preset` to compare methods. Round zero uses only the 128 initial
observations. Round 32 includes the last batch. The `infeasible` count
covers the 4,096 submitted candidates. The recorded wall time includes
worker startup and scoring, and excludes authoring the program.

- [Practice](practice.jsonl) has nine pairs. The pair numbers match the
  public practice seeds. Original practice records have no input hashes.
- [Held-out](heldout.jsonl) has 30 pairs. Pair numbers are arbitrary IDs.
  The same ID recurs across all three lengths. Matching SHA-256 hashes
  verify identical initial observations within each pair.
- [Selection](selection.json) records the original program hashes, worker
  image and evaluator fingerprints. The two driver hashes refer to the
  research checkout. The course runner combines their Docker and split
  logic in a smaller CLI.

The data files retain the measured curves, budgets, timing and outcomes.
Private seeds and the original host filesystem paths are excluded.
Use `python3 analysis/report.py` to validate the archived comparison.
