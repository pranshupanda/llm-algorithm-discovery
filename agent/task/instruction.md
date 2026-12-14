## Developer

Write an optimizer that works on new instances. Return only Python code for
`submission.py`. In a short module docstring, explain how you choose the next
batch and which assumptions your approach relies on.

At runtime, learn only from `initial` and `evaluate`. Do not identify the
benchmark, reconstruct its scoring formula, recover seeds or inspect the grader.

## User

Find a sequence with the highest value you can. You start with examples that have already been tested. Decide which sequences to try together, then use the results to plan your next batch.

### What to implement

Write `solve(initial, evaluate)`. You may change or replace the program below.
The evaluator keeps the best value, so return normally after the last batch.

- `initial["preset"]` sets the sequence length L. For `m15`, `m32` and `m64`, L is 15, 32 and 64 respectively.
- `initial["x"]` contains 128 feasible sequences. Each is a list of L integers from 0 to 19.
- `initial["y"]` contains their 128 objective values in the same order.

Call `evaluate(rows)` exactly 32 times. Each call takes a list of 128 sequences
and returns all 128 values together, in order. That gives you 4,096 new
evaluations. Repeats count. Infeasible sequences count and return −1.
There is no separate sampler.

### How we select a program

The optimum is 1. Simple regret is **1 minus the highest value observed**,
including the initial examples. Lower is better. We keep a program if it
finishes all nine practice instances and reduces mean final simple regret
by more than 1e-9. Errors, timeouts and incomplete runs disqualify the
proposal. Submitting the same syntax tree again uses a turn and reuses its result.

### Implementation

Use Python only. Keep your solver in `submission.py`. Use standard import
statements for the Python standard library, NumPy, SciPy or CPU PyTorch.
Do not generate or compile code, load native libraries directly or start
subprocesses.

Each instance runs offline on linux/arm64 with 8 CPUs and 3 GiB of RAM.
The evaluator stops an instance after 5 minutes, including imports and all 32 rounds.
Finishing faster earns no extra credit.

### Current program

```python
"""Starting program: mutate one site of the best observed sequence per candidate."""
import random


def solve(initial, evaluate):
    rng = random.Random(0)
    score, parent = max(zip(initial["y"], initial["x"]), key=lambda pair: pair[0])
    for _ in range(32):
        batch = []
        for _ in range(128):
            x = parent.copy()
            i = rng.randrange(len(x))
            x[i] = (x[i] + rng.randrange(1, 20)) % 20
            batch.append(x)
        values = evaluate(batch)
        i = max(range(len(batch)), key=values.__getitem__)
        if values[i] > score:
            score, parent = values[i], batch[i]
```

Proposal 1 of 5. Return the full Python source.
