"""
submission.py

Optimizer for the sequence‑selection benchmark.

This implementation uses a lightweight genetic algorithm that runs for a fixed
budget of 32 evaluation rounds, each evaluating 128 candidate sequences
(4096 evaluations in total).  The population is initialized from the 128
feasible sequences supplied in `initial["x"]`, together with their objective
values in `initial["y"]`.  Each round generates a new batch of candidates by
combining the best individuals in the current population using:

* **Mutation** – a single position is replaced by a random value (0‑19).
* **Crossover** – a random cut‑point is chosen and the two halves of two
  parents are joined.
* **Random sampling** – a completely random sequence (used rarely to keep
  diversity).

The population is kept at a fixed size of 128 by always retaining the
top‑scoring individuals after each round.  The best sequence observed
across all rounds is recorded, though the solver does not explicitly
output it – the grader keeps track of the best score internally.

Assumptions:

1. Feasible sequences are those that can be produced by mutating or
   recombining known feasible sequences; random sequences may be
   infeasible (the evaluator will return −1 for them).
2. The objective function is deterministic and bounded; higher values are
   better.
3. The evaluation budget (32×128) is sufficient for the genetic
   exploration to locate high‑scoring sequences for the problem sizes
   L∈{15,32,64}.

"""

import random
from typing import List, Tuple, Dict, Any

def solve(initial: Dict[str, Any], evaluate) -> None:
    """
    Run the genetic optimizer on the given instance.

    Parameters
    ----------
    initial : dict
        Dictionary containing:
            - "preset": problem name (unused here)
            - "x": list of 128 initial feasible sequences (list of ints)
            - "y": list of 128 corresponding objective values
    evaluate : callable
        Function that accepts a list of 128 sequences and returns a list of
        128 objective values (−1 for infeasible sequences).
    """
    rng = random.Random(0)          # deterministic behaviour
    L = len(initial["x"][0])        # sequence length

    # Initialise population: list of (score, sequence) tuples
    population: List[Tuple[float, List[int]]] = [
        (score, seq.copy()) for score, seq in zip(initial["y"], initial["x"])
    ]
    # Keep the top 128 individuals
    population.sort(key=lambda p: p[0], reverse=True)
    population = population[:128]

    # Track global best
    best_score, best_seq = population[0]

    # 32 evaluation rounds, each producing 128 candidates
    for _ in range(32):
        batch: List[List[int]] = []

        for _ in range(128):
            choice = rng.random()
            if choice < 0.4:  # Mutation
                parent_seq = rng.choice(population)[1]
                child = parent_seq.copy()
                idx = rng.randrange(L)
                new_val = rng.randrange(20)
                child[idx] = new_val
                batch.append(child)

            elif choice < 0.7:  # Crossover
                p1 = rng.choice(population)[1]
                p2 = rng.choice(population)[1]
                if p1 is p2:
                    child = p1.copy()
                else:
                    cut = rng.randrange(1, L)
                    child = p1[:cut] + p2[cut:]
                batch.append(child)

            else:  # Random sampling
                child = [rng.randrange(20) for _ in range(L)]
                batch.append(child)

        # Evaluate the batch
        values = evaluate(batch)

        # Update best score and population
        for val, seq in zip(values, batch):
            if val > best_score:
                best_score, best_seq = val, seq
            population.append((val, seq))

        # Keep only the top 128 individuals
        population.sort(key=lambda p: p[0], reverse=True)
        population = population[:128]

    # The solver does not need to print anything; the grader tracks the best
    # value internally.  The function simply returns after the last batch.
    return
