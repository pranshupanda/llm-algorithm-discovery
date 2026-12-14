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
