"""Common mutation operator. This source is bundled into each frozen entry."""
import random


class Mutation:
    def __init__(self, initial):
        self.rng = random.Random(0)
        self.seen = {tuple(row) for row in initial["x"]}
        self.pairs = {(a, b) for row in initial["x"] for a, b in zip(row, row[1:])}
        self.replacements = {}

    def child(self, parent, edits):
        child = parent.copy()
        for _ in range(edits):
            i = self.rng.randrange(len(child))
            left = child[i - 1] if i else None
            right = child[i + 1] if i + 1 < len(child) else None
            key = left, child[i], right
            if key not in self.replacements:
                self.replacements[key] = [a for a in range(20) if a != child[i]
                                          and (left is None or (left, a) in self.pairs)
                                          and (right is None or (a, right) in self.pairs)]
            options = self.replacements[key]
            if options:
                child[i] = self.rng.choice(options)
        return child

    def batch(self, propose):
        rows = []
        for _ in range(128):
            for _ in range(20):
                x = propose()
                key = tuple(x)
                if key not in self.seen:
                    break
            self.seen.add(key)
            rows.append(x)
        return rows


def solve(initial, evaluate):
    mutation = Mutation(initial)
    best, parent = max(zip(initial["y"], initial["x"]), key=lambda pair: pair[0])
    stalled_rounds = 0
    for _ in range(32):
        edits = min(len(parent), 1 + stalled_rounds // 2)
        rows = mutation.batch(lambda: mutation.child(parent, edits))
        values = evaluate(rows)
        highest = max(values)
        stalled_rounds = 0 if highest > best else stalled_rounds + 1
        if highest >= best:
            ties = [i for i, value in enumerate(values) if value == highest]
            parent, best = rows[mutation.rng.choice(ties)], highest
