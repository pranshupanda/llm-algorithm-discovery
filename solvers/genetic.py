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
    population, fitness = list(initial["x"]), list(initial["y"])

    def tournament():
        picks = mutation.rng.choices(range(len(population)), k=3)
        return population[max(picks, key=fitness.__getitem__)]

    def propose():
        a, b = tournament(), tournament()
        for _ in range(10):
            cut = mutation.rng.randrange(1, len(a))
            if (a[cut - 1], b[cut]) in mutation.pairs:
                a = a[:cut] + b[cut:]
                break
        return mutation.child(a, mutation.rng.randint(1, 2))

    for _ in range(32):
        rows = mutation.batch(propose)
        values = evaluate(rows)
        population.extend(rows)
        fitness.extend(values)
