import torch


class BayesianOptimizationLoop:
    """Baseline: steady-state genetic algorithm with no surrogate model. Parents come from 3-way tournaments over every sequence
    evaluated so far, the child is a one-point crossover (kept feasible) with one or two mutations."""

    N_STRUCTURE = 1000   # free feasible draws used to learn which adjacent token pairs are allowed (the same help the other programs get)

    def __init__(self, eval_fn, bounds: torch.Tensor, seq_length: int, num_states: int):
        """Stores the problem; the random generator is local and seeded (change the seed to get another run)."""
        self.eval_fn = eval_fn
        self.bounds = bounds
        self.seq_length = seq_length
        self.num_states = num_states
        self.train_x = None
        self.train_y = None
        self.gen = torch.Generator().manual_seed(0)

    def initialize_dataset(self, n_points: int) -> None:
        """Draws and evaluates n_points feasible sequences; only used if no data was provided."""
        self.train_x = self.eval_fn.sample_initial(n_points)
        self.train_y = self.eval_fn(self.train_x)

    def _learn_structure(self) -> None:
        """Learns the (v, v) mask of token pairs seen next to each other in feasible sequences."""
        v = self.num_states
        x = self.eval_fn.sample_initial(self.N_STRUCTURE).long()
        pair = x[:, :-1].reshape(-1) * v + x[:, 1:].reshape(-1)
        self.allowed = torch.bincount(pair, minlength=v * v).reshape(v, v) > 0

    def _rand(self, high: int) -> int:
        """A random integer in [0, high) from the local generator."""
        return int(torch.randint(0, high, (1,), generator=self.gen))

    def _mutate(self, x: torch.Tensor, n_edits: int) -> torch.Tensor:
        """Changes n_edits positions to other tokens that keep both neighbouring pairs allowed (so the result stays feasible)."""
        x = x.clone()
        for _ in range(n_edits):
            pos = self._rand(self.seq_length)
            ok = torch.ones(self.num_states, dtype=torch.bool)
            if pos > 0:
                ok &= self.allowed[x[pos - 1]]
            if pos < self.seq_length - 1:
                ok &= self.allowed[:, x[pos + 1]]
            ok[x[pos]] = False
            choices = torch.nonzero(ok).reshape(-1)
            if choices.numel():
                x[pos] = choices[self._rand(choices.numel())]
        return x

    def _query(self, x: torch.Tensor) -> float:
        """Spends one query on x and records it."""
        y = float(self.eval_fn(x.unsqueeze(0)).reshape(-1)[0])
        self.train_x = torch.cat([self.train_x, x.unsqueeze(0)])
        self.train_y = torch.cat([self.train_y.reshape(-1, 1).to(torch.double), torch.tensor([[y]], dtype=torch.double)])
        return y

    def _start(self):
        """Common set-up: data, structure, best point so far and the set of sequences already queried."""
        if self.train_x is None:
            self.initialize_dataset(10)
        self._learn_structure()
        y = self.train_y.reshape(-1).to(torch.double)
        y = torch.where(torch.isfinite(y), y, torch.full_like(y, -float("inf")))
        i = int(torch.argmax(y))
        return self.train_x[i].long().clone(), float(y[i]), {tuple(r.tolist()) for r in self.train_x.long()}

    def _tournament(self) -> torch.Tensor:
        """The best of three random evaluated sequences."""
        y = self.train_y.reshape(-1)
        picks = [self._rand(y.numel()) for _ in range(3)]
        return self.train_x[max(picks, key=lambda i: float(y[i]))].long()

    def _crossover(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """One-point crossover at a cut where the junction pair is allowed; falls back to a copy of a."""
        for _ in range(10):
            cut = 1 + self._rand(self.seq_length - 1)
            if bool(self.allowed[a[cut - 1], b[cut]]):
                return torch.cat([a[:cut], b[cut:]])
        return a.clone()

    def run(self, iterations: int) -> float:
        """Spends `iterations` queries, one per step, and returns the best finite score observed."""
        _, best_y, seen = self._start()
        for _ in range(iterations):
            for _try in range(20):
                child = self._mutate(self._crossover(self._tournament(), self._tournament()), 1 + self._rand(2))
                if tuple(child.tolist()) not in seen:
                    break
            seen.add(tuple(child.tolist()))
            best_y = max(best_y, self._query(child))
        return float(best_y)
