import math
import torch

# Surrogate Model Logic

class Surrogate:
    """
    Exact GP over sequences with an exponential Hamming-distance kernel.

    A GP suits ~30 observations far better than a trained network: it has no
    training loop to get wrong, gives calibrated uncertainty for free, and its
    one length-scale is chosen by marginal likelihood instead of by hand. The
    kernel exp(-hamming / ell) treats the sequence jointly, so it captures
    interactions between positions rather than scoring each position alone.
    """

    # Candidate length-scales as fractions of L; picked by marginal likelihood.
    LENGTHSCALE_FRACTIONS = (0.01, 0.03, 0.1, 0.3, 1.0)
    NOISE = 1e-3

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor):
        """Fits the GP on the finite observations in (train_x, train_y)."""
        y = train_y.reshape(-1).to(torch.double)
        mask = torch.isfinite(y)
        self.x = train_x[mask].long()
        y = y[mask]
        # Standardize so one prior scale fits every instance; guard a flat dataset.
        self.y_mean = y.mean() if y.numel() else torch.tensor(0.0, dtype=torch.double)
        std = y.std() if y.numel() > 1 else torch.tensor(1.0, dtype=torch.double)
        self.y_std = std if std > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std

        L = train_x.shape[1]
        dist = self._hamming(self.x, self.x)
        best = None
        for frac in self.LENGTHSCALE_FRACTIONS:
            ell = max(frac * L, 1.0)
            fit = self._factor(torch.exp(-dist / ell))
            if fit is None:
                continue
            chol, alpha = fit
            # log p(y) = -0.5 y^T K^-1 y - sum log diag(chol) + const
            lml = -0.5 * (self.y @ alpha) - torch.log(torch.diagonal(chol)).sum()
            if best is None or lml > best[0]:
                best = (lml, ell, chol, alpha)
        if best is None:  # every factorization failed: fall back to prior-only predictions
            self.ell, self.chol, self.alpha = max(0.1 * L, 1.0), None, None
        else:
            _, self.ell, self.chol, self.alpha = best

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Pairwise Hamming distances, (Na, Nb) double."""
        return (a.unsqueeze(1) != b.unsqueeze(0)).sum(-1).to(torch.double)

    def _factor(self, K: torch.Tensor):
        """Cholesky of K + noise with escalating jitter; returns (chol, alpha) or None."""
        n = K.shape[0]
        eye = torch.eye(n, dtype=torch.double)
        for jitter in (self.NOISE, 1e-3, 1e-2, 1e-1):
            chol, info = torch.linalg.cholesky_ex(K + jitter * eye)
            if int(info) == 0:
                alpha = torch.cholesky_solve(self.y.unsqueeze(-1), chol).squeeze(-1)
                return chol, alpha
        return None

    def forward(self, x: torch.Tensor):
        """Returns (mean, std) of the predictive distribution at x, each shape (M,), in y units."""
        m = x.shape[0]
        if self.chol is None or self.x.shape[0] == 0:
            mean = torch.full((m,), float(self.y_mean), dtype=torch.double)
            return mean, torch.full((m,), float(self.y_std), dtype=torch.double)
        k_star = torch.exp(-self._hamming(x.long(), self.x) / self.ell)  # (M, N)
        mean = k_star @ self.alpha
        v = torch.cholesky_solve(k_star.t(), self.chol)                  # (N, M)
        var = (1.0 - (k_star * v.t()).sum(-1)).clamp_min(1e-12)          # prior var is 1
        return mean * self.y_std + self.y_mean, var.sqrt() * self.y_std

# BOLoop Logic

class BayesianOptimizationLoop:
    """
    Main loop to fit surrogate, define acquisition function and optimize it.
    """

    N_SEEDS = 20           # mutate around the best few observations
    N_CANDIDATES = 8192    # mutants scored by the acquisition per step
    MAX_EDITS = 20         # substitutions per mutant: local, but able to leave a plateau
    CROSSOVER_FRACTION = 0.4
    UCB_BETA = 2.0         # more exploratory UCB (unused after switching to EI)
    N_STRUCTURE = 256      # free sample_initial draws used to learn the feasible structure
    N_RANDOM_SEEDS = 512   # random feasible seeds added each iteration

    def __init__(self, eval_fn, bounds: torch.Tensor, seq_length: int, num_states: int):
        """
        :param eval_fn: Callable that evaluates a batch of sequences and returns a tensor of scores.
        :param bounds: A 2 x d tensor of [lower, upper] limits.
        :param seq_length: The length of the sequence (L).
        :param num_states: The alphabet size (number of states v); valid tokens are 0..num_states-1.
        """
        self.eval_fn = eval_fn
        self.bounds = bounds
        self.seq_length = seq_length
        self.num_states = num_states
        self.train_x = None
        self.train_y = None
        self.gen = torch.Generator().manual_seed(0)  # local RNG; global state untouched

    def initialize_dataset(self, n_points: int) -> None:
        """Draws and evaluates n_points feasible sequences; only used if no data was provided."""
        self.train_x = self.eval_fn.sample_initial(n_points)
        self.train_y = self.eval_fn(self.train_x)

    def _learn_allowed_transitions(self) -> None:
        """Builds a (v, v) mask of token pairs seen adjacent in known-feasible sequences.

        Arbitrary edits often break feasibility. Restricting edits to transitions
        already observed in feasible sequences keeps proposals inside the region we
        have evidence for, and sample_initial is free, so the evidence costs no budget.
        """
        x = self.eval_fn.sample_initial(self.N_STRUCTURE)
        finite = torch.isfinite(self.train_y.reshape(-1))
        x = torch.cat([x, self.train_x[finite]]).long()
        allowed = torch.zeros(self.num_states, self.num_states, dtype=torch.bool)
        allowed[x[:, :-1].reshape(-1), x[:, 1:].reshape(-1)] = True
        self.allowed = allowed

    def fit_surrogate(self) -> Surrogate:
        """Fits and returns a GP on all finite observations."""
        # If we have no finite observations yet, return a prior-only surrogate
        if not torch.isfinite(self.train_y).any():
            return Surrogate(self.train_x, self.train_y)
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(self, model: Surrogate):
        """Returns Expected Improvement (EI) acquisition, which balances exploration and exploitation."""
        # Current best finite value
        best_val = self.train_y.reshape(-1).max().item()
        xi = 0.1   # stronger exploration bias

        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            std = std.clamp_min(1e-12)          # avoid division by zero
            u = mean - best_val - xi
            z = u / std
            # Standard normal CDF and PDF
            phi = torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
            Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2.0)))
            ei = u * Phi + std * phi
            ei[std == 0] = 0.0
            return ei
        return acq

    def _candidates(self) -> torch.Tensor:
        """Mutants of the best observed sequences and additional random feasible seeds,
        using only allowed transitions and filtering out duplicates.  If no mutants are
        feasible, a fresh batch of random seeds is returned as a fallback."""
        # Start with the best points
        y = self.train_y.reshape(-1).clone()
        y[~torch.isfinite(y)] = -math.inf
        k = min(self.N_SEEDS, int(torch.isfinite(y).sum()))
        if k == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)
        seeds = self.train_x[torch.topk(y, k).indices].long()

        # Add random feasible seeds from the free sample_initial method
        random_seeds = self.eval_fn.sample_initial(self.N_RANDOM_SEEDS).long()
        seeds = torch.cat([seeds, random_seeds], dim=0)

        n, L, v = self.N_CANDIDATES, self.seq_length, self.num_states
        cand = seeds[torch.randint(0, seeds.shape[0], (n,), generator=self.gen)].clone()

        # Two-point crossover on a share of the candidates: splice a segment of
        # one good sequence into another. A rugged objective is often improved by
        # combining what two good sequences got right, which point edits reach
        # only by luck. Junctions are checked against the allowed transitions below.
        n_cross = int(n * self.CROSSOVER_FRACTION) if seeds.shape[0] > 1 else 0
        if n_cross:
            donors = seeds[torch.randint(0, seeds.shape[0], (n_cross,), generator=self.gen)]
            cuts = torch.sort(torch.randint(0, L + 1, (n_cross, 2), generator=self.gen), dim=1).values
            idx = torch.arange(L).unsqueeze(0)
            seg = (idx >= cuts[:, :1]) & (idx < cuts[:, 1:])
            cand[:n_cross] = torch.where(seg, donors, cand[:n_cross])

        # Point edits on the rest (and on none of the crossovers: n_edits = 0 there).
        n_edits = torch.randint(1, self.MAX_EDITS + 1, (n,), generator=self.gen)
        n_edits[:n_cross] = 0
        for e in range(self.MAX_EDITS):
            rows = torch.nonzero(n_edits > e).squeeze(-1)
            pos = torch.randint(0, L, (rows.numel(),), generator=self.gen)
            tok = torch.randint(0, v, (rows.numel(),), generator=self.gen)
            cand[rows, pos] = tok

        feasible = self.allowed[cand[:, :-1], cand[:, 1:]].all(-1)
        cand = torch.unique(cand[feasible], dim=0)
        if cand.numel() == 0:
            return cand
        seen = (cand.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
        return cand[~seen]

    def optimize_and_query(self, acq_function) -> bool:
        """Queries the candidate maximizing the acquisition; skips infeasible points."""
        cand = self._candidates()
        if cand.shape[0] == 0:
            return False
        with torch.no_grad():
            best = cand[acq_function(cand).argmax()].unsqueeze(0)
        y = self.eval_fn(best).reshape(-1, 1).to(torch.double)
        # Only add feasible observations to the training set
        if torch.isfinite(y).all():
            self.train_x = torch.cat([self.train_x, best])
            self.train_y = torch.cat([self.train_y.reshape(-1, 1).to(torch.double), y])
        return True

    def run(self, iterations: int) -> float:
        """Spends `iterations` queries, one per step, and returns the best finite score observed."""
        if self.train_x is None:
            self.initialize_dataset(10)
        self._learn_allowed_transitions()
        for _ in range(iterations):
            model = self.fit_surrogate()
            if not self.optimize_and_query(self.get_acquisition(model)):
                break
        y = self.train_y.reshape(-1)
        y = y[torch.isfinite(y)]
        return float(y.max()) if y.numel() else 0.0

# Main Optimization Logic & Quick Testing

if __name__ == "__main__":
    import time
    from evaluator import evaluate

    print("Starting quick local test using evaluator.py...")
    start_time = time.time()

    try:
        results = evaluate(__file__)

        print("\nEvaluator Results:")
        for k, v in results.metrics.items():
            print(f"  {k}: {v:.4f}")
        # Why any instance was penalized; this is what the agent is shown.
        if results.artifacts.get("feedback"):
            print("\n" + results.artifacts["feedback"])

        print(f"\nTotal time taken: {time.time() - start_time:.2f} seconds")
    except Exception as e:
        print(f"Test failed: {e}")
