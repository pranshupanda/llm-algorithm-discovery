import math
import torch
import torch.nn.functional as F

# Surrogate Model Logic

class Surrogate:
    """
    Gaussian Process surrogate with Hamming kernel.
    Provides predictive mean and variance in the original y scale.
    """

    NOISE = 1e-4

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, num_states: int = None):
        """Fits a Gaussian Process on finite observations."""
        y = train_y.reshape(-1).to(torch.double)
        mask = torch.isfinite(y)
        self.x_train = train_x[mask].long()
        y = y[mask]
        self.y_mean = y.mean() if y.numel() else torch.tensor(0.0, dtype=torch.double)
        std = y.std() if y.numel() > 1 else torch.tensor(1.0, dtype=torch.double)
        self.y_std = std if std > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std

        if num_states is None:
            num_states = int(self.x_train.max().item() + 1)
        self.num_states = num_states

        N, L = self.x_train.shape
        gamma = 1.0 / float(L)  # kernel lengthscale

        # pairwise Hamming distances
        # shape (N, N)
        diff = (self.x_train.unsqueeze(1) != self.x_train.unsqueeze(0)).sum(dim=2).to(torch.double)
        K = torch.exp(-gamma * diff)
        K += self.NOISE * torch.eye(N, dtype=torch.double)

        # Cholesky factor
        self.L_chol = torch.linalg.cholesky(K)
        # Posterior weights alpha = (K + sigma_n^2 I)^{-1} y
        self.alpha = torch.cholesky_solve(self.y.unsqueeze(-1), self.L_chol).squeeze(-1)
        self.gamma = gamma
        self.noise = self.NOISE

    def forward(self, x: torch.Tensor):
        """Returns (mean, std) of predictive distribution at x."""
        M = x.shape[0]
        # Hamming distances between test and train
        diff = (x.unsqueeze(1) != self.x_train.unsqueeze(0)).sum(dim=2).to(torch.double)
        k_star = torch.exp(-self.gamma * diff)  # shape (M, N)

        mean = (k_star @ self.alpha)

        # Solve for variance term
        # v = (K + sigma_n^2 I)^{-1} k_star^T
        v = torch.cholesky_solve(k_star.t(), self.L_chol)  # shape (N, M)
        var = self.noise - (k_star * v.t()).sum(dim=1)
        var = var.clamp_min(1e-12)

        return mean * self.y_std + self.y_mean, torch.sqrt(var) * self.y_std

    NOISE = 1e-4
    PRIOR_VARIANCE = 1.0

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, num_states: int = None):
        """Fits a Bayesian linear regression on the finite observations."""
        y = train_y.reshape(-1).to(torch.double)
        mask = torch.isfinite(y)
        self.x = train_x[mask].long()
        y = y[mask]
        self.y_mean = y.mean() if y.numel() else torch.tensor(0.0, dtype=torch.double)
        std = y.std() if y.numel() > 1 else torch.tensor(1.0, dtype=torch.double)
        self.y_std = std if std > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std

        if num_states is None:
            num_states = int(self.x.max().item() + 1)
        self.num_states = num_states

        N, L = self.x.shape
        # One-hot design matrix of shape (N, L * num_states)
        X = F.one_hot(self.x, num_classes=self.num_states).to(torch.double).reshape(N, -1)
        self.d = X.shape[1]

        # Prior and likelihood hyperparameters
        sigma_n2 = self.NOISE
        sigma0_sq = self.PRIOR_VARIANCE

        # Posterior covariance inverse: A = X^T X + (sigma_n2/sigma0_sq) * I
        A = X.t() @ X + (sigma_n2 / sigma0_sq) * torch.eye(self.d, dtype=torch.double)
        # Cholesky factorization
        L_chol = torch.linalg.cholesky(A)

        # Posterior mean of weights: w_mean = A^-1 X^T y
        w_mean = torch.cholesky_solve((X.t() @ self.y.unsqueeze(-1)), L_chol).squeeze(-1)
        self.w_mean = w_mean
        self.L_chol = L_chol
        self.sigma_n2 = sigma_n2

    def forward(self, x: torch.Tensor):
        """Returns (mean, std) of predictive distribution at x."""
        M = x.shape[0]
        X_test = F.one_hot(x, num_classes=self.num_states).to(torch.double).reshape(M, -1)
        mean = X_test @ self.w_mean
        # Predictive variance: sigma_n2 * (1 + X_test A^-1 X_test^T)
        solve = torch.cholesky_solve(X_test.t(), self.L_chol)  # shape (d, M)
        var = self.sigma_n2 * (1.0 + (X_test * solve.t()).sum(-1))
        var = var.clamp_min(1e-12)
        return mean * self.y_std + self.y_mean, torch.sqrt(var) * self.y_std

# BOLoop Logic

class BayesianOptimizationLoop:
    """
    Main loop to fit surrogate, define acquisition function and optimize it.
    """

    N_SEEDS = 10           # mutate around the best few observations
    N_CANDIDATES = 8192    # mutants scored by the acquisition per step
    MAX_EDITS = 8          # substitutions per mutant: local, but able to leave a plateau
    CROSSOVER_FRACTION = 0.75
    UCB_BETA = 2.0
    N_STRUCTURE = 512      # free sample_initial draws used to learn the feasible structure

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
        """Fits and returns a surrogate on all finite observations."""
        return Surrogate(self.train_x, self.train_y, self.num_states)

    def get_acquisition(self, model: Surrogate):
        """Returns Expected Improvement acquisition function."""
        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            # best observed finite value
            best = torch.max(self.train_y[torch.isfinite(self.train_y)])
            # avoid division by zero
            std_nonzero = std.clone()
            std_nonzero[std_nonzero == 0] = 1e-12
            z = (mean - best) / std_nonzero
            # Normal CDF and PDF
            cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
            pdf = torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
            ei = (mean - best) * cdf + std * pdf
            ei[std == 0] = 0.0
            return ei
        return acq

    def _candidates(self) -> torch.Tensor:
        """Mutants of the best observed sequences that use only allowed transitions and are unseen."""
        y = self.train_y.reshape(-1).clone()
        y[~torch.isfinite(y)] = -math.inf
        k = min(self.N_SEEDS, int(torch.isfinite(y).sum()))
        if k == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)
        seeds = self.train_x[torch.topk(y, k).indices].long()

        n, L, v = self.N_CANDIDATES, self.seq_length, self.num_states
        cand = seeds[torch.randint(0, k, (n,), generator=self.gen)].clone()

        # Two-point crossover on a share of the candidates: splice a segment of
        # one good sequence into another. A rugged objective is often improved by
        # combining what two good sequences got right, which point edits reach
        # only by luck. Junctions are checked against the allowed transitions below.
        n_cross = int(n * self.CROSSOVER_FRACTION) if k > 1 else 0
        if n_cross:
            donors = seeds[torch.randint(0, k, (n_cross,), generator=self.gen)]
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

        # Add random feasible sequences from sample_initial to enlarge search space
        rand_init = self.eval_fn.sample_initial(64).long()
        rand_feasible = self.allowed[rand_init[:, :-1], rand_init[:, 1:]].all(-1)
        rand_init = rand_init[rand_feasible]
        if rand_init.numel() > 0:
            cand = torch.cat([cand, rand_init], dim=0)
            cand = torch.unique(cand, dim=0)

        if cand.numel() == 0:
            return cand
        seen = (cand.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
        return cand[~seen]

    def optimize_and_query(self, acq_function) -> bool:
        """Queries the candidate maximizing the acquisition; returns False if none were found."""
        cand = self._candidates()
        if cand.shape[0] == 0:
            return False
        with torch.no_grad():
            best = cand[acq_function(cand).argmax()].unsqueeze(0)
        y = self.eval_fn(best).reshape(-1, 1).to(torch.double)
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
