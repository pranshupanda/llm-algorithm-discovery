import math
import torch
import torch.nn.functional as F

# Surrogate Model Logic

class Surrogate:
    """
    Exact GP over sequences with an exponential Hamming-distance kernel.
    """

    # Expanded length-scale grid for better fit on rugged landscapes
    LENGTHSCALE_FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
    NOISE = 1e-4

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor):
        """Fits the GP on the finite observations in (train_x, train_y)."""
        y = train_y.reshape(-1).to(torch.double)
        mask = torch.isfinite(y)
        self.x = train_x[mask].long()
        y = y[mask]
        
        if y.numel() == 0:
            self.y_mean = torch.tensor(0.0, dtype=torch.double)
            self.y_std = torch.tensor(1.0, dtype=torch.double)
            self.y = torch.empty(0, dtype=torch.double)
            self.ell = 1.0
            self.chol = None
            self.alpha = None
            return

        self.y_mean = y.mean()
        std = y.std() if y.numel() > 1 else torch.tensor(1.0, dtype=torch.double)
        self.y_std = std if std > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std

        L = train_x.shape[1]
        dist = self._hamming(self.x, self.x)
        
        best_lml = -float('inf')
        best_ell = max(0.1 * L, 1.0)
        best_chol = None
        best_alpha = None
        
        for frac in self.LENGTHSCALE_FRACTIONS:
            ell = max(frac * L, 1.0)
            K = torch.exp(-dist / ell)
            fit = self._factor(K)
            if fit is None:
                continue
            chol, alpha = fit
            # Log marginal likelihood
            # -0.5 y^T alpha - sum(log(diag(chol))) - 0.5 * N * log(2pi)
            # We ignore constants for argmax
            lml = -0.5 * (self.y @ alpha) - torch.log(torch.diagonal(chol)).sum()
            
            if lml > best_lml:
                best_lml = lml
                best_ell = ell
                best_chol = chol
                best_alpha = alpha
                
        self.ell = best_ell
        self.chol = best_chol
        self.alpha = best_alpha

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Pairwise Hamming distances, (Na, Nb) double."""
        # Efficient pairwise hamming using broadcasting
        return (a.unsqueeze(1) != b.unsqueeze(0)).sum(-1).to(torch.double)

    def _factor(self, K: torch.Tensor):
        """Cholesky of K + noise with escalating jitter; returns (chol, alpha) or None."""
        n = K.shape[0]
        if n == 0:
            return None
        eye = torch.eye(n, dtype=torch.double)
        for jitter in (self.NOISE, 1e-3, 1e-2, 1e-1, 1e-0):
            try:
                chol, info = torch.linalg.cholesky_ex(K + jitter * eye)
                if int(info) == 0:
                    alpha = torch.cholesky_solve(self.y.unsqueeze(-1), chol).squeeze(-1)
                    return chol, alpha
            except Exception:
                continue
        return None

    def forward(self, x: torch.Tensor):
        """Returns (mean, std) of the predictive distribution at x, each shape (M,), in y units."""
        m = x.shape[0]
        if self.chol is None or self.x.shape[0] == 0:
            mean = torch.full((m,), float(self.y_mean), dtype=torch.double)
            std = torch.full((m,), float(self.y_std), dtype=torch.double)
            return mean, std
            
        x = x.long()
        k_star = torch.exp(-self._hamming(x, self.x) / self.ell)  # (M, N)
        mean = k_star @ self.alpha
        # Solve K^-1 k_star for variance
        v = torch.cholesky_solve(k_star.t(), self.chol)           # (N, M)
        var = (1.0 - (k_star * v.t()).sum(-1)).clamp_min(1e-12)   # Prior var is 1
        std = var.sqrt()
        
        mean = mean * self.y_std + self.y_mean
        std = std * self.y_std
        return mean, std

# BOLoop Logic

class BayesianOptimizationLoop:
    """
    Main loop to fit surrogate, define acquisition function and optimize it.
    """

    N_SEEDS = 10           # Increased seeds for diversity
    N_CANDIDATES = 4096    # More candidates for better coverage
    MAX_EDITS = 4          # Allow slightly larger jumps
    CROSSOVER_FRACTION = 0.4
    N_STRUCTURE = 512      # More structure data
    UCB_BETA_START = 3.0
    UCB_BETA_END = 0.5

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
        self.gen = torch.Generator().manual_seed(42)
        self.iter_count = 0
        self.best_score_history = []

    def initialize_dataset(self, n_points: int) -> None:
        """Draws and evaluates n_points feasible sequences; only used if no data was provided."""
        self.train_x = self.eval_fn.sample_initial(n_points)
        self.train_y = self.eval_fn(self.train_x)

    def _learn_allowed_transitions(self) -> None:
        """Builds a (v, v) mask of token pairs seen adjacent in known-feasible sequences."""
        # Use all known feasible points plus a large batch of initial samples
        x_init = self.eval_fn.sample_initial(self.N_STRUCTURE)
        finite = torch.isfinite(self.train_y.reshape(-1))
        x_known = self.train_x[finite]
        
        # Concatenate
        if x_known.numel() > 0:
            x_all = torch.cat([x_init, x_known]).long()
        else:
            x_all = x_init.long()
            
        allowed = torch.zeros(self.num_states, self.num_states, dtype=torch.bool)
        if x_all.shape[0] > 0 and self.seq_length > 1:
            allowed[x_all[:, :-1].reshape(-1), x_all[:, 1:].reshape(-1)] = True
            
        # Also allow self-transitions if observed? 
        # The problem says "arbitrary edit to feasible can make it infeasible".
        # We assume if a pair was seen, it's safe.
        # If we have very sparse data, we might need to relax this.
        # For now, strict adherence to observed transitions.
        self.allowed = allowed

    def fit_surrogate(self) -> Surrogate:
        """Fits and returns a GP on all finite observations."""
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(self, model: Surrogate):
        """Returns a Thompson Sampling acquisition function."""
        # We generate samples from the posterior and pick the max.
        # To be efficient, we evaluate the acquisition on the batch of candidates.
        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            # Sample from N(mean, std^2)
            # std is already in y units
            noise = torch.randn_like(mean, dtype=torch.double, generator=self.gen)
            samples = mean + std * noise
            return samples
        return acq

    def _repair_candidate(self, cand: torch.Tensor) -> torch.Tensor:
        """Attempts to fix infeasible candidates by reverting violating transitions."""
        # This is a simplified repair: check transitions, if invalid, keep original from seed?
        # Hard to do vectorized efficiently without losing the mutation benefit.
        # Instead, we rely on high N_CANDIDATES to find valid ones.
        return cand

    def _get_token_stats(self) -> torch.Tensor:
        """Computes frequency of tokens at each position from feasible data."""
        finite = torch.isfinite(self.train_y.reshape(-1))
        x_feas = self.train_x[finite].long()
        if x_feas.shape[0] == 0:
            return torch.ones(self.seq_length, self.num_states, dtype=torch.double)
        
        # Count occurrences
        counts = torch.zeros(self.seq_length, self.num_states, dtype=torch.double)
        for pos in range(self.seq_length):
            for tok in range(self.num_states):
                counts[pos, tok] = (x_feas[:, pos] == tok).sum().to(torch.double)
        
        # Add smoothing to avoid zero probabilities
        counts += 1.0
        return counts

    def _candidates(self) -> torch.Tensor:
        """Generates a diverse set of feasible candidates using mutation, crossover, and local search."""
        y = self.train_y.reshape(-1).clone()
        y[~torch.isfinite(y)] = -math.inf
        
        finite_mask = torch.isfinite(y)
        n_finite = int(finite_mask.sum())
        
        if n_finite == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)

        # 1. Get top K seeds
        k = min(self.N_SEEDS, n_finite)
        top_indices = torch.topk(y, k).indices
        seeds = self.train_x[top_indices].long()
        
        # 2. Get random feasible seeds for diversity
        all_feasible_x = self.train_x[finite_mask]
        n_random_seeds = min(10, n_finite)
        random_indices = torch.randperm(n_finite, generator=self.gen)[:n_random_seeds]
        random_seeds = all_feasible_x[random_indices].long()
        
        # Combine seeds
        all_seeds = torch.cat([seeds, random_seeds], dim=0)
        n_seeds = all_seeds.shape[0]

        n, L, v = self.N_CANDIDATES, self.seq_length, self.num_states
        
        # Initialize candidates from seeds
        cand = all_seeds[torch.randint(0, n_seeds, (n,), generator=self.gen)].clone()

        # 3. Crossover
        n_cross = int(n * self.CROSSOVER_FRACTION)
        if n_cross > 0 and n_seeds > 1:
            donors = all_seeds[torch.randint(0, n_seeds, (n_cross,), generator=self.gen)]
            # Two-point crossover
            cuts = torch.sort(torch.randint(0, L + 1, (n_cross, 2), generator=self.gen), dim=1).values
            idx = torch.arange(L).unsqueeze(0)
            seg = (idx >= cuts[:, :1]) & (idx < cuts[:, 1:])
            cand[:n_cross] = torch.where(seg, donors, cand[:n_cross])

        # 4. Mutation with Bias
        # Use token statistics to bias mutations towards frequent tokens
        token_stats = self._get_token_stats() # (L, v)
        token_probs = token_stats / token_stats.sum(dim=1, keepdim=True)
        
        # Number of edits per candidate
        n_edits = torch.randint(1, self.MAX_EDITS + 1, (n,), generator=self.gen)
        
        for e in range(self.MAX_EDITS):
            rows = torch.nonzero(n_edits > e).squeeze(-1)
            if rows.numel() == 0:
                continue
            
            # Select positions to mutate
            pos = torch.randint(0, L, (rows.numel(),), generator=self.gen)
            
            # Sample tokens based on position-specific probabilities
            # We need to sample from categorical distribution for each row
            # torch.multinomial expects probabilities for each category
            probs_batch = token_probs[pos] # (rows.numel(), v)
            
            # Add small epsilon to ensure no zeros
            probs_batch = probs_batch + 1e-6
            probs_batch = probs_batch / probs_batch.sum(dim=1, keepdim=True)
            
            tok = torch.multinomial(probs_batch, num_samples=1, generator=self.gen).squeeze(-1)
            
            cand[rows, pos] = tok

        # 5. Filter by allowed transitions
        if L > 1:
            trans_valid = self.allowed[cand[:, :-1], cand[:, 1:]].all(-1)
        else:
            trans_valid = torch.ones(n, dtype=torch.bool)
            
        cand = cand[trans_valid]
        
        # 6. Deduplicate and remove seen
        if cand.numel() == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)
            
        cand = torch.unique(cand, dim=0)
        
        # Remove already queried
        # Efficient deduplication against train_x
        if self.train_x.shape[0] > 0:
            # Concatenate for unique operation? No, we want to remove existing.
            # Using broadcasting for exact match check is O(N*M*L) which might be slow if N is large.
            # train_x is small (<=110), cand is small (<=4096). 110*4096*128 ~ 57M ops, acceptable.
            seen_mask = (cand.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
            cand = cand[~seen_mask]
        
        return cand

    def optimize_and_query(self, acq_function) -> bool:
        """Queries the candidate maximizing the acquisition; returns False if none were found."""
        cand = self._candidates()
        if cand.shape[0] == 0:
            return False
            
        with torch.no_grad():
            acq_vals = acq_function(cand)
            best_idx = acq_vals.argmax()
            best = cand[best_idx].unsqueeze(0)
            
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
            self.iter_count += 1
            model = self.fit_surrogate()
            acq = self.get_acquisition(model)
            if not self.optimize_and_query(acq):
                # If no candidates found, try generating purely random feasible points
                # Fallback: sample initial and filter
                rand_x = self.eval_fn.sample_initial(100)
                # Filter seen
                seen = (rand_x.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
                rand_x = rand_x[~seen]
                if rand_x.shape[0] > 0:
                    # Pick one randomly
                    idx = torch.randint(0, rand_x.shape[0], (1,), generator=self.gen)
                    best = rand_x[idx]
                    y = self.eval_fn(best).reshape(-1, 1).to(torch.double)
                    self.train_x = torch.cat([self.train_x, best])
                    self.train_y = torch.cat([self.train_y.reshape(-1, 1).to(torch.double), y])
                else:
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
