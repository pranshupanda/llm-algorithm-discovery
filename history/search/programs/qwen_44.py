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
    NOISE = 1e-4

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
        # Add a finer grid of length-scales for better fit on rugged landscapes
        fracs = self.LENGTHSCALE_FRACTIONS + (0.05, 0.2, 0.5, 2.0)
        for frac in sorted(set(fracs)):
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

    N_SEEDS = 8            # mutate around the best few observations
    N_CANDIDATES = 4096    # mutants scored by the acquisition per step
    MAX_EDITS = 4          # substitutions per mutant: local, but able to leave a plateau
    CROSSOVER_FRACTION = 0.6
    N_STRUCTURE = 512      # free sample_initial draws used to learn the feasible structure
    LOCAL_SEARCH_TOP_K = 4 # number of top candidates to refine with local search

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
        self.iteration_count = 0
        self.last_best_y = -float('inf')
        self.stagnation_counter = 0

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
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(self, model: Surrogate):
        """Returns UCB with adaptive beta: explores more when stagnating."""
        # Adaptive Beta: starts at 2.0, increases if stagnation detected
        beta = 2.0
        if self.stagnation_counter > 5:
            beta = 5.0
        if self.stagnation_counter > 15:
            beta = 10.0
            
        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            return mean + beta * std
        return acq

    def _candidates(self) -> torch.Tensor:
        """Generates candidates via mutation, crossover, and local search refinement."""
        y = self.train_y.reshape(-1).clone()
        y[~torch.isfinite(y)] = -math.inf
        k = min(self.N_SEEDS, int(torch.isfinite(y).sum()))
        if k == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)
        seeds = self.train_x[torch.topk(y, k).indices].long()

        n, L, v = self.N_CANDIDATES, self.seq_length, self.num_states
        cand_list = []

        # 1. Random Mutations and Crossover from Seeds
        cand = seeds[torch.randint(0, k, (n,), generator=self.gen)].clone()

        # Two-point crossover
        n_cross = int(n * self.CROSSOVER_FRACTION) if k > 1 else 0
        if n_cross:
            donors = seeds[torch.randint(0, k, (n_cross,), generator=self.gen)]
            cuts = torch.sort(torch.randint(0, L + 1, (n_cross, 2), generator=self.gen), dim=1).values
            idx = torch.arange(L).unsqueeze(0)
            seg = (idx >= cuts[:, :1]) & (idx < cuts[:, 1:])
            cand[:n_cross] = torch.where(seg, donors, cand[:n_cross])

        # Point edits
        n_edits = torch.randint(1, self.MAX_EDITS + 1, (n,), generator=self.gen)
        n_edits[:n_cross] = 0
        for e in range(self.MAX_EDITS):
            rows = torch.nonzero(n_edits > e).squeeze(-1)
            if rows.numel() == 0: continue
            pos = torch.randint(0, L, (rows.numel(),), generator=self.gen)
            tok = torch.randint(0, v, (rows.numel(),), generator=self.gen)
            cand[rows, pos] = tok

        # Filter by allowed transitions
        feasible = self.allowed[cand[:, :-1], cand[:, 1:]].all(-1)
        cand = torch.unique(cand[feasible], dim=0)
        if cand.numel() > 0:
            cand_list.append(cand)

        # 2. Local Search Refinement
        # Take the top few from the current candidate pool (or seeds if pool empty)
        # and try all allowed single-token mutations. This is a greedy step in the acquisition landscape.
        if k > 0:
            # Use seeds for local search base if candidates are few
            base_for_ls = cand if cand.shape[0] > 0 else seeds
            
            # Limit LS to top LS_TOP_K sequences to save compute
            ls_top_k = min(self.LOCAL_SEARCH_TOP_K, base_for_ls.shape[0])
            if ls_top_k > 0:
                ls_seeds = base_for_ls[:ls_top_k]
                ls_cands = []
                for s in ls_seeds:
                    for pos in range(L):
                        for tok in range(v):
                            if s[pos] == tok: continue
                            new_s = s.clone()
                            new_s[pos] = tok
                            # Check feasibility of new sequence
                            # Only need to check transitions involving pos
                            # (pos-1, pos) and (pos, pos+1)
                            ok = True
                            if pos > 0:
                                if not self.allowed[new_s[pos-1], new_s[pos]]: ok = False
                            if ok and pos < L - 1:
                                if not self.allowed[new_s[pos], new_s[pos+1]]: ok = False
                            if ok:
                                ls_cands.append(new_s)
                if ls_cands:
                    cand_list.append(torch.stack(ls_cands))

        # 3. Random Restarts from sample_initial if stagnating
        if self.stagnation_counter > 10:
            extra = self.eval_fn.sample_initial(64)
            cand_list.append(extra.long())

        if not cand_list:
            return torch.empty(0, self.seq_length, dtype=torch.long)
            
        all_cand = torch.cat(cand_list, dim=0)
        all_cand = torch.unique(all_cand, dim=0)
        
        # Remove already seen
        if self.train_x is not None and self.train_x.shape[0] > 0:
            seen = (all_cand.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
            all_cand = all_cand[~seen]
            
        return all_cand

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
        
        # Initialize last_best_y with current best
        y_curr = self.train_y.reshape(-1)
        y_curr = y_curr[torch.isfinite(y_curr)]
        self.last_best_y = float(y_curr.max()) if y_curr.numel() else -float('inf')

        for i in range(iterations):
            self.iteration_count = i
            model = self.fit_surrogate()
            acq_func = self.get_acquisition(model)
            
            success = self.optimize_and_query(acq_func)
            
            if not success:
                # If no candidates, break or try random
                break
            
            # Update stagnation counter
            y_curr = self.train_y.reshape(-1)
            y_curr = y_curr[torch.isfinite(y_curr)]
            current_best = float(y_curr.max()) if y_curr.numel() else -float('inf')
            
            if current_best > self.last_best_y + 1e-6:
                self.last_best_y = current_best
                self.stagnation_counter = 0
            else:
                self.stagnation_counter += 1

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
