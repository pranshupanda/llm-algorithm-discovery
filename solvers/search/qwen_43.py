import math
import torch

# Surrogate Model Logic

class Surrogate:
    """
    Exact GP over sequences with an exponential Hamming-distance kernel.
    Optimized for speed with vectorized Hamming distance and fewer length-scale candidates.
    """

    # Reduced set of length-scales for speed.
    LENGTHSCALE_FRACTIONS = (0.05, 0.2, 0.5)
    NOISE = 1e-4

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor):
        """Fits the GP on the finite observations in (train_x, train_y)."""
        y = train_y.reshape(-1).to(torch.double)
        mask = torch.isfinite(y)
        self.x = train_x[mask].long()
        y = y[mask]
        
        n = y.numel()
        if n == 0:
            self.y_mean = torch.tensor(0.0, dtype=torch.double)
            self.y_std = torch.tensor(1.0, dtype=torch.double)
            self.y = torch.tensor([], dtype=torch.double)
            self.ell = 1.0
            self.chol = None
            self.alpha = None
            return

        self.y_mean = y.mean()
        std = y.std() if n > 1 else torch.tensor(1.0, dtype=torch.double)
        self.y_std = std if std > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std

        L = train_x.shape[1]
        dist = self._hamming(self.x, self.x)
        best = None
        
        for frac in self.LENGTHSCALE_FRACTIONS:
            ell = max(frac * L, 1.0)
            K = torch.exp(-dist / ell)
            fit = self._factor(K)
            if fit is None:
                continue
            chol, alpha = fit
            # log marginal likelihood
            lml = -0.5 * (self.y @ alpha) - torch.log(torch.diagonal(chol)).sum()
            if best is None or lml > best[0]:
                best = (lml, ell, chol, alpha)
                
        if best is None:
            self.ell, self.chol, self.alpha = max(0.1 * L, 1.0), None, None
        else:
            _, self.ell, self.chol, self.alpha = best

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Pairwise Hamming distances, (Na, Nb) double."""
        # Efficient computation: (a != b).sum(-1)
        return (a.unsqueeze(1) != b.unsqueeze(0)).sum(-1).to(torch.double)

    def _factor(self, K: torch.Tensor):
        """Cholesky of K + noise with escalating jitter; returns (chol, alpha) or None."""
        n = K.shape[0]
        if n == 0:
            return None
        eye = torch.eye(n, dtype=torch.double)
        for jitter in (self.NOISE, 1e-3, 1e-2, 1e-1):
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
        if m == 0:
            return torch.empty(0, dtype=torch.double), torch.empty(0, dtype=torch.double)
            
        if self.chol is None or self.x.shape[0] == 0:
            mean = torch.full((m,), float(self.y_mean), dtype=torch.double)
            return mean, torch.full((m,), float(self.y_std), dtype=torch.double)
            
        x = x.long()
        k_star = torch.exp(-self._hamming(x, self.x) / self.ell)  # (M, N)
        mean = k_star @ self.alpha
        # Solve K v = k_star^T  => v shape (N, M)
        try:
            v = torch.cholesky_solve(k_star.t(), self.chol)
            var = (1.0 - (k_star * v.t()).sum(-1)).clamp_min(1e-12)
        except Exception:
            var = torch.full((m,), 1.0, dtype=torch.double)
            
        return mean * self.y_std + self.y_mean, var.sqrt() * self.y_std

# BOLoop Logic

class BayesianOptimizationLoop:
    """
    Main loop to fit surrogate, define acquisition function and optimize it.
    """

    N_SEEDS = 8            # More seeds for diversity
    N_CANDIDATES = 1024    # Reduced for speed, balanced with better generation
    BASE_MAX_EDITS = 3     # Starting edit distance
    CROSSOVER_FRACTION = 0.4
    N_STRUCTURE = 128      # Reduced structure learning cost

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
        self.gen = torch.Generator().manual_seed(42)  # Local RNG
        self.iteration_count = 0
        self.stagnation_counter = 0
        self.current_max_edits = self.BASE_MAX_EDITS
        self.allowed = None

    def initialize_dataset(self, n_points: int) -> None:
        """Draws and evaluates n_points feasible sequences; only used if no data was provided."""
        self.train_x = self.eval_fn.sample_initial(n_points)
        self.train_y = self.eval_fn(self.train_x)

    def _learn_allowed_transitions(self) -> None:
        """Builds a (v, v) mask of token pairs seen adjacent in known-feasible sequences."""
        x_init = self.eval_fn.sample_initial(self.N_STRUCTURE)
        finite = torch.isfinite(self.train_y.reshape(-1))
        x_finite = self.train_x[finite] if finite.any() else torch.empty(0, self.seq_length, dtype=torch.long)
        x = torch.cat([x_init, x_finite]).long()
        
        allowed = torch.zeros(self.num_states, self.num_states, dtype=torch.bool)
        if x.shape[0] > 1:
            allowed[x[:, :-1].reshape(-1), x[:, 1:].reshape(-1)] = True
        self.allowed = allowed

    def fit_surrogate(self) -> Surrogate:
        """Fits and returns a GP on all finite observations."""
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(self, model: Surrogate):
        """Returns UCB with adaptive beta."""
        # Adaptive Beta: High exploration early, decay later. Boost on stagnation.
        if self.iteration_count < 20:
            beta = 6.0
        elif self.iteration_count < 50:
            beta = 4.0
        else:
            beta = 2.0
            
        if self.stagnation_counter > 5:
            beta += 3.0

        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            return mean + beta * std
        return acq

    def _candidates(self) -> torch.Tensor:
        """Generates candidates via mutation and crossover of best seeds, constrained by allowed transitions."""
        y = self.train_y.reshape(-1).clone()
        y[~torch.isfinite(y)] = -math.inf
        k = min(self.N_SEEDS, int(torch.isfinite(y).sum()))
        
        if k == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)
            
        # Select seeds: Top K by value
        indices = torch.topk(y, k).indices
        seeds = self.train_x[indices].long()
        
        n, L, v = self.N_CANDIDATES, self.seq_length, self.num_states
        cand = seeds[torch.randint(0, k, (n,), generator=self.gen)].clone()

        # Crossover
        n_cross = int(n * self.CROSSOVER_FRACTION) if k > 1 else 0
        if n_cross > 0:
            donors = seeds[torch.randint(0, k, (n_cross,), generator=self.gen)]
            # Single point crossover for simplicity and speed
            cut_points = torch.randint(1, L, (n_cross,), generator=self.gen)
            for i in range(n_cross):
                cp = cut_points[i]
                cand[i, cp:] = donors[i, cp:]

        # Mutation
        # Apply mutations to all, but crossovers get fewer mutations usually
        max_edits = self.current_max_edits
        n_edits = torch.randint(1, max_edits + 1, (n,), generator=self.gen)
        # Reduce mutations for crossover candidates slightly to preserve structure
        n_edits[:n_cross] = (n_edits[:n_cross] * 0.5).long().clamp_min(1)
        
        for e in range(max_edits):
            rows = torch.nonzero(n_edits > e).squeeze(-1)
            if rows.numel() == 0:
                break
            pos = torch.randint(0, L, (rows.numel(),), generator=self.gen)
            tok = torch.randint(0, v, (rows.numel(),), generator=self.gen)
            cand[rows, pos] = tok

        # Filter by allowed transitions
        if self.allowed is not None and self.allowed.sum() > 0:
            # Check all adjacent pairs
            valid_pairs = self.allowed[cand[:, :-1], cand[:, 1:]]
            feasible = valid_pairs.all(-1)
            cand = cand[feasible]
            
        if cand.numel() == 0:
            # Fallback: if no candidates passed filter, take random mutations without filter
            # This ensures we always query something, though likely infeasible
            cand = seeds[torch.randint(0, k, (min(10, n),), generator=self.gen)].clone()
            for i in range(cand.shape[0]):
                pos = torch.randint(0, L, (1,), generator=self.gen)
                tok = torch.randint(0, v, (1,), generator=self.gen)
                cand[i, pos] = tok

        # Remove duplicates and seen points
        cand = torch.unique(cand, dim=0)
        if cand.numel() > 0 and self.train_x is not None:
            # Check against all train_x
            # Efficient check: (cand.unsqueeze(1) == train_x.unsqueeze(0)).all(-1).any(-1)
            # Might be slow for large N, but N is small here
            seen = (cand.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
            cand = cand[~seen]
            
        return cand

    def optimize_and_query(self, acq_function) -> bool:
        """Queries the candidate maximizing the acquisition; returns False if none were found."""
        cand = self._candidates()
        if cand.shape[0] == 0:
            return False
        
        with torch.no_grad():
            scores = acq_function(cand)
            
            # Local Refinement: Hill-climb on the acquisition function
            # Take the best few candidates and try to improve them by single-token mutations
            k_refine = min(10, cand.shape[0])
            top_indices = torch.topk(scores, k_refine).indices
            refined_cands = []
            refined_scores = []
            
            for idx in top_indices:
                current_x = cand[idx].unsqueeze(0) # (1, L)
                current_score = scores[idx]
                
                # Generate neighbors: change 1 position to 1 random other token
                n_neighbors = 64
                L = current_x.shape[1]
                v = self.num_states
                
                # Create n_neighbors copies
                neigh = current_x.expand(n_neighbors, L).clone()
                
                # Mutate random positions
                pos = torch.randint(0, L, (n_neighbors,), generator=self.gen)
                tok = torch.randint(0, v, (n_neighbors,), generator=self.gen)
                
                # Apply mutations
                neigh[torch.arange(n_neighbors), pos] = tok
                
                # Check feasibility if allowed mask exists
                if self.allowed is not None and self.allowed.sum() > 0:
                    valid_pairs = self.allowed[neigh[:, :-1], neigh[:, 1:]]
                    feasible = valid_pairs.all(-1)
                    neigh = neigh[feasible]
                    
                if neigh.shape[0] > 0:
                    # Filter out seen
                    # Use a set of tuples for faster lookup? Or tensor comparison.
                    # Tensor comparison might be slow if train_x is large.
                    # Let's use a simple tensor check for now.
                    seen = (neigh.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
                    neigh = neigh[~seen]
                    
                if neigh.shape[0] > 0:
                    neigh_scores = acq_function(neigh)
                    best_neigh_idx = neigh_scores.argmax()
                    if neigh_scores[best_neigh_idx] > current_score:
                        refined_cands.append(neigh[best_neigh_idx].unsqueeze(0))
                        refined_scores.append(neigh_scores[best_neigh_idx])
                        continue
                
                refined_cands.append(current_x)
                refined_scores.append(current_score)
            
            if not refined_cands:
                best_idx = scores.argmax()
                best = cand[best_idx].unsqueeze(0)
            else:
                refined_cands = torch.cat(refined_cands, dim=0)
                refined_scores = torch.tensor(refined_scores, dtype=torch.double)
                best_idx = refined_scores.argmax()
                best = refined_cands[best_idx].unsqueeze(0)
            
        y = self.eval_fn(best).reshape(-1, 1).to(torch.double)
        self.train_x = torch.cat([self.train_x, best])
        self.train_y = torch.cat([self.train_y.reshape(-1, 1).to(torch.double), y])
        return True

    def run(self, iterations: int) -> float:
        """Spends `iterations` queries, one per step, and returns the best finite score observed."""
        if self.train_x is None:
            self.initialize_dataset(10)
        self._learn_allowed_transitions()
        
        for i in range(iterations):
            self.iteration_count = i
            model = self.fit_surrogate()
            
            # Track best before query
            finite_mask = torch.isfinite(self.train_y.reshape(-1))
            prev_best_y = self.train_y.reshape(-1)[finite_mask].max() if finite_mask.any() else -math.inf
            
            if not self.optimize_and_query(self.get_acquisition(model)):
                # If no candidates, break or try random? 
                # For safety, break to avoid infinite loop if generation fails consistently
                break
                
            finite_mask = torch.isfinite(self.train_y.reshape(-1))
            curr_best_y = self.train_y.reshape(-1)[finite_mask].max() if finite_mask.any() else -math.inf
            
            if curr_best_y <= prev_best_y + 1e-6:
                self.stagnation_counter += 1
            else:
                self.stagnation_counter = 0
                self.current_max_edits = self.BASE_MAX_EDITS # Reset on improvement
                
            # Adaptive Trust Region: Expand if stuck
            if self.stagnation_counter > 8:
                self.current_max_edits = min(self.seq_length, self.current_max_edits + 1)
                self.stagnation_counter = 0 # Reset to give new radius time to work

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
