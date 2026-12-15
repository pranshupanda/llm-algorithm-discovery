import math
import torch

class Surrogate:
    """
    Bayesian Linear Regression on One-Hot features.
    
    One-hot encoding of the sequence positions provides a linear model that
    captures per-position token preferences. While it lacks explicit pairwise
    interactions, it is robust, fast, and provides calibrated uncertainty
    via the posterior covariance, which is crucial for exploration in
    sparse/discrete spaces.
    """
    
    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor):
        """Fits BLM on one-hot features."""
        self.seq_length = train_x.shape[1]
        self.num_states = int(train_x.max().item()) + 1
        
        y = train_y.reshape(-1).to(torch.double)
        mask = torch.isfinite(y)
        self.x_raw = train_x[mask].long()
        y = y[mask]
        
        # Standardize y
        self.y_mean = y.mean() if y.numel() else torch.tensor(0.0, dtype=torch.double)
        std = y.std() if y.numel() > 1 else torch.tensor(1.0, dtype=torch.double)
        self.y_std = std if std > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std
        
        # Construct one-hot features: (N, L * V)
        # Use sparse-like construction for memory efficiency if needed, but dense is fine for L<=128, V small
        self.X = self._one_hot(self.x_raw)
        
        N, D = self.X.shape
        if N == 0:
            self.w = torch.zeros(D, dtype=torch.double)
            self.Sigma = torch.eye(D, dtype=torch.double)
            return
            
        # Bayesian Linear Regression with Gaussian Prior N(0, alpha^-1 I)
        # Likelihood variance beta = 1.0 (since y is standardized)
        # Posterior Sigma = (alpha I + beta X^T X)^-1
        # Posterior Mean = beta Sigma X^T y
        
        alpha = 1.0  # Prior precision
        beta = 1.0   # Noise precision
        
        XtX = self.X.t() @ self.X
        Xty = self.X.t() @ self.y
        
        A = alpha * torch.eye(D, dtype=torch.double) + beta * XtX
        
        # Solve for Sigma = A^-1 and w = beta * Sigma * Xty
        try:
            L_chol = torch.linalg.cholesky(A)
            # Sigma = L^-T L^-1
            # w = beta * Sigma * Xty
            # Instead of computing full Sigma, we can compute predictions more efficiently,
            # but for acquisition we need variance. Let's compute Sigma explicitly if D is small.
            # D = L * V. If L=128, V=10, D=1280. 1280x1280 matrix is ~13MB. Manageable.
            self.Sigma = torch.cholesky_inverse(L_chol)
            self.w = beta * (self.Sigma @ Xty)
        except Exception:
            # Fallback to ridge regression if Cholesky fails
            self.w = torch.linalg.lstsq(A, Xty).solution
            self.Sigma = torch.linalg.inv(A + 1e-3 * torch.eye(D, dtype=torch.double))

    def _one_hot(self, x: torch.Tensor) -> torch.Tensor:
        """Converts (N, L) long tensor to (N, L*V) double one-hot tensor."""
        N, L = x.shape
        V = self.num_states
        # Create index for scatter
        # x is (N, L). We want one-hot for each position.
        # Result: (N, L, V) -> reshape to (N, L*V)
        oh = torch.zeros(N, L, V, dtype=torch.double)
        oh.scatter_(2, x.unsqueeze(-1), 1.0)
        return oh.view(N, L * V)

    def forward(self, x: torch.Tensor):
        """Returns (mean, std) of predictive distribution."""
        x = x.long()
        X_star = self._one_hot(x)
        
        # Mean = X_star @ w
        mean = X_star @ self.w
        
        # Variance = diag(X_star @ Sigma @ X_star^T)
        # Efficient computation: sum((X_star @ Sigma) * X_star, dim=1)
        # Note: Sigma is (D, D), X_star is (M, D)
        # X_star @ Sigma is (M, D)
        var = ((X_star @ self.Sigma) * X_star).sum(dim=1)
        var = var.clamp_min(1e-12)
        
        return mean * self.y_std + self.y_mean, var.sqrt() * self.y_std

# BOLoop Logic

class BayesianOptimizationLoop:
    """
    Main loop to fit surrogate, define acquisition function and optimize it.
    """

    N_SEEDS = 5            # mutate around the best few observations
    N_CANDIDATES = 2048    # mutants scored by the acquisition per step
    MAX_EDITS = 3          # substitutions per mutant: local, but able to leave a plateau
    CROSSOVER_FRACTION = 0.5
    INITIAL_BETA = 5.0     # Start with high exploration
    FINAL_BETA = 0.5       # End with high exploitation
    N_STRUCTURE = 256      # free sample_initial draws used to learn the feasible structure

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
        self.allowed = None # Dynamic transition mask
        self.iteration = 0

    def initialize_dataset(self, n_points: int) -> None:
        """Draws and evaluates n_points feasible sequences; only used if no data was provided."""
        self.train_x = self.eval_fn.sample_initial(n_points)
        self.train_y = self.eval_fn(self.train_x)

    def _update_allowed_transitions(self) -> None:
        """Updates the (v, v) mask of token pairs seen adjacent in known-feasible sequences.

        Dynamic update: As we find new feasible sequences, we add their transitions
        to the allowed set. This allows the search to expand into the feasible
        manifold gradually without starting from a purely random or overly restricted
        initial set.
        """
        if self.allowed is None:
            self.allowed = torch.zeros(self.num_states, self.num_states, dtype=torch.bool)
        
        # Add transitions from initial free samples if not already done (first call)
        if not hasattr(self, '_init_samples_added'):
            x_init = self.eval_fn.sample_initial(self.N_STRUCTURE)
            self.allowed[x_init[:, :-1].reshape(-1), x_init[:, 1:].reshape(-1)] = True
            self._init_samples_added = True

        # Add transitions from all currently known feasible sequences
        finite = torch.isfinite(self.train_y.reshape(-1))
        if finite.any():
            x_feasible = self.train_x[finite].long()
            self.allowed[x_feasible[:, :-1].reshape(-1), x_feasible[:, 1:].reshape(-1)] = True

    def fit_surrogate(self) -> Surrogate:
        """Fits and returns a GP on all finite observations."""
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(self, model: Surrogate):
        """Returns UCB with adaptive beta: mean + beta * std."""
        # Adaptive beta: keep exploration high if we haven't improved recently
        # Or simply use a robust schedule.
        # Let's use a schedule that decays but has a floor.
        progress = min(1.0, self.iteration / 100.0)
        # Non-linear decay to keep exploration longer
        beta = self.INITIAL_BETA * (1.0 - progress)**2 + self.FINAL_BETA
        
        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            return mean + beta * std
        return acq

    def _candidates(self) -> torch.Tensor:
        """Generates candidates via mutation, crossover, and repair."""
        y = self.train_y.reshape(-1).clone()
        y[~torch.isfinite(y)] = -math.inf
        k = min(self.N_SEEDS, int(torch.isfinite(y).sum()))
        if k == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)
        
        # Get top k feasible seeds
        top_indices = torch.topk(y, k).indices
        seeds = self.train_x[top_indices].long()

        n, L, v = self.N_CANDIDATES, self.seq_length, self.num_states
        
        # Initialize candidates with mutations of seeds
        cand = seeds[torch.randint(0, k, (n,), generator=self.gen)].clone()

        # 1. Crossover: Splice segments from different good sequences
        n_cross = int(n * self.CROSSOVER_FRACTION) if k > 1 else 0
        if n_cross > 0:
            # Select two parents for each crossover candidate
            parents1 = seeds[torch.randint(0, k, (n_cross,), generator=self.gen)]
            parents2 = seeds[torch.randint(0, k, (n_cross,), generator=self.gen)]
            # Single point crossover
            cut = torch.randint(1, L, (n_cross, 1), generator=self.gen)
            mask = torch.arange(L, device=self.gen.device).unsqueeze(0) < cut
            # Child = part of parent1 + part of parent2
            child = torch.where(mask, parents1, parents2)
            cand[:n_cross] = child

        # 2. Point Edits: Random substitutions
        # Apply edits to all candidates (including crossover children) to diversify
        n_edits = torch.randint(1, self.MAX_EDITS + 1, (n,), generator=self.gen)
        
        for e in range(self.MAX_EDITS):
            rows = torch.nonzero(n_edits > e).squeeze(-1)
            if rows.numel() == 0:
                continue
            pos = torch.randint(0, L, (rows.numel(),), generator=self.gen)
            tok = torch.randint(0, v, (rows.numel(),), generator=self.gen)
            cand[rows, pos] = tok

        # 3. Feasibility Repair and Filter
        if self.allowed is not None and self.allowed.any():
            # Repair: If a transition is invalid, try to fix it by changing the second token
            # to one that is allowed to follow the first.
            # This is a greedy repair step.
            for pos in range(L - 1):
                # Check transitions at pos
                # cand[:, pos] is prev, cand[:, pos+1] is curr
                prev_tok = cand[:, pos]
                curr_tok = cand[:, pos+1]
                
                # Check if transition is allowed
                valid = self.allowed[prev_tok, curr_tok]
                
                if not valid.all():
                    # For invalid transitions, pick a random valid next token
                    invalid_idx = torch.nonzero(~valid).squeeze(-1)
                    if invalid_idx.numel() > 0:
                        # For each invalid row, find valid tokens for prev_tok
                        # This is tricky vectorized. We'll do a simpler repair:
                        # Just re-sample curr_tok from the set of allowed tokens given prev_tok
                        # If no allowed tokens, keep original (will be filtered later)
                        
                        # Get allowed tokens for each prev_tok in invalid rows
                        # allowed[prev_tok[invalid_idx]] is (NumInvalid, V)
                        valid_next = self.allowed[prev_tok[invalid_idx]] # (NumInvalid, V)
                        
                        # Sample a token from valid_next
                        # If a row has no valid tokens, valid_next row is all False.
                        # We need to handle that.
                        
                        # Create a mask of valid tokens
                        # Sample from uniform, then check if valid, if not, try again?
                        # Or use multinomial on the boolean mask (treat True as prob 1)
                        
                        # Convert bool to float for multinomial
                        probs = valid_next.double()
                        # If a row sums to 0, multinomial fails. 
                        # We can add a small epsilon to all to allow sampling if none valid,
                        # or just leave them as is.
                        # Let's add small noise to ensure sum > 0
                        probs = probs + 1e-6
                        probs = probs / probs.sum(dim=1, keepdim=True)
                        
                        new_toks = torch.multinomial(probs, 1, generator=self.gen).squeeze(-1)
                        cand[invalid_idx, pos+1] = new_toks
            
            # Final Filter
            feasible = self.allowed[cand[:, :-1], cand[:, 1:]].all(-1)
            cand = cand[feasible]
        
        cand = torch.unique(cand, dim=0)
        if cand.numel() == 0:
            return cand
            
        # Filter out already seen sequences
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
        
        # Initial setup of allowed transitions
        self._update_allowed_transitions()
        
        for i in range(iterations):
            self.iteration = i
            model = self.fit_surrogate()
            
            # Update allowed transitions with any new feasible data found in previous steps
            # This is crucial for expanding the feasible region dynamically
            self._update_allowed_transitions()
            
            if not self.optimize_and_query(self.get_acquisition(model)):
                # If no candidates found (e.g. too restrictive), fallback to pure random
                # to avoid stalling completely
                x_rand = self.eval_fn.sample_initial(1)
                y_rand = self.eval_fn(x_rand)
                self.train_x = torch.cat([self.train_x, x_rand])
                self.train_y = torch.cat([self.train_y.reshape(-1, 1).to(torch.double), y_rand.reshape(-1, 1).to(torch.double)])
                # Update allowed transitions with this new random point if feasible
                self._update_allowed_transitions()
                continue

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
