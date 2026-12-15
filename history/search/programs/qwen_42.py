import math
import torch
import random

# Surrogate Model Logic

class Surrogate:
    """
    Exact GP over sequences with an exponential Hamming-distance kernel.
    Improved stability and kernel selection.
    """

    LENGTHSCALE_FRACTIONS = (0.01, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0)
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
            self.y = y
            self.ell = 1.0
            self.chol = None
            self.alpha = None
            self._has_gp = False
            return

        self.y_mean = y.mean()
        std = y.std() if y.numel() > 1 else torch.tensor(1.0, dtype=torch.double)
        self.y_std = std if std > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std

        L = train_x.shape[1]
        dist = self._hamming(self.x, self.x)
        
        # Add small noise to diagonal for stability during kernel selection
        best = None
        for frac in self.LENGTHSCALE_FRACTIONS:
            ell = max(frac * L, 1.0)
            K = torch.exp(-dist / ell)
            fit = self._factor(K)
            if fit is None:
                continue
            chol, alpha = fit
            # Log marginal likelihood approximation
            lml = -0.5 * (self.y @ alpha) - torch.log(torch.diagonal(chol)).sum()
            if best is None or lml > best[0]:
                best = (lml, ell, chol, alpha)
        
        if best is None:
            # Fallback: large lengthscale (linear-ish) or random
            self.ell, self.chol, self.alpha = max(0.5 * L, 1.0), None, None
            self._has_gp = False
        else:
            _, self.ell, self.chol, self.alpha = best
            self._has_gp = True

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a.unsqueeze(1) != b.unsqueeze(0)).sum(-1).to(torch.double)

    def _factor(self, K: torch.Tensor):
        n = K.shape[0]
        eye = torch.eye(n, dtype=torch.double)
        # More aggressive jittering strategy for stability
        for jitter in (self.NOISE, 1e-3, 1e-2, 1e-1, 1.0):
            try:
                chol = torch.linalg.cholesky(K + jitter * eye)
                alpha = torch.cholesky_solve(self.y.unsqueeze(-1), chol).squeeze(-1)
                return chol, alpha
            except Exception:
                continue
        return None

    def forward(self, x: torch.Tensor):
        m = x.shape[0]
        if not self._has_gp or self.x.shape[0] == 0:
            mean = torch.full((m,), float(self.y_mean), dtype=torch.double)
            return mean, torch.full((m,), float(self.y_std), dtype=torch.double)
        
        k_star = torch.exp(-self._hamming(x.long(), self.x) / self.ell)
        mean = k_star @ self.alpha
        try:
            v = torch.cholesky_solve(k_star.t(), self.chol)
            var = (1.0 - (k_star * v.t()).sum(-1)).clamp_min(1e-12)
        except Exception:
            var = torch.ones(m, dtype=torch.double)
            
        return mean * self.y_std + self.y_mean, var.sqrt() * self.y_std

    def sample_posterior(self, x: torch.Tensor, n_samples: int = 1):
        m = x.shape[0]
        if not self._has_gp:
            return torch.randn(n_samples, m, dtype=torch.double) * float(self.y_std) + float(self.y_mean)
        
        k_star = torch.exp(-self._hamming(x.long(), self.x) / self.ell)
        mean = k_star @ self.alpha
        try:
            v = torch.cholesky_solve(k_star.t(), self.chol)
            var = (1.0 - (k_star * v.t()).sum(-1)).clamp_min(1e-12)
        except Exception:
            var = torch.ones(m, dtype=torch.double)
            
        std = var.sqrt()
        samples = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, m, dtype=torch.double)
        return samples * self.y_std + self.y_mean

# BOLoop Logic

class BayesianOptimizationLoop:
    """
    Main loop to fit surrogate, define acquisition function and optimize it.
    """

    N_SEEDS = 10           # mutate around more observations
    N_CANDIDATES = 4096    # more candidates to handle rugged landscape
    MAX_EDITS = 5          # allow more edits to escape plateaus
    CROSSOVER_FRACTION = 0.6
    N_STRUCTURE = 512      # more structure data

    def __init__(self, eval_fn, bounds: torch.Tensor, seq_length: int, num_states: int):
        self.eval_fn = eval_fn
        self.bounds = bounds
        self.seq_length = seq_length
        self.num_states = num_states
        self.train_x = None
        self.train_y = None
        self.gen = torch.Generator().manual_seed(0)
        self.iteration = 0
        self.best_so_far = -math.inf
        self.stall_count = 0
        self.trust_radius = 1.0
        self.allowed = None
        self.token_counts = None

    def initialize_dataset(self, n_points: int) -> None:
        self.train_x = self.eval_fn.sample_initial(n_points)
        self.train_y = self.eval_fn(self.train_x)

    def _learn_allowed_transitions(self) -> None:
        """Learns allowed transitions and token frequencies from feasible data."""
        x_free = self.eval_fn.sample_initial(self.N_STRUCTURE)
        x_obs = self.train_x[torch.isfinite(self.train_y.reshape(-1))].long()
        x_all = torch.cat([x_free, x_obs], dim=0).long()
        
        # Allowed transitions
        allowed = torch.zeros(self.num_states, self.num_states, dtype=torch.bool)
        if x_all.shape[0] > 0:
            pairs = torch.stack([x_all[:, :-1].reshape(-1), x_all[:, 1:].reshape(-1)], dim=1)
            allowed[pairs[:, 0], pairs[:, 1]] = True
        self.allowed = allowed

        # Token frequencies for repair
        counts = torch.zeros(self.num_states, dtype=torch.double)
        if x_all.shape[0] > 0:
            for t in range(self.num_states):
                counts[t] = (x_all == t).sum()
        self.token_counts = counts.clamp_min(1.0)

    def fit_surrogate(self) -> Surrogate:
        return Surrogate(self.train_x, self.train_y)

    def _repair_candidate(self, cand: torch.Tensor) -> torch.Tensor:
        """Attempts to repair infeasible candidates by swapping tokens to valid ones."""
        if self.allowed is None:
            return cand
            
        is_feasible = self.allowed[cand[:, :-1], cand[:, 1:]].all(dim=1)
        if is_feasible.all():
            return cand
            
        # Indices of infeasible candidates
        bad_indices = torch.nonzero(~is_feasible).squeeze(-1)
        if bad_indices.numel() == 0:
            return cand
            
        repaired = cand.clone()
        
        # For each bad candidate, try to fix violations
        for idx in bad_indices:
            seq = repaired[idx]
            # Find violation positions
            viol = ~self.allowed[seq[:-1], seq[1:]]
            viol_pos = torch.nonzero(viol).squeeze(-1)
            
            for pos in viol_pos:
                # Try to change seq[pos+1] to a token that allows transition from seq[pos]
                # Or change seq[pos] to a token that allows transition to seq[pos+1]
                # We'll try changing seq[pos+1] first
                prev_tok = seq[pos].item()
                valid_next = torch.nonzero(self.allowed[prev_tok]).squeeze(-1)
                
                if valid_next.numel() > 0:
                    # Pick a random valid next token
                    new_tok = valid_next[torch.randint(0, valid_next.numel(), (1,), generator=self.gen)].item()
                    repaired[idx, pos+1] = new_tok
                else:
                    # Try changing seq[pos] instead
                    next_tok = seq[pos+1].item()
                    valid_prev = torch.nonzero(self.allowed[:, next_tok]).squeeze(-1)
                    if valid_prev.numel() > 0:
                        new_tok = valid_prev[torch.randint(0, valid_prev.numel(), (1,), generator=self.gen)].item()
                        repaired[idx, pos] = new_tok
                        
        return repaired

    def _candidates(self) -> torch.Tensor:
        y = self.train_y.reshape(-1).clone()
        y[~torch.isfinite(y)] = -math.inf
        n_finite = int(torch.isfinite(y).sum())
        k = min(self.N_SEEDS, n_finite)
        if k == 0:
            return torch.empty(0, self.seq_length, dtype=torch.long)
            
        seeds = self.train_x[torch.topk(y, k).indices].long()
        n, L, v = self.N_CANDIDATES, self.seq_length, self.num_states
        
        # 1. Mutations
        cand_mut = seeds[torch.randint(0, k, (n,), generator=self.gen)].clone()
        max_e = int(self.MAX_EDITS * self.trust_radius)
        max_e = max(1, min(max_e, L))
        n_edits = torch.randint(1, max_e + 1, (n,), generator=self.gen)
        
        for e in range(max_e):
            rows = torch.nonzero(n_edits > e).squeeze(-1)
            if rows.numel() == 0:
                break
            pos = torch.randint(0, L, (rows.numel(),), generator=self.gen)
            tok = torch.randint(0, v, (rows.numel(),), generator=self.gen)
            cand_mut[rows, pos] = tok
            
        # 2. Crossover
        cand_cross = seeds[torch.randint(0, k, (n,), generator=self.gen)].clone()
        donors = seeds[torch.randint(0, k, (n,), generator=self.gen)]
        cuts = torch.sort(torch.randint(0, L + 1, (n, 2), generator=self.gen), dim=1).values
        idx = torch.arange(L).unsqueeze(0)
        seg = (idx >= cuts[:, :1]) & (idx < cuts[:, 1:])
        cand_cross = torch.where(seg, donors, cand_cross)
        
        # Combine and repair
        cand = torch.cat([cand_mut, cand_cross], dim=0)
        cand = self._repair_candidate(cand)
        
        # Filter feasible
        if self.allowed is not None:
            feasible = self.allowed[cand[:, :-1], cand[:, 1:]].all(-1)
            cand = cand[feasible]
            
        cand = torch.unique(cand, dim=0)
        
        if cand.numel() == 0:
            # Fallback to random feasible if repair fails completely
            return self.eval_fn.sample_initial(100).long()
            
        # Remove seen
        seen = (cand.unsqueeze(1) == self.train_x.long().unsqueeze(0)).all(-1).any(-1)
        cand = cand[~seen]
        
        return cand

    def get_acquisition(self, model: Surrogate):
        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            # UCB with adaptive beta
            # Start with higher exploration, decay slower to help with rugged landscapes
            beta = 5.0 / math.sqrt(max(self.iteration + 1, 1))
            if self.stall_count > 3:
                beta *= 1.5
            if self.stall_count > 10:
                beta *= 2.0
            beta = max(0.5, min(beta, 10.0))
            return mean + beta * std
        return acq

    def optimize_and_query(self, acq_function, model: Surrogate) -> bool:
        cand = self._candidates()
        if cand.shape[0] == 0:
            return False
            
        with torch.no_grad():
            acq_vals = acq_function(cand)
            
            # Hybrid Selection: UCB + Thompson Sampling diversity
            best_idx = acq_vals.argmax()
            
            # If we have stalled, add some randomization to escape local optima
            if self.stall_count > 5 and cand.shape[0] > 10:
                # Pick from top 20% of acquisition values randomly
                k_top = max(1, cand.shape[0] // 5)
                top_indices = torch.topk(acq_vals, k_top).indices
                best_idx = top_indices[torch.randint(0, k_top, (1,), generator=self.gen)].item()
                
            best = cand[best_idx].unsqueeze(0)
            
        y = self.eval_fn(best).reshape(-1, 1).to(torch.double)
        self.train_x = torch.cat([self.train_x, best])
        self.train_y = torch.cat([self.train_y.reshape(-1, 1).to(torch.double), y])
        
        y_val = float(y.reshape(-1)[0])
        if math.isfinite(y_val):
            if y_val > self.best_so_far:
                self.best_so_far = y_val
                self.stall_count = 0
                self.trust_radius = max(0.5, self.trust_radius * 0.9)
            else:
                self.stall_count += 1
                self.trust_radius = min(3.0, self.trust_radius * 1.1)
        else:
            self.stall_count += 1
            self.trust_radius = min(3.0, self.trust_radius * 1.05)
            
        return True

    def run(self, iterations: int) -> float:
        if self.train_x is None:
            self.initialize_dataset(10)
        self._learn_allowed_transitions()
        
        y_init = self.train_y.reshape(-1)
        y_init = y_init[torch.isfinite(y_init)]
        self.best_so_far = float(y_init.max()) if y_init.numel() else -math.inf
        
        for it in range(iterations):
            self.iteration = it
            model = self.fit_surrogate()
            acq = self.get_acquisition(model)
            if not self.optimize_and_query(acq, model):
                try:
                    fresh = self.eval_fn.sample_initial(1)
                    y_fresh = self.eval_fn(fresh).reshape(-1, 1).to(torch.double)
                    self.train_x = torch.cat([self.train_x, fresh.long()])
                    self.train_y = torch.cat([self.train_y.reshape(-1, 1).to(torch.double), y_fresh])
                except Exception:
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
