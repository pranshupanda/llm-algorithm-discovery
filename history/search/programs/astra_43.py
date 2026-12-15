import math
import time
from typing import Callable, Optional, Tuple

import torch

# Surrogate Model Logic

class Surrogate:
    """Small GP ensemble with pairwise and multiscale sequence interactions."""

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Fit interaction GPs on finite observations and return None."""
        x = train_x.detach().to(device="cpu", dtype=torch.long)
        y = train_y.detach().reshape(-1).to(device="cpu", dtype=torch.double)
        finite = torch.isfinite(y)
        self.x, y = x[finite], y[finite]
        self.length = x.shape[1]
        # Longer categorical windows capture coordinated changes that pair
        # and triple features miss. Limit their size to retain feature sharing.
        self._context_orders = []
        order = 4
        limit = min(self.length, max(4, int(math.ceil(math.sqrt(self.length)))))
        while order <= limit:
            self._context_orders.append(order)
            order *= 2
        self.y_mean = y.mean() if y.numel() else torch.tensor(0.0, dtype=torch.double)
        sd = y.std(unbiased=False) if y.numel() else torch.tensor(0.0, dtype=torch.double)
        # A flat sample has unknown scale, not evidence of a constant objective.
        self.y_std = sd if float(sd) > 1e-12 else torch.tensor(
            1.0 / math.sqrt(12.0), dtype=torch.double
        )
        self.y = (y - self.y_mean) / self.y_std
        self.fits = []
        self.weights = torch.empty(0, dtype=torch.double)
        if not y.numel():
            return

        dist, contexts = self._sequence_stats(self.x, self.x)
        positive = dist[dist > 0]
        typical = float(positive.median()) if positive.numel() else float(self.length)
        specs = [
            (max(1.0, typical / 8.0), 0.15, 0),
            (max(1.0, typical / 2.0), 0.15, 0),
            (max(1.0, typical * 2.0), 0.15, 0),
            (max(1.0, typical), 1.0, 0),
        ]
        # Keep nonlocal interactions: adjacency is an option, not an assumption
        # about the objective. Every window kernel is a categorical inner product.
        if self.length > 1:
            specs.append((max(1.0, typical), 1.0, 2))
        if self.length > 2:
            specs.append((max(1.0, typical), 0.15, 3))
        for order in self._context_orders:
            specs.append((max(1.0, typical), 0.15, order))

        evidence, priors = [], []
        for ell, pair_weight, order in specs:
            context = contexts.get(order)
            fit = self._factor(self._kernel(dist, ell, pair_weight, context))
            if fit is None:
                continue
            chol, alpha = fit
            lml = -0.5 * (self.y @ alpha) - chol.diagonal().log().sum()
            if not bool(torch.isfinite(lml)):
                continue
            self.fits.append((ell, pair_weight, order, chol, alpha))
            evidence.append(lml)
            # Specific, higher-order models must earn their posterior weight.
            priors.append(2.0 / order if order >= 4 else 1.0)

        if evidence:
            evidence = torch.stack(evidence)
            prior = torch.tensor(priors, dtype=torch.double)
            prior /= prior.sum()
            # Temper evidence and preserve uncertainty about model structure,
            # especially when observations tie.
            self.weights = 0.9 * torch.softmax(
                0.5 * (evidence - evidence.max()) + prior.log(), dim=0
            ) + 0.1 * prior

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a.unsqueeze(1) != b.unsqueeze(0)).sum(-1).to(torch.double)

    def _sequence_stats(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        same = a.unsqueeze(1) == b.unsqueeze(0)
        matches = same.sum(-1, dtype=torch.double)
        dist = self.length - matches
        contexts = {}
        if self.length > 1:
            block = same[..., :-1] & same[..., 1:]
            contexts[2] = block.sum(
                -1, dtype=torch.double
            ) / (self.length - 1)
            width = 2
            # Doubling reuses shorter matches instead of constructing explicit
            # high-dimensional categorical window features.
            for order in self._context_orders:
                block = block[..., :-width] & block[..., width:]
                width *= 2
                contexts[order] = block.sum(
                    -1, dtype=torch.double
                ) / (self.length - order + 1)
        if self.length > 2:
            contexts[3] = (
                same[..., :-2] & same[..., 1:-1] & same[..., 2:]
            ).sum(-1, dtype=torch.double) / (self.length - 2)
        return dist, contexts

    def _kernel(
        self,
        dist: torch.Tensor,
        ell: float,
        pair_weight: float,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Every component is PSD and has unit diagonal. Exact context matches
        # are inner products of position-specific categorical block features.
        agreement = (1.0 - dist / max(1, self.length)).clamp(0.0, 1.0)
        base = (
            pair_weight * agreement.square()
            + (1.0 - pair_weight) * torch.exp(-dist / ell)
        )
        return base if context is None else 0.2 * base + 0.8 * context

    def _factor(self, kernel: torch.Tensor):
        eye = torch.eye(kernel.shape[0], dtype=torch.double)
        for jitter in (1e-2, 3e-2, 1e-1):
            try:
                chol, info = torch.linalg.cholesky_ex(kernel + jitter * eye)
                if int(info) != 0:
                    continue
                alpha = torch.cholesky_solve(self.y[:, None], chol).flatten()
                if bool(torch.isfinite(alpha).all()):
                    return chol, alpha
            except RuntimeError:
                continue
        return None

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return predictive mean and variance, including model disagreement."""
        x = x.detach().to(device="cpu", dtype=torch.long)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if not self.fits:
            return (
                torch.full((len(x),), float(self.y_mean), dtype=torch.double),
                torch.full((len(x),), float(self.y_std.square()), dtype=torch.double),
            )
        means, variances = [], []
        for chunk in x.split(256):
            dist, contexts = self._sequence_stats(chunk, self.x)
            mean = torch.zeros(len(chunk), dtype=torch.double)
            second = torch.zeros_like(mean)
            for weight, fit in zip(self.weights, self.fits):
                ell, pair_weight, order, chol, alpha = fit
                kernel = self._kernel(
                    dist, ell, pair_weight, contexts.get(order)
                )
                try:
                    solved = torch.linalg.solve_triangular(
                        chol, kernel.t(), upper=False
                    )
                    component_mean = kernel @ alpha
                    component_var = (1.0 - solved.square().sum(0)).clamp_min(1e-10)
                except RuntimeError:
                    component_mean = torch.zeros_like(mean)
                    component_var = torch.ones_like(mean)
                mean += weight * component_mean
                second += weight * (component_var + component_mean.square())
            var = (second - mean.square()).clamp_min(1e-10)
            means.append(self.y_mean + self.y_std * mean)
            variances.append((self.y_std.square() * var).clamp_min(1e-16))
        if not means:
            empty = torch.empty(0, dtype=torch.double)
            return empty, empty.clone()
        return torch.cat(means), torch.cat(variances)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return predictive mean and standard deviation in objective units."""
        mean, variance = self.predict(x)
        return mean, variance.sqrt()

# BOLoop Logic

class BayesianOptimizationLoop:
    """Constrained BO using multiscale mutations and feasible-sequence crossover."""

    def __init__(
        self,
        eval_fn: Callable,
        bounds: torch.Tensor,
        seq_length: int,
        num_states: int,
    ) -> None:
        """Store the objective and domain, initialize local state, and return None."""
        self.eval_fn = eval_fn
        self.bounds = bounds
        self.seq_length = seq_length
        self.num_states = num_states
        self.train_x = None
        self.train_y = None
        self.gen = torch.Generator(device="cpu").manual_seed(0)
        self._seen = set()
        self._step = 0
        self._stall = 0
        self._patience = max(6, int(math.ceil(math.sqrt(seq_length))))
        self._base_candidates = max(192, min(768, 4 * seq_length + 8 * num_states))
        self._candidate_budget = self._base_candidates
        self._best_value = -math.inf

    def initialize_dataset(self, n_points: int) -> None:
        """Explicitly evaluate an initial dataset and return None; run never calls this."""
        self.train_x = self.eval_fn.sample_initial(n_points).long()
        self.train_y = self.eval_fn(self.train_x).reshape(-1, 1).to(torch.double)

    @staticmethod
    def _contains(keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        # Sorted sparse sets avoid allocating an alphabet-sized squared matrix.
        if keys.numel() == 0:
            return torch.zeros_like(values, dtype=torch.bool)
        flat = values.reshape(-1)
        indices = torch.searchsorted(keys, flat)
        found = (indices < keys.numel()) & (
            keys[indices.clamp_max(keys.numel() - 1)] == flat
        )
        return found.reshape(values.shape)

    def _learn_allowed_transitions(self) -> None:
        n = min(2048, max(256, 8 * self.seq_length + 16 * self.num_states))
        bank = self.eval_fn.sample_initial(n).detach().to(device="cpu", dtype=torch.long)
        finite = torch.isfinite(self.train_y.reshape(-1))
        self._bank = torch.cat([bank, self.train_x[finite]], dim=0)
        v = self.num_states
        self._pairs = torch.unique(
            (self._bank[:, :-1] * v + self._bank[:, 1:]).reshape(-1)
        )
        positions = torch.arange(self.seq_length).unsqueeze(0)
        self._position_tokens = torch.unique((positions * v + self._bank).reshape(-1))

        # Sparse dictionaries describe local moves, not objective values.
        # Position-specific donor blocks preserve observed internal structure.
        self._local_moves = [
            torch.stack(
                (
                    self._position_tokens // v,
                    self._position_tokens % v,
                ),
                dim=-1,
            )
        ]
        if self.seq_length > 1:
            starts = torch.arange(
                self.seq_length - 1, dtype=torch.long
            ).unsqueeze(0).expand(len(self._bank), -1)
            blocks = torch.stack(
                (starts, self._bank[:, :-1], self._bank[:, 1:]),
                dim=-1,
            ).reshape(-1, 3)
            # Row-wise uniqueness avoids alphabet-cubed integer encodings.
            self._local_moves.append(torch.unique(blocks, dim=0))

    def fit_surrogate(self) -> Surrogate:
        """Fit and return the objective surrogate using only finite observations."""
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(self, model: Surrogate) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return alternating log-EI and UCB with learned feasibility penalties."""
        finite = torch.isfinite(self.train_y.reshape(-1))
        good = self.train_x[finite]
        bad = self.train_x[~finite]
        best = self._best_value if math.isfinite(self._best_value) else 0.0
        scale = max(float(model.y_std), 1e-12)
        beta = 0.6 + 0.6 * (self._step % 4)
        beta += min(0.8, 0.4 * self._stall / self._patience)
        constraint_ell = max(1.0, math.sqrt(self.seq_length) / 2.0)
        # Exploit discoveries occasionally, but do not reduce exploration
        # merely because a rugged objective has produced a long plateau.
        use_ei = self._step % 4 == 0 and self._stall < self._patience

        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            delta = (mean - best) / scale
            sigma = (std / scale).clamp_min(1e-12)
            if use_ei:
                z = delta / sigma
                density = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
                cdf = 0.5 * torch.erfc(-z / math.sqrt(2.0))
                log_ei = sigma.log() + (
                    z * cdf + density
                ).clamp_min(1e-300).log()
                # EI can underflow far below the incumbent. Its negative-tail
                # expansion preserves rankings without cancellation.
                tail = (
                    sigma.log()
                    - 0.5 * z.square()
                    - 0.5 * math.log(2.0 * math.pi)
                    - (z.square() + 3.0).log()
                )
                utility = torch.where(z < -8.0, tail, log_ei)
            else:
                utility = delta + beta * sigma

            if not len(bad):
                return utility
            # Constraint labels never enter objective regression.
            success = torch.exp(
                -Surrogate._hamming(x, good) / constraint_ell
            ).sum(-1)
            failure = torch.exp(
                -Surrogate._hamming(x, bad) / constraint_ell
            ).sum(-1)
            probability = (2.0 + success) / (3.0 + success + failure)
            if use_ei:
                return utility + 2.0 * probability.clamp_min(1e-12).log()
            positive_ucb = torch.logaddexp(torch.zeros_like(utility), utility)
            return probability.square() * positive_ucb

        return acq

    def _unseen(self, candidates: torch.Tensor) -> torch.Tensor:
        # Hashing avoids a candidate-by-observation-by-position temporary.
        selected, local = [], set()
        for index, row in enumerate(candidates.tolist()):
            key = tuple(row)
            if key not in self._seen and key not in local:
                selected.append(index)
                local.add(key)
        if not selected:
            return torch.empty((0, self.seq_length), dtype=torch.long)
        return candidates[torch.tensor(selected, dtype=torch.long)]

    def _mutate_rows(
        self,
        cand: torch.Tensor,
        mutation_rows: torch.Tensor,
        edit_counts: torch.Tensor,
    ) -> None:
        """Apply learned edge-compatible mutations in place and return None."""
        length, states = self.seq_length, self.num_states
        options = min(32, max(8, 2 * int(math.ceil(math.log2(states + 1)))))
        max_edits = int(edit_counts.max()) if edit_counts.numel() else 0
        for edit in range(max_edits):
            rows = mutation_rows[edit_counts > edit]
            if not len(rows):
                break
            positions = torch.randint(length, (len(rows),), generator=self.gen)
            source = torch.randint(
                len(self._bank), (len(rows), options), generator=self.gen
            )
            tokens = self._bank[source, positions[:, None]]
            current = cand[rows, positions]
            valid = tokens != current[:, None]
            if length > 1:
                previous = cand[rows, (positions - 1).clamp_min(0)]
                following = cand[rows, (positions + 1).clamp_max(length - 1)]
                valid &= (positions[:, None] == 0) | self._contains(
                    self._pairs, previous[:, None] * states + tokens
                )
                valid &= (positions[:, None] == length - 1) | self._contains(
                    self._pairs, tokens * states + following[:, None]
                )
            priority = torch.rand(
                tokens.shape, generator=self.gen, dtype=torch.double
            ).masked_fill(~valid, -1.0)
            choice = priority.argmax(-1)
            proposed = tokens[torch.arange(len(rows)), choice]
            cand[rows, positions] = torch.where(valid.any(-1), proposed, current)

    def _bridge_rows(
        self,
        cand: torch.Tensor,
        rows: torch.Tensor,
        max_span: int,
    ) -> None:
        """Replace proper blocks by boundary-compatible donor paths and return None."""
        length, states = self.seq_length, self.num_states
        if length < 3 or not len(rows):
            return

        limit = min(length - 1, max(2, int(max_span)))
        count = len(rows)
        spans = (
            torch.exp(
                torch.rand(count, generator=self.gen, dtype=torch.double)
                * math.log(limit)
            ).long() + 1
        ).clamp(2, limit)
        starts = (
            torch.rand(count, generator=self.gen, dtype=torch.double)
            * (length - spans + 1)
        ).long()
        ends = starts + spans
        pivots = starts + spans // 2
        original = cand[rows].clone()

        # Whole donor blocks preserve their internal edges. Checking only the
        # two new boundary edges allows coordinated edits even when every
        # intermediate single-token edit would be inadmissible.
        width = min(
            len(self._bank), max(32, 2 * length, 4 * states)
        )
        indices = torch.randperm(len(self._bank), generator=self.gen)[:width]
        finite = torch.isfinite(self.train_y.reshape(-1))
        source = torch.cat(
            [self._bank[indices], self.train_x[finite]], dim=0
        )

        # Inspect boundary and pivot columns only, avoiding a
        # candidate-by-donor-by-sequence-length comparison tensor.
        local_rows = torch.arange(count)
        valid = source[:, pivots].t() != original[local_rows, pivots][:, None]
        previous = original[local_rows, (starts - 1).clamp_min(0)]
        following = original[local_rows, ends.clamp_max(length - 1)]
        valid &= (starts[:, None] == 0) | self._contains(
            self._pairs, previous[:, None] * states + source[:, starts].t()
        )
        valid &= (ends[:, None] == length) | self._contains(
            self._pairs, source[:, ends - 1].t() * states + following[:, None]
        )

        priority = torch.rand(
            valid.shape, generator=self.gen, dtype=torch.double
        ).masked_fill(~valid, -1.0)
        donors = source[priority.argmax(-1)]
        positions = torch.arange(length).unsqueeze(0)
        segment = (positions >= starts[:, None]) & (positions < ends[:, None])
        children = torch.where(segment, donors, original)
        cand[rows] = torch.where(valid.any(-1)[:, None], children, original)

    def _elite_neighborhood(self) -> torch.Tensor:
        """Return bounded, systematically covered local moves around an incumbent."""
        finite = torch.isfinite(self.train_y.reshape(-1))
        y = self.train_y.reshape(-1)[finite]
        if not y.numel():
            return torch.empty((0, self.seq_length), dtype=torch.long)

        seeds = self.train_x[finite]
        elites = seeds[y >= y.max() - 1e-12]
        # Rotate across the best neutral set instead of always using its first
        # member. New neutral discoveries can become useful stepping stones.
        anchor = elites[self._step % len(elites)]
        length, states = self.seq_length, self.num_states
        cap = max(
            1, self._candidate_budget // (3 * len(self._local_moves))
        )
        neighbors = []

        for moves in self._local_moves:
            if not len(moves):
                continue
            starts = moves[:, 0]
            tokens = moves[:, 1:]
            span = tokens.shape[1]
            slots = starts[:, None] + torch.arange(
                span, dtype=torch.long
            ).unsqueeze(0)

            # For two-token moves require both tokens to change; otherwise the
            # proposal is already represented by the single-token dictionary.
            valid = (tokens != anchor[slots]).all(-1)
            previous = anchor[(starts - 1).clamp_min(0)]
            following = anchor[(starts + span).clamp_max(length - 1)]
            valid &= (starts == 0) | self._contains(
                self._pairs, previous * states + tokens[:, 0]
            )
            valid &= (starts + span == length) | self._contains(
                self._pairs, tokens[:, -1] * states + following
            )
            indices = valid.nonzero(as_tuple=False).flatten()
            count = len(indices)
            if not count:
                continue

            if count > cap:
                # Stratification covers positions rather than spending the
                # whole pool on one location. Rotation exposes other alleles
                # on subsequent iterations without consuming the mutation RNG.
                selection = (
                    torch.arange(cap, dtype=torch.long) * count // cap
                    + self._step
                ) % count
                indices = indices[selection]

            children = anchor.unsqueeze(0).expand(len(indices), -1).clone()
            rows = torch.arange(len(indices), dtype=torch.long).unsqueeze(1)
            children[rows, slots[indices]] = tokens[indices]
            neighbors.append(children)

        if not neighbors:
            return torch.empty((0, length), dtype=torch.long)
        return self._unseen(torch.cat(neighbors, dim=0))

    def _candidates(self) -> torch.Tensor:
        finite = torch.isfinite(self.train_y.reshape(-1))
        seeds = self.train_x[finite]
        y = self.train_y.reshape(-1)[finite]
        if not len(seeds):
            return torch.empty((0, self.seq_length), dtype=torch.long)

        n, length, states = self._candidate_budget, self.seq_length, self.num_states
        spread = y.std(unbiased=False).clamp_min(1e-12)
        uniform_share = 0.2 + 0.3 * self._stall / (self._stall + self._patience)
        weights = (1.0 - uniform_share) * torch.softmax(
            2.0 * (y - y.max()) / spread, dim=0
        ) + uniform_share / len(y)
        # Equal scores receive equal probability, rather than arbitrary top-k order.
        parents = torch.multinomial(weights, n, replacement=True, generator=self.gen)
        cand = seeds[parents].clone()

        base_radius = max(2, int(math.ceil(math.log2(length + 1) / 2.0)))
        expansion = min(
            self._stall // self._patience, int(math.ceil(math.log2(length + 1)))
        )
        radius = min(length, base_radius * (2 ** expansion))
        n_cross = n // 3 if length > 1 else 0
        n_swap = n // 10 if length > 1 else 0

        if n_cross:
            donor_indices = torch.multinomial(
                weights, n_cross, replacement=True, generator=self.gen
            )
            donors = seeds[donor_indices].clone()
            external = torch.rand(
                n_cross, generator=self.gen, dtype=torch.double
            ) < (0.25 + 0.5 * self._stall / (self._stall + self._patience))
            bank_indices = torch.randint(
                len(self._bank), (n_cross,), generator=self.gen
            )
            donors[external] = self._bank[bank_indices[external]]
            original = cand[:n_cross].clone()

            # At a shared boundary token, either feasible parent's next edge is
            # admissible. Homologous crossover therefore preserves known edges.
            junctions = torch.ones((n_cross, length + 1), dtype=torch.bool)
            junctions[:, 1:length] = original[:, :-1] == donors[:, :-1]
            cut_grid = torch.arange(length + 1).unsqueeze(0)
            start = torch.randint(length, (n_cross, 1), generator=self.gen)
            span = torch.exp(
                torch.rand((n_cross, 1), generator=self.gen, dtype=torch.double)
                * math.log(radius + 1.0)
            ).long().clamp(1, length - 1)
            broad = torch.rand(
                (n_cross, 1), generator=self.gen, dtype=torch.double
            ) < 0.25
            global_span = torch.randint(
                1, length, (n_cross, 1), generator=self.gen
            )
            span = torch.where(broad, global_span, span)
            end = (start + span).clamp_max(length)
            left = (cut_grid - start).abs().masked_fill(
                ~junctions, length + 1
            ).argmin(-1)
            right = (cut_grid - end).abs().masked_fill(
                ~junctions, length + 1
            ).argmin(-1)
            low, high = torch.minimum(left, right), torch.maximum(left, right)
            positions = torch.arange(length).unsqueeze(0)
            segment = (positions >= low[:, None]) & (positions < high[:, None])
            children = torch.where(segment, donors, original)
            # Do not turn crossover into evaluating unmodified free draws.
            whole_donor = (children == donors).all(-1)
            children[whole_donor] = original[whole_donor]
            cand[:n_cross] = children

        if n_swap:
            rows = torch.arange(n_cross, n_cross + n_swap)
            first = torch.randint(length, (n_swap,), generator=self.gen)
            second = torch.randint(length, (n_swap,), generator=self.gen)
            saved = cand[rows, first].clone()
            cand[rows, first] = cand[rows, second]
            cand[rows, second] = saved

        # Draw alternative tokens from feasible samples at the same position,
        # then check both neighboring edges before accepting each edit.
        mutation_rows = torch.arange(n_cross + n_swap, n)
        max_edits = max(1, min(radius, int(math.ceil(math.sqrt(length)))))
        edit_counts = torch.exp(
            torch.rand(len(mutation_rows), generator=self.gen, dtype=torch.double)
            * math.log(max_edits + 1.0)
        ).long().clamp(1, max_edits)
        single = torch.rand(
            len(mutation_rows), generator=self.gen, dtype=torch.double
        ) < 0.5
        edit_counts[single] = 1
        self._mutate_rows(cand, mutation_rows, edit_counts)

        if length > 2 and n >= 128:
            # Supplement rather than replace the successful original operators.
            # These are local recombinations, not fresh feasible random draws.
            extra = max(1, n // 4)
            bridge_parents = torch.multinomial(
                weights, extra, replacement=True, generator=self.gen
            )
            bridges = seeds[bridge_parents].clone()
            bridge_span = min(
                radius, max(2, int(math.ceil(math.sqrt(length))))
            )
            self._bridge_rows(
                bridges, torch.arange(extra), bridge_span
            )
            cand = torch.cat([cand, bridges], dim=0)

        positions = torch.arange(length).unsqueeze(0)
        admissible = self._contains(
            self._position_tokens, positions * states + cand
        ).all(-1)
        if length > 1:
            admissible &= self._contains(
                self._pairs, cand[:, :-1] * states + cand[:, 1:]
            ).all(-1)
        return self._unseen(cand[admissible])

    def _refine_candidates(
        self, candidates: torch.Tensor, scores: torch.Tensor
    ) -> torch.Tensor:
        """Return unseen local mutations of several acquisition elites."""
        n = max(32, self._candidate_budget // 2)
        k = min(len(candidates), max(2, int(math.sqrt(n))))
        ranking = scores + 1e-10 * torch.rand(
            len(scores), generator=self.gen, dtype=torch.double
        )
        elites = candidates[ranking.topk(k).indices]
        children = elites[torch.arange(n) % k].clone()
        counts = torch.ones(n, dtype=torch.long)
        counts[n // 2:] = min(2, self.seq_length)
        # Refine acquisition elites using both connected single-edit paths
        # and coordinated block moves across disconnected local neighborhoods.
        n_bridge = n // 4 if self.seq_length > 2 else 0
        n_local = n - n_bridge
        self._mutate_rows(
            children, torch.arange(n_local), counts[:n_local]
        )
        if n_bridge:
            self._bridge_rows(
                children,
                torch.arange(n_local, n),
                max(2, int(math.ceil(math.sqrt(self.seq_length)))),
            )
        return self._unseen(children)

    def optimize_and_query(self, acq_function: Callable) -> bool:
        """Evaluate one unseen acquisition-selected sequence and return success."""
        cand = self._candidates()
        if not len(cand):
            cand = self._candidates()
        local = self._elite_neighborhood()
        if len(local):
            # Supplement broad exploration with covered local neighborhoods.
            # These candidates still compete under the same acquisition.
            cand = self._unseen(torch.cat([cand, local], dim=0))
        if not len(cand):
            # Emergency escape only: rank known-feasible unused sequences,
            # rather than ending optimization on a disconnected neighborhood.
            cand = self._unseen(self._bank)
        if not len(cand):
            return False

        anchors = None
        radius = self.seq_length
        if self._stall >= self._patience and self._step % 3 == 0:
            finite = torch.isfinite(self.train_y.reshape(-1))
            y = self.train_y.reshape(-1)[finite]
            if y.numel():
                elite = self.train_x[finite][y >= y.max() - 1e-12]
                levels = max(
                    1, int(math.ceil(math.log2(math.sqrt(self.seq_length) + 1.0)))
                )
                radius = min(
                    self.seq_length, 2 ** ((self._step // 3) % levels)
                )
                nearby = Surrogate._hamming(cand, elite).amin(-1) <= radius
                if bool(nearby.any()):
                    cand = cand[nearby]
                    anchors = elite
            # Flat posterior means otherwise favor distant points repeatedly.
            # Interleave radius-stratified searches along the best neutral set;
            # other iterations retain unrestricted multiscale escape proposals.

        with torch.no_grad():
            scores = acq_function(cand)
            scores = torch.nan_to_num(
                scores, nan=-1e100, posinf=1e100, neginf=-1e100
            )
            # Respect the existing time-pressure controller: refinement is
            # optional computation, never an additional objective evaluation.
            if self._candidate_budget >= 192:
                children = self._refine_candidates(cand, scores)
                if anchors is not None and len(children):
                    nearby = (
                        Surrogate._hamming(children, anchors).amin(-1) <= radius
                    )
                    children = children[nearby]
                if len(children):
                    child_scores = acq_function(children)
                    child_scores = torch.nan_to_num(
                        child_scores, nan=-1e100, posinf=1e100, neginf=-1e100
                    )
                    cand = torch.cat([cand, children], dim=0)
                    scores = torch.cat([scores, child_scores], dim=0)
            scores += 1e-10 * torch.rand(
                len(cand), generator=self.gen, dtype=torch.double
            )
            best = cand[int(scores.argmax())].unsqueeze(0)

        query = best.to(device=self.bounds.device, dtype=torch.long)
        value = self.eval_fn(query).detach().to(
            device="cpu", dtype=torch.double
        ).reshape(1, 1)
        self._seen.add(tuple(best[0].tolist()))
        self.train_x = torch.cat([self.train_x, best], dim=0)
        self.train_y = torch.cat([self.train_y, value], dim=0)

        score = float(value.item())
        if math.isfinite(score) and score > self._best_value + 1e-12:
            self._best_value = score
            self._stall = 0
        else:
            self._stall += 1
        return True

    def run(self, iterations: int) -> float:
        """Make one query per iteration when unseen points exist and return the best score."""
        if self.train_x is None or self.train_y is None:
            return 0.0
        started = time.perf_counter()
        old_threads = torch.get_num_threads()
        # Tiny exact GP solves often become slower with large thread pools.
        if old_threads > 1:
            torch.set_num_threads(1)
        try:
            self.train_x = self.train_x.detach().to(device="cpu", dtype=torch.long)
            self.train_y = self.train_y.detach().to(
                device="cpu", dtype=torch.double
            ).reshape(-1, 1)
            self._seen = {tuple(row) for row in self.train_x.tolist()}
            finite_y = self.train_y.reshape(-1)
            finite_y = finite_y[torch.isfinite(finite_y)]
            self._best_value = float(finite_y.max()) if len(finite_y) else -math.inf
            if iterations <= 0:
                return self._best_value if math.isfinite(self._best_value) else 0.0

            self._learn_allowed_transitions()
            model = None
            with torch.no_grad():
                for step in range(iterations):
                    self._step = step
                    remaining = max(1, iterations - step)
                    allowance = (53.0 - (time.perf_counter() - started)) / remaining
                    # Under pressure, reuse a recent posterior rather than
                    # abandoning acquisition optimization or exceeding the limit.
                    if allowance < 0.10:
                        self._candidate_budget, refit_every = 64, 4
                    elif allowance < 0.25:
                        self._candidate_budget, refit_every = 128, 2
                    else:
                        self._candidate_budget, refit_every = self._base_candidates, 1
                    if model is None or step % refit_every == 0:
                        model = self.fit_surrogate()
                    if not self.optimize_and_query(self.get_acquisition(model)):
                        break
            return self._best_value if math.isfinite(self._best_value) else 0.0
        finally:
            if old_threads > 1:
                torch.set_num_threads(old_threads)

# Importing this module only defines the optimizer.
