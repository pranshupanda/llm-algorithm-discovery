import math
import time
from typing import Callable, Optional, Tuple

import torch

# Surrogate Model Logic

class Surrogate:
    """Model-averaged GP combining local and transferable interactions."""

    NOISE = 1e-4

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Fits interaction GPs on finite observations without objective queries."""
        y = train_y.detach().cpu().reshape(-1).to(torch.double)
        mask = torch.isfinite(y)
        self.x = train_x.detach().cpu().long()[mask]
        self.length = train_x.shape[1]
        y = y[mask]
        self.y_mean = y.mean() if y.numel() else torch.tensor(0.0, dtype=torch.double)
        std = y.std(unbiased=False) if y.numel() > 1 else torch.tensor(1.0, dtype=torch.double)
        # A flat observed plateau must not imply a deterministic constant function.
        self.y_std = std if float(std) > 1e-12 else torch.tensor(1.0, dtype=torch.double)
        self.y = (y - self.y_mean) / self.y_std
        self.models = []
        self.weights = torch.empty(0, dtype=torch.double)
        if not y.numel():
            return

        self._position_weights = self._estimate_position_weights()
        # A log-normal metric prior discourages fitting many spurious relevance
        # parameters to a small set of objective observations.
        self._metric_penalty = float(
            0.5 * self._position_weights.log().square().sum()
        )
        self._use_metric = self._metric_penalty > 1e-8
        dist, motifs, weighted_dist = self._statistics(self.x, self.x)
        similarity = (1.0 - dist / self.length).clamp(0.0, 1.0)
        # Center categorical features without using scores. Squaring their
        # normalized inner product exposes interactions that common tokens
        # otherwise dilute. Shrinkage keeps near-identical data well behaved.
        self._center_mean = similarity.mean(0)
        self._center_grand = similarity.mean()
        self._center_ridge = 1.0 / max(2, y.numel())
        self._center_diag = (
            1.0 - 2.0 * self._center_mean
            + self._center_grand + self._center_ridge
        ).clamp_min(1e-12)
        scales = sorted(set(max(1.0, self.length ** p)
                            for p in (0.0, 0.25, 0.5, 0.75, 1.0)))
        fits = []
        families = (0.0, 0.5, -1.0, 2.0) if self._use_metric else (0.0, 0.5, -1.0)
        for local_weight in families:
            for ell in scales:
                fit = self._factor(
                    self._kernel(dist, ell, motifs, local_weight, weighted_dist)
                )
                if fit is not None:
                    chol, alpha = fit
                    evidence = float(-0.5 * (self.y @ alpha)
                                     - torch.log(torch.diagonal(chol)).sum())
                    if local_weight == 2.0:
                        evidence -= self._metric_penalty
                    if math.isfinite(evidence):
                        fits.append((evidence, ell, local_weight, chol, alpha))

        fits.sort(key=lambda item: item[0], reverse=True)
        global_fits = [item for item in fits if item[2] == 0.0]
        local_fits = [item for item in fits if item[2] == 0.5]
        interaction_fits = [item for item in fits if item[2] < 0.0]
        metric_fits = [item for item in fits if item[2] == 2.0]
        # Retain the strongest original global model and both interaction
        # families. The learned metric competes only for the remaining slot.
        alternatives = global_fits[1:2] + metric_fits[:1]
        alternatives.sort(key=lambda item: item[0], reverse=True)
        self.models = (
            global_fits[:1] + alternatives[:1]
            + local_fits[:1] + interaction_fits[:1]
        )
        self._use_metric = any(item[2] == 2.0 for item in self.models)
        if self.models:
            evidence = torch.tensor([item[0] for item in self.models],
                                    dtype=torch.double)
            temperature = max(1.0, math.log1p(y.numel()))
            self.weights = torch.softmax((evidence - evidence.max()) / temperature, dim=0)

    def _estimate_position_weights(self) -> torch.Tensor:
        """Returns regularized position relevance estimated from local contrasts."""
        n = self.x.shape[0]
        uniform = torch.ones(self.length, dtype=torch.double)
        if n < 3 or not bool(self.y.abs().max() > 0.0):
            return uniform

        # Nearby comparisons provide more interpretable credit than differences
        # between unrelated sequences. Divide credit over all changed positions
        # rather than attributing a large block's entire effect to each position.
        different = (
            self.x[:, None, :] != self.x[None, :, :]
        ).to(torch.double)
        distance = different.sum(-1)
        radius = max(1.0, math.sqrt(self.length))
        pair_weight = torch.triu(torch.exp(-distance / radius), diagonal=1)
        pair_weight.masked_fill_(distance == 0.0, 0.0)
        squared_change = (self.y[:, None] - self.y[None, :]).square()
        features = different.reshape(-1, self.length)
        mass = pair_weight.reshape(-1) @ features
        signal = (
            pair_weight * squared_change / distance.clamp_min(1.0)
        ).reshape(-1) @ features
        baseline = float(signal.sum() / mass.sum().clamp_min(1e-12))
        if not math.isfinite(baseline) or baseline <= 1e-12:
            return uniform

        # Correlated pairwise contrasts are not independent observations.
        # Pseudocount shrinkage and square-root tempering prevent a few lucky
        # changes from freezing the rest of the search space.
        prior = math.sqrt(n)
        relative = (signal + prior * baseline) / ((mass + prior) * baseline)
        weights = relative.clamp_min(1e-12).sqrt().clamp(0.25, 4.0)
        return weights * (self.length / weights.sum().clamp_min(1e-12))

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Returns double pairwise Hamming distances with bounded temporary memory."""
        result = torch.empty(a.shape[0], b.shape[0], dtype=torch.double)
        if not a.shape[0] or not b.shape[0]:
            return result
        chunk = max(1, 2000000 // max(1, b.shape[0] * a.shape[1]))
        for start in range(0, a.shape[0], chunk):
            result[start:start + chunk] = (
                a[start:start + chunk, None, :] != b[None, :, :]
            ).sum(-1, dtype=torch.double)
        return result

    def _statistics(self, a: torch.Tensor, b: torch.Tensor
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Position-aligned substring matches are categorical product kernels.
        # Computing them alongside Hamming distance avoids explicit feature maps
        # and remains linear in sequence length per pair.
        shape = (a.shape[0], b.shape[0])
        dist = torch.empty(shape, dtype=torch.double)
        motifs = torch.empty(shape, dtype=torch.double)
        weighted_dist = (
            torch.empty(shape, dtype=torch.double) if self._use_metric else dist
        )
        chunk = max(1, 2000000 // max(1, b.shape[0] * self.length))
        for start in range(0, a.shape[0], chunk):
            equal = a[start:start + chunk, None, :] == b[None, :, :]
            common = equal.sum(-1, dtype=torch.double)
            dist[start:start + chunk] = self.length - common
            if self._use_metric:
                weighted_common = equal.to(torch.double) @ self._position_weights
                weighted_dist[start:start + chunk] = (
                    self.length - weighted_common
                ).clamp(0.0, float(self.length))
            local = common / self.length
            if self.length >= 2:
                pairs = equal[..., :-1] & equal[..., 1:]
                local = pairs.sum(-1, dtype=torch.double) / (self.length - 1)
                if self.length >= 3:
                    gap = min(4, self.length) - 2
                    blocks = pairs[..., :-gap] & pairs[..., gap:]
                    longer = blocks.sum(-1, dtype=torch.double)
                    longer = longer / (self.length - gap - 1)
                    local = 0.5 * (local + longer)
            motifs[start:start + chunk] = local
        return dist, motifs, weighted_dist

    def _kernel(self, dist: torch.Tensor, ell: float,
                motifs: torch.Tensor, local_weight: float,
                weighted_dist: torch.Tensor) -> torch.Tensor:
        # Positive position weights preserve both the categorical RBF kernel
        # and the squared feature kernel. Relevance changes the metric, not the
        # interaction-capable nature of the surrogate.
        if local_weight == 2.0:
            dist = weighted_dist
            local_weight = 0.0
        # Each component is positive semidefinite and has unit diagonal.
        # Global interactions remain available when contiguous motifs are useless.
        similarity = (1.0 - dist / self.length).clamp(0.0, 1.0)
        if local_weight < 0.0:
            # Every call compares its first argument with the training set.
            # This is empirical feature centering, not arbitrary subtraction
            # from a kernel: the resulting normalized kernel remains PSD.
            row_mean = similarity.mean(1, keepdim=True)
            centered = (
                (1.0 + self._center_ridge) * similarity
                - row_mean - self._center_mean[None, :] + self._center_grand
            )
            row_diag = (
                1.0 - 2.0 * row_mean
                + self._center_grand + self._center_ridge
            ).clamp_min(1e-12)
            centered = centered / (
                row_diag * self._center_diag[None, :]
            ).sqrt()
            centered = centered.clamp(-1.0, 1.0)
            return (
                0.5 * torch.exp(-dist / ell)
                + 0.25 * centered + 0.25 * centered.square()
            )
        global_kernel = (
            0.75 * torch.exp(-dist / ell) + 0.25 * similarity.square()
        )
        return (1.0 - local_weight) * global_kernel + local_weight * motifs

    def _factor(self, K: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        eye = torch.eye(K.shape[0], dtype=torch.double)
        for jitter in (self.NOISE, 1e-3, 1e-2, 1e-1):
            try:
                chol, info = torch.linalg.cholesky_ex(K + jitter * eye)
                if int(info) == 0:
                    alpha = torch.cholesky_solve(self.y[:, None], chol).flatten()
                    if bool(torch.isfinite(alpha).all()):
                        return chol, alpha
            except RuntimeError:
                continue
        return None

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns predictive mean and latent variance, both in objective units."""
        x = x.detach().cpu().long().reshape(-1, self.length)
        m = x.shape[0]
        if not self.models:
            return (
                torch.full((m,), float(self.y_mean), dtype=torch.double),
                torch.full((m,), float(self.y_std) ** 2, dtype=torch.double),
            )

        dist, motifs, weighted_dist = self._statistics(x, self.x)
        means, variances = [], []
        for _, ell, local_weight, chol, alpha in self.models:
            kernel = self._kernel(dist, ell, motifs, local_weight, weighted_dist)
            try:
                projected = torch.linalg.solve_triangular(chol, kernel.t(), upper=False)
                means.append(kernel @ alpha)
                variances.append((1.0 - projected.square().sum(0)).clamp_min(1e-12))
            except RuntimeError:
                means.append(torch.zeros(m, dtype=torch.double))
                variances.append(torch.ones(m, dtype=torch.double))
        means = torch.stack(means)
        variances = torch.stack(variances)
        mean = (self.weights[:, None] * means).sum(0)
        # Include disagreement between plausible models, not just within-GP noise.
        variance = (self.weights[:, None] * (variances + means.square())).sum(0)
        variance = (variance - mean.square()).clamp_min(1e-12)
        return self.y_mean + self.y_std * mean, self.y_std.square() * variance

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns predictive mean and standard deviation for acquisition scoring."""
        mean, variance = self.predict(x)
        return mean, variance.clamp_min(1e-24).sqrt()

# BOLoop Logic

class BayesianOptimizationLoop:
    """Constrained BO with multiscale, acquisition-guided sequence search."""

    def __init__(self, eval_fn: Callable, bounds: torch.Tensor,
                 seq_length: int, num_states: int) -> None:
        """Initializes local optimizer state without making objective queries."""
        self.eval_fn = eval_fn
        self.bounds = bounds
        self.seq_length = seq_length
        self.num_states = num_states
        self.train_x = None
        self.train_y = None
        self.gen = torch.Generator().manual_seed(0)
        self._seen = set()
        self._step = 0
        self._stall = 0
        self._best = 0.0
        self._pool_size = min(1536, max(384, 12 * seq_length))
        self._refine = True
        self._parent_key = None
        self._parent_elite = None
        self._long_improvements = []

    def initialize_dataset(self, n_points: int) -> None:
        """Explicitly creates evaluated data and returns None; run never calls it."""
        self.train_x = self.eval_fn.sample_initial(n_points).long()
        self.train_y = self.eval_fn(self.train_x).reshape(-1, 1).to(torch.double)

    def _note_feasible(self, x: torch.Tensor) -> None:
        if self.allowed is not None and x.numel():
            self.allowed[x[:, :-1].reshape(-1), x[:, 1:].reshape(-1)] = True
            positions = torch.arange(self.seq_length).repeat(x.shape[0])
            self.support[positions, x.reshape(-1)] = True

    def _learn_allowed_transitions(self) -> None:
        # These are positive structural examples, not objective observations.
        self._structure_size = min(
            2048, max(128, 4 * self.seq_length, 8 * self.num_states)
        )
        self._structure = self.eval_fn.sample_initial(
            self._structure_size
        ).detach().cpu().long().reshape(-1, self.seq_length)
        v, L = self.num_states, self.seq_length
        self.allowed = None
        self.support = None
        # Avoid quadratic alphabet storage for unexpectedly large alphabets.
        if v * (v + L) <= 4000000:
            self.allowed = torch.zeros(v, v, dtype=torch.bool)
            self.support = torch.zeros(L, v, dtype=torch.bool)
        finite = torch.isfinite(self.train_y.flatten())
        self._note_feasible(torch.cat([self._structure, self.train_x[finite]]))

    def fit_surrogate(self) -> Surrogate:
        """Fits and returns an interaction surrogate using only finite scores."""
        return Surrogate(self.train_x, self.train_y)

    def _plateau(self) -> float:
        return min(1.0, self._stall / max(4.0, math.sqrt(self.seq_length)))

    def _wide_round(self) -> bool:
        # A larger mutation pool alone does not cause escape: acquisition can
        # keep selecting its nearest members. Reserve some high-UCB phases for
        # nonlocal search, but only after a sustained lack of improvement.
        period = max(3, int(math.ceil(math.log2(self.seq_length + 1))))
        return (
            self.seq_length > 1
            and self._stall >= period
            and self._step % period >= period - max(1, period // 3)
        )

    def get_acquisition(self, model: Surrogate) -> Callable[[torch.Tensor], torch.Tensor]:
        """Returns uncertainty-aware UCB weighted by learned feasibility."""
        period = max(3, int(math.ceil(math.log2(self.seq_length + 1))))
        beta = 0.75 + 1.5 * (self._step % period) / (period - 1)
        beta += 0.5 * self._plateau()
        finite = torch.isfinite(self.train_y.flatten())
        good = self.train_x[finite]
        bad = self.train_x[~finite]
        prior_feasible = (good.shape[0] + 1.0) / (self.train_x.shape[0] + 2.0)

        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, std = model.forward(x)
            value = mean.clamp(0.0, 1.0) + beta * std
            if bad.shape[0]:
                # Constraint violations are labels, never low objective scores.
                # Local kernel counts soften the structural filter when it misses
                # nonlocal constraints; distant candidates retain the global prior.
                ell = max(1.0, math.sqrt(self.seq_length))
                positive = torch.exp(-Surrogate._hamming(x, good) / ell).sum(1)
                negative = torch.exp(-Surrogate._hamming(x, bad) / ell).sum(1)
                probability = (2.0 * prior_feasible + positive) / (
                    2.0 + positive + negative
                )
                value = value * probability
            # Avoid deterministic first-row selection on exact acquisition ties.
            tie = torch.rand(x.shape[0], generator=self.gen, dtype=torch.double)
            return value + tie * (1e-10 * float(model.y_std))

        return acq

    def _parents(self, n: int) -> torch.Tensor:
        finite = torch.isfinite(self.train_y.flatten())
        x = self.train_x[finite]
        y = self.train_y.flatten()[finite]
        if not x.shape[0]:
            return self._structure[
                torch.randint(self._structure.shape[0], (n,), generator=self.gen)
            ].clone()
        k = min(x.shape[0], max(3, int(math.ceil(math.sqrt(x.shape[0])))))
        key = (self._step, x.shape[0])
        if self._parent_key != key:
            # Keep strong exploitative parents, but do not let a cloud of
            # neighboring plateau points occupy the entire breeding archive.
            permutation = torch.randperm(x.shape[0], generator=self.gen)
            ranking = torch.argsort(y[permutation], descending=True, stable=True)
            order = permutation[ranking]
            selected = order[:max(1, k // 2)].tolist()
            distance = Surrogate._hamming(x, x[selected]).min(1).values
            scale = max(float(y.std(unbiased=False)), 1e-12)
            quality = torch.exp((y - y.max()) / scale)
            radius = max(1.0, math.sqrt(self.seq_length))
            while len(selected) < k:
                novelty = -torch.expm1(-distance / radius)
                merit = quality * novelty
                merit[selected] = -1.0
                index = int(merit.argmax())
                selected.append(index)
                distance = torch.minimum(
                    distance,
                    Surrogate._hamming(x, x[index:index + 1]).flatten(),
                )
            self._parent_elite = x[selected]
            self._parent_key = key

        elite = self._parent_elite
        parents = elite[torch.randint(k, (n,), generator=self.gen)].clone()
        escape = torch.rand(n, generator=self.gen, dtype=torch.double)
        rows = torch.nonzero(escape < 0.15 + 0.25 * self._plateau()).flatten()
        if rows.numel():
            parents[rows] = x[
                torch.randint(x.shape[0], (rows.numel(),), generator=self.gen)
            ]
        return parents

    def _point_mutate(self, parents: torch.Tensor, wide: bool = True) -> torch.Tensor:
        cand = parents.clone()
        n, L = cand.shape
        if not n:
            return cand
        edits = torch.randint(1, min(3, L) + 1, (n,), generator=self.gen)
        radius = min(L, max(1, int(math.ceil(math.sqrt(L)))))
        if wide and radius > 3:
            selected = torch.rand(n, generator=self.gen, dtype=torch.double)
            rows = torch.nonzero(selected < 0.35 * self._plateau()).flatten()
            if rows.numel():
                edits[rows] = torch.randint(
                    1, radius + 1, (rows.numel(),), generator=self.gen
                )
        for e in range(int(edits.max())):
            rows = torch.nonzero(edits > e).flatten()
            pos = torch.randint(L, (rows.numel(),), generator=self.gen)
            if self.allowed is None:
                donors = torch.randint(
                    self._structure.shape[0], (rows.numel(),), generator=self.gen
                )
                cand[rows, pos] = self._structure[donors, pos]
                continue
            options = self.support[pos].clone()
            left = pos > 0
            right = pos + 1 < L
            if bool(left.any()):
                options[left] &= self.allowed[cand[rows[left], pos[left] - 1]]
            if bool(right.any()):
                options[right] &= self.allowed[:, cand[rows[right], pos[right] + 1]].t()
            options[torch.arange(rows.numel()), cand[rows, pos]] = False
            possible = options.any(1)
            # Uniform among compatible alternatives, without rejection sampling.
            draws = torch.rand(options.shape, generator=self.gen, dtype=torch.double)
            tokens = draws.masked_fill(~options, -1.0).argmax(1)
            cand[rows[possible], pos[possible]] = tokens[possible]
        return cand

    def _filter(self, cand: torch.Tensor) -> torch.Tensor:
        if not cand.shape[0]:
            return cand
        if self.allowed is not None:
            valid = self.allowed[cand[:, :-1], cand[:, 1:]].all(1)
            valid &= self.support[torch.arange(self.seq_length), cand].all(1)
            cand = cand[valid]
        # Byte keys avoid an expensive candidate-by-observation-by-position array.
        keep, local = [], set()
        for i, row in enumerate(cand.numpy()):
            key = row.tobytes()
            if key not in self._seen and key not in local:
                local.add(key)
                keep.append(i)
        if not keep:
            return cand[:0]
        return cand[torch.tensor(keep, dtype=torch.long)]

    def _block_mutate(self, parents: torch.Tensor, donors: torch.Tensor,
                      wide: bool) -> torch.Tensor:
        # Feasible donor interiors preserve interacting structure. Move the two
        # cuts to compatible boundaries instead of discarding most crossovers.
        n, L = parents.shape
        if not n:
            return parents.clone()
        if L == 1:
            return self._point_mutate(parents, wide=False)

        maximum = L - 1
        minimum = min(maximum, max(1, int(math.ceil(math.sqrt(L))))) if wide else 1
        draws = torch.rand(n, generator=self.gen, dtype=torch.double)
        lengths = torch.exp(
            math.log(minimum)
            + draws * (math.log(maximum + 1) - math.log(minimum))
        ).long().clamp(minimum, maximum)
        start = (
            torch.rand(n, generator=self.gen, dtype=torch.double)
            * (L - lengths + 1)
        ).long()
        end = start + lengths
        positions = torch.arange(L)[None, :]
        possible = torch.ones(n, dtype=torch.bool)

        if self.allowed is not None:
            left_ok = torch.ones((n, L), dtype=torch.bool)
            left_ok[:, 1:] = self.allowed[parents[:, :-1], donors[:, 1:]]
            left_cost = (positions - start[:, None]).abs()
            start = left_cost.masked_fill(~left_ok, L + 1).argmin(1)

            right_ok = torch.ones((n, L), dtype=torch.bool)
            right_ok[:, :-1] = self.allowed[donors[:, :-1], parents[:, 1:]]
            ends = positions + 1
            right_ok &= ends > start[:, None]
            # Keep a parental contribution rather than replacing the entire
            # sequence with an unevaluated structural example.
            right_ok[:, -1] &= start > 0
            possible = right_ok.any(1)
            target_end = (start + lengths).clamp_max(L)
            right_cost = (ends - target_end[:, None]).abs()
            end = right_cost.masked_fill(~right_ok, L + 1).argmin(1) + 1

        segment = (
            (positions >= start[:, None])
            & (positions < end[:, None])
            & possible[:, None]
        )
        return torch.where(segment, donors, parents)

    def _linked_mutate(self, parents: torch.Tensor,
                       donors: torch.Tensor) -> torch.Tensor:
        """Returns multi-block recombinations bounded by parental agreements."""
        n, L = parents.shape
        if not n or L == 1:
            return self._point_mutate(parents, wide=False)

        different = parents != donors
        starts = different.clone()
        starts[:, 1:] &= ~different[:, :-1]
        block_id = starts.long().cumsum(1) - 1
        counts = starts.sum(1)
        valid = torch.arange(L)[None, :] < counts[:, None]

        # A disagreement run is bounded by equal parental tokens. Exchanging
        # any subset of complete runs therefore preserves adjacent transitions,
        # while permitting coordinated changes at distant positions.
        draws = torch.rand((n, L), generator=self.gen, dtype=torch.double)
        fraction = torch.rand((n, 1), generator=self.gen, dtype=torch.double)
        if not self._wide_round():
            # Uniform exchange fractions usually replace many independent runs.
            # A log-scale prior gives small coordinated moves more opportunity
            # without removing large moves or altering dedicated escape rounds.
            count = counts.clamp_min(2).to(torch.double)[:, None]
            fraction = torch.expm1(fraction * count.log()) / (count - 1.0)
        exchange = (draws < fraction) & valid
        first = draws.masked_fill(~valid, math.inf).argmin(1)
        last = draws.masked_fill(~valid, -math.inf).argmax(1)
        rows = torch.arange(n)

        # Keep a genuine contribution from both parents whenever possible.
        # In particular, do not turn structural donors into random queries.
        exchange[rows, first] = True
        exchange[rows, last] = False
        take = exchange.gather(1, block_id.clamp_min(0)) & different
        result = torch.where(take, donors, parents)

        fallback = counts < 2
        if bool(fallback.any()):
            result[fallback] = self._block_mutate(
                parents[fallback], donors[fallback], wide=False
            )
        return result

    def _contrast_mutate(self, parents: torch.Tensor) -> torch.Tensor:
        """Returns transferred and backcrossed edits from local improving contrasts."""
        n = parents.shape[0]
        finite = torch.isfinite(self.train_y.flatten())
        known = self.train_x[finite]
        scores = self.train_y.flatten()[finite]
        if n == 0 or scores.numel() < 2:
            return parents[:0]
        if not bool(scores.max() > scores.min()):
            return parents[:0]

        # Nearby strictly improving comparisons are useful proposal templates,
        # not causal labels. Restricting each destination to its nearest worse
        # observations avoids treating arbitrary long-range differences as edits.
        distance = Surrogate._hamming(known, known)
        gain = scores[:, None] - scores[None, :]
        improving = (gain > 0.0) & (distance > 0.0)
        nearest = distance.masked_fill(~improving, math.inf).min(1).values
        radius = max(1.0, math.sqrt(self.seq_length))
        edges = torch.nonzero(
            improving
            & (distance <= nearest[:, None])
            & (distance <= radius)
        )
        if not edges.shape[0]:
            return parents[:0]

        target_index, source_index = edges[:, 0], edges[:, 1]
        lengths = distance[target_index, source_index].clamp_min(1.0)
        weights = (
            gain[target_index, source_index] / lengths
        ).clamp_min(0.0).sqrt() * torch.exp(-lengths / radius)
        if not bool(torch.isfinite(weights).all()) or float(weights.sum()) <= 0.0:
            return parents[:0]

        sampled = torch.multinomial(
            weights, n, replacement=True, generator=self.gen
        )
        winners = known[target_index[sampled]]
        sources = known[source_index[sampled]]
        changed = winners != sources

        # Transfer the complete edit only into compatible categorical contexts.
        # Already-installed parts are allowed, but a third token is not silently
        # overwritten. The acquisition must still judge context-dependent effects.
        compatible = (
            ~changed | (parents == sources) | (parents == winners)
        ).all(1)
        result = torch.where(
            changed & compatible[:, None], winners, parents
        )

        # A successful multi-position move may carry neutral or harmful edits.
        # Backcrossing its endpoints exposes smaller successful building blocks
        # and supplies informative local contrasts for the GP's relevance metric.
        split = (n + 1) // 2
        if split < n:
            high = winners[split:]
            low = sources[split:]
            difference = changed[split:]
            draws = torch.rand(
                difference.shape, generator=self.gen, dtype=torch.double
            )
            fraction = torch.rand(
                (n - split, 1), generator=self.gen, dtype=torch.double
            )
            restore = (draws < fraction) & difference
            first = draws.masked_fill(~difference, math.inf).argmin(1)
            last = draws.masked_fill(~difference, -math.inf).argmax(1)
            rows = torch.arange(n - split)
            restore[rows, first] = True
            restore[rows, last] = False
            result[split:] = torch.where(restore, low, high)

        # Structural filtering and observed-point deduplication happen centrally.
        return result

    def _remember_long_improvement(self, point: torch.Tensor,
                                   value: float) -> None:
        """Records a nonlocal new best and its nearest feasible reference."""
        # The new observation has already been appended. Compare only against
        # earlier feasible observations, never against itself or a violation.
        previous_y = self.train_y[:-1].flatten()
        finite = torch.isfinite(previous_y)
        previous_x = self.train_x[:-1][finite]
        previous_y = previous_y[finite]
        if not previous_x.shape[0]:
            return

        distance = Surrogate._hamming(point, previous_x).flatten()
        nearest = float(distance.min())
        if nearest <= max(1.0, math.sqrt(self.seq_length)):
            return

        # A nearest reference is a measured contrast, not a causal explanation.
        # Prefer the stronger reference on distance ties to avoid crediting a
        # large score difference to an arbitrary poor observation.
        tied = torch.nonzero(distance == nearest).flatten()
        index = int(tied[previous_y[tied].argmax()])
        self._long_improvements.append((
            previous_x[index].clone(),
            point[0].clone(),
            float(previous_y[index]),
            value,
        ))

    def _bridge_candidates(self, n: int) -> torch.Tensor:
        """Returns complementary structured backcrosses of nonlocal discoveries."""
        if n <= 0 or not self._long_improvements:
            return self.train_x[:0]

        sources = torch.stack([item[0] for item in self._long_improvements])
        winners = torch.stack([item[1] for item in self._long_improvements])
        low_y = torch.tensor(
            [item[2] for item in self._long_improvements], dtype=torch.double
        )
        high_y = torch.tensor(
            [item[3] for item in self._long_improvements], dtype=torch.double
        )
        edits = (sources != winners).sum(1, dtype=torch.double)

        observed = self.train_y.flatten()
        observed = observed[torch.isfinite(observed)]
        scale = (
            float(observed.std(unbiased=False))
            if observed.numel() > 1 else 1.0
        )
        scale = max(scale, 1e-12)

        # Favor strong endpoints and efficient improvements without discarding
        # larger successful edits. Retain the original comparison even after
        # later short contrasts appear: its remaining edits are still unresolved.
        weights = (
            (high_y - low_y).clamp_min(0.0) / edits.clamp_min(1.0)
        ).sqrt()
        weights *= torch.exp((high_y - high_y.max()) / scale)
        if not bool(torch.isfinite(weights).all()) or float(weights.sum()) <= 0.0:
            return self.train_x[:0]

        count = (n + 1) // 2
        selected = torch.multinomial(
            weights, count, replacement=True, generator=self.gen
        )
        high = winners[selected]
        low = sources[selected]

        # Agreement-bounded disagreement runs retain local feasible structure.
        # Log-scale exchange fractions examine both small and substantial edits.
        # Complementary children test both sides of each decomposition; neither
        # receives an objective label until actually selected and evaluated.
        children = self._linked_mutate(high, low)
        complementary = torch.where(children != high, high, low)
        return torch.cat([children, complementary])[:n]

    def _candidates(self) -> torch.Tensor:
        n, L = self._pool_size, self.seq_length
        wide = self._wide_round()
        parents = self._parents(n)
        n_local = n // 4 if wide else n // 2
        n_cross = 5 * n // 8 if wide else 3 * n // 8
        local = self._point_mutate(parents[:n_local])
        cross = parents[n_local:n_local + n_cross].clone()
        donors = self._parents(n_cross)
        split = n_cross // 2
        free_probability = torch.full(
            (n_cross,), 0.35 + 0.4 * self._plateau(), dtype=torch.double
        )
        # Multi-block crossover primarily combines evaluated lineages.
        # Ordinary block moves retain more structural donors for discovery.
        free_probability[split:] *= 0.5
        free = torch.rand(n_cross, generator=self.gen, dtype=torch.double)
        rows = torch.nonzero(free < free_probability).flatten()
        if rows.numel():
            donors[rows] = self._structure[
                torch.randint(self._structure.shape[0], (rows.numel(),), generator=self.gen)
            ]

        cross = torch.cat([
            self._block_mutate(cross[:split], donors[:split], wide=wide),
            self._linked_mutate(cross[split:], donors[split:]),
        ])

        # Swaps provide moves for composition-constrained spaces where every
        # single substitution can be infeasible.
        swaps = parents[n_local + n_cross:].clone()
        rows = torch.arange(swaps.shape[0])
        rounds = 1 + int(self._plateau() * math.log2(L + 1) / 2)
        for _ in range(rounds):
            positions = torch.randint(L, (swaps.shape[0], 2), generator=self.gen)
            a, b = positions[:, 0], positions[:, 1]
            saved = swaps[rows, a].clone()
            swaps[rows, a] = swaps[rows, b]
            swaps[rows, b] = saved
        # Supplement rather than replace the original mutation operators.
        # Leave escape rounds untouched, and bound the extra acquisition work
        # by the same pool size that the runtime controller already reduces.
        contrast = parents[:0]
        bridges = parents[:0]
        if not wide:
            contrast = self._contrast_mutate(
                self._parents(max(1, n // 4))
            )
            # Supplement the existing operators only after an observed nonlocal
            # discovery. Dedicated escape rounds and their novelty rule remain
            # unchanged, and the extra work follows the runtime-controlled pool.
            bridges = self._bridge_candidates(max(1, n // 8))
        cand = self._filter(torch.cat([local, cross, swaps, contrast, bridges]))
        if wide and cand.shape[0]:
            finite = torch.isfinite(self.train_y.flatten())
            known = self.train_x[finite]
            if known.shape[0]:
                novelty = Surrogate._hamming(cand, known).min(1).values
                radius = max(2, int(math.ceil(math.sqrt(L))))
                # Adapt to restricted feasible spaces instead of demanding an
                # unattainable radius. Selection within this pool still uses UCB.
                cutoff = min(float(radius), float(novelty.max()))
                cand = cand[novelty >= cutoff]
        return cand

    def _fallback_candidates(self) -> torch.Tensor:
        # Rescue only: free samples are not evaluated for initialization.
        for _ in range(3):
            candidates = self._filter(self._structure)
            if candidates.shape[0]:
                return candidates
            self._structure_size += max(64, self._structure_size // 2)
            self._structure = self.eval_fn.sample_initial(
                self._structure_size
            ).detach().cpu().long().reshape(-1, self.seq_length)
            self._note_feasible(self._structure)
        return self._filter(self._structure)

    def optimize_and_query(self, acq_function: Callable[[torch.Tensor], torch.Tensor]) -> bool:
        """Makes one new objective query, returning False only if no unseen candidate exists."""
        cand = self._candidates()
        if not cand.shape[0]:
            cand = self._fallback_candidates()
        if not cand.shape[0]:
            return False
        with torch.no_grad():
            values = acq_function(cand)
            index = int(values.argmax())
            best, best_acq = cand[index], float(values[index])
            if self._refine and not self._wide_round():
                # Preserve the novelty constraint on escape rounds. Otherwise,
                # use a second generation to optimize the acquisition locally.
                k = min(8, cand.shape[0])
                elite = cand[torch.topk(values, k).indices]
                count = max(32, self._pool_size // 4)
                parents = elite[torch.randint(k, (count,), generator=self.gen)]
                if self._plateau() < 1.0:
                    children = self._filter(self._point_mutate(parents, wide=False))
                else:
                    # Once substitutions stall, acquisition optimization should
                    # also search coordinated moves. Keep half the refinement
                    # budget local, and recombine the rest with feasible parents.
                    n_point = count // 2
                    n_block = (count - n_point) // 2
                    donors = self._parents(count - n_point)
                    children = self._filter(torch.cat([
                        self._point_mutate(parents[:n_point], wide=False),
                        self._block_mutate(
                            parents[n_point:n_point + n_block],
                            donors[:n_block],
                            wide=False,
                        ),
                        self._linked_mutate(
                            parents[n_point + n_block:],
                            donors[n_block:],
                        ),
                    ]))
                if children.shape[0]:
                    child_values = acq_function(children)
                    j = int(child_values.argmax())
                    if float(child_values[j]) > best_acq:
                        best = children[j]
            point = best.unsqueeze(0).clone()

        result = self.eval_fn(point).detach().cpu().reshape(1, 1).to(torch.double)
        self._seen.add(point[0].numpy().tobytes())
        self.train_x = torch.cat([self.train_x, point])
        self.train_y = torch.cat([self.train_y, result])
        value = float(result[0, 0])
        self._stall += 1
        if math.isfinite(value):
            self._note_feasible(point)
            if value > self._best:
                self._remember_long_improvement(point, value)
                self._best = value
                self._stall = 0
        return True

    def run(self, iterations: int) -> float:
        """Runs one query per iteration and returns the best finite observed score."""
        if self.train_x is None or self.train_y is None:
            return 0.0
        started = time.monotonic()
        previous_threads = torch.get_num_threads()
        try:
            # Tiny exact GPs are usually slower with a large BLAS thread pool.
            if previous_threads != 1:
                torch.set_num_threads(1)
            with torch.no_grad():
                self.train_x = self.train_x.detach().cpu().long()
                self.train_y = self.train_y.detach().cpu().reshape(-1, 1).to(torch.double)
                finite_y = self.train_y.flatten()
                finite_y = finite_y[torch.isfinite(finite_y)]
                self._best = float(finite_y.max()) if finite_y.numel() else 0.0
                self._seen = {row.tobytes() for row in self.train_x.numpy()}
                self._stall = 0
                self._long_improvements = []
                self._learn_allowed_transitions()
                base_pool = min(1536, max(384, 12 * self.seq_length))
                base_pool = min(base_pool, max(64, 262144 // max(1, self.num_states)))
                model = None
                for step in range(max(0, int(iterations))):
                    self._step = step
                    elapsed = time.monotonic() - started
                    # Reduce search computation, never increase the query budget.
                    self._pool_size = base_pool
                    self._refine = elapsed < 40.0
                    if elapsed > 35.0:
                        self._pool_size = min(base_pool, 128)
                    if elapsed > 48.0:
                        self._pool_size = 32
                    if model is None or elapsed < 48.0:
                        model = self.fit_surrogate()
                    if not self.optimize_and_query(self.get_acquisition(model)):
                        break
                return float(self._best)
        finally:
            if previous_threads != 1:
                torch.set_num_threads(previous_threads)

# Imported by the evaluation harness; no module-level execution is needed.
