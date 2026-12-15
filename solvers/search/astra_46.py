import math
from typing import Callable, Optional, Tuple

import torch

# Surrogate Model Logic

class Surrogate:
    """Small GP ensemble for the objective, with a separate feasibility model."""

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Fits objective and feasibility models from observations and returns None."""
        self.all_x = train_x.detach().to(device="cpu", dtype=torch.long)
        values = train_y.detach().reshape(-1).to(device="cpu", dtype=torch.double)
        finite = torch.isfinite(values)
        self.x = self.all_x[finite]
        y = values[finite]
        self.length = max(1, self.all_x.shape[1])
        self.y_mean = float(y.mean()) if y.numel() else 0.0
        scale = float(y.std(unbiased=False)) if y.numel() > 1 else 0.0
        self.y_std = scale if scale > 1e-12 else 1.0
        self.y = (y - self.y_mean) / self.y_std
        self.models = []
        self.weights = torch.empty(0, dtype=torch.double)
        self.relevance = None

        if y.numel():
            distances = self._hamming(self.x, self.x)
            scales = sorted({
                max(1.0, self.length ** power)
                for power in (0.0, 0.25, 0.5, 0.75, 1.0)
            })
            widths = []
            width = 2
            max_width = min(
                self.length, max(2, int(math.ceil(math.sqrt(self.length))))
            )
            while width <= max_width:
                widths.append(width)
                width *= 2

            local_kernels = self._local_kernels(self.x, self.x, widths)
            specifications = [
                (ell, pair_weight, 0)
                for ell in scales
                for pair_weight in (0.0, 0.5)
            ]
            specifications.extend(
                (float(self.length), pair_weight, width)
                for width in widths
                for pair_weight in (0.0, 0.5)
            )
            # Nearby contrasts can identify neutral coordinates that otherwise
            # dilute sparse interactions. Keep the ordinary kernels as a hedge
            # against confounded or insufficient relevance evidence.
            self.relevance = self._contrast_relevance(distances)
            weighted_distances = None
            if self.relevance is not None:
                weighted_distances = self._weighted_hamming(self.x, self.x)
                # A negative width denotes a relevance-weighted global kernel,
                # not a substring width.
                specifications.extend((ell, 0.5, -1) for ell in scales)

            agreement_squared = (1.0 - distances / self.length).square()
            fits = []
            for ell, pair_weight, width in specifications:
                if width > 0:
                    # Include local specialists as well as global/local
                    # mixtures. Sparse motif effects can otherwise be diluted
                    # by agreement at many unrelated positions.
                    kernel = (
                        (1.0 - pair_weight) * local_kernels[width]
                        + pair_weight * agreement_squared
                    )
                elif width < 0:
                    kernel = self._kernel(
                        weighted_distances, ell, pair_weight
                    )
                else:
                    kernel = self._kernel(distances, ell, pair_weight)

                # A nugget can absorb unresolved high-order interactions rather
                # than forcing an excessively short interpolation length scale.
                for noise in (1e-3, 3e-2, 1e-1):
                    fit = self._factor(kernel, self.y, noise=noise)
                    if fit is None:
                        continue
                    chol, alpha = fit
                    evidence = (
                        -0.5 * (self.y @ alpha)
                        - torch.log(torch.diagonal(chol)).sum()
                    )
                    if torch.isfinite(evidence):
                        fits.append(
                            (
                                float(evidence), ell, pair_weight,
                                width, chol, alpha,
                            )
                        )

            if fits:
                fits.sort(key=lambda item: item[0], reverse=True)
                selected = []
                used = set()
                adaptive_used = False
                for item in fits:
                    specification = item[1:4]
                    adaptive = item[3] < 0
                    if specification in used or (adaptive and adaptive_used):
                        continue
                    used.add(specification)
                    adaptive_used = adaptive_used or adaptive
                    selected.append(item)
                    if len(selected) == 3:
                        break
                self.models = [item[1:] for item in selected]
                evidence = torch.tensor(
                    [item[0] for item in selected], dtype=torch.double
                )
                # Retain uncertainty about the interaction geometry without
                # filling the ensemble with noise variants of one kernel.
                weights = torch.softmax((evidence - evidence.max()) / 2.0, dim=0)
                self.weights = 0.95 * weights + 0.05 / len(selected)

                # Relevance was estimated using these same labels. Its marginal
                # likelihood is therefore optimistic: retain at least half the
                # mass on kernels whose geometry was not learned from scores.
                if len(selected) > 1:
                    for index, item in enumerate(selected):
                        if item[3] < 0 and float(self.weights[index]) > 0.5:
                            remainder = (
                                1.0 - self.weights[index]
                            ).clamp_min(1e-12)
                            self.weights = self.weights * (0.5 / remainder)
                            self.weights[index] = 0.5

        self.constraint = None
        if finite.numel() and (~finite).any():
            distances = self._hamming(self.all_x, self.all_x)
            if finite.any():
                nearest = distances[~finite][:, finite].min(dim=1).values
                ell = max(1.0, float(nearest.median()))
            else:
                ell = max(1.0, math.sqrt(self.length))
            prior = (int(finite.sum()) + 1.0) / (finite.numel() + 2.0)
            labels = finite.to(dtype=torch.double)
            fit = self._factor(
                torch.exp(-distances / ell), labels - prior, noise=0.05
            )
            if fit is not None:
                self.constraint = (ell, prior, fit[1])

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Returns pairwise Hamming distances without a large 3-D allocation."""
        result = torch.empty((a.shape[0], b.shape[0]), dtype=torch.double)
        for start in range(0, a.shape[0], 128):
            result[start:start + 128] = (
                a[start:start + 128, None, :] != b[None, :, :]
            ).sum(dim=-1, dtype=torch.double)
        return result

    def _contrast_relevance(
        self, distances: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Returns shrunk coordinate relevance, or None without useful evidence."""
        count = self.x.shape[0]
        if count < 4 or float(self.y.square().sum()) <= 1e-12:
            return None

        nearest_distances = distances.clone()
        nearest_distances.fill_diagonal_(float("inf"))
        neighbor_count = min(
            count - 1, max(1, int(math.ceil(math.log2(count))))
        )
        neighbors = torch.topk(
            nearest_distances,
            k=neighbor_count,
            dim=1,
            largest=False,
        ).indices
        first = torch.arange(count)[:, None].expand_as(neighbors).reshape(-1)
        second = neighbors.reshape(-1)

        # Count each unordered comparison once. Nearby pairs reduce, but do not
        # eliminate, confounding between simultaneously changed coordinates.
        pair_ids = torch.unique(
            torch.minimum(first, second) * count
            + torch.maximum(first, second)
        )
        first = pair_ids // count
        second = pair_ids % count
        gaps = distances[first, second]
        valid = gaps > 0.0
        first, second, gaps = first[valid], second[valid], gaps[valid]
        if gaps.numel() == 0:
            return None

        squared_changes = (self.y[first] - self.y[second]).square()
        if float(squared_changes.sum()) <= 1e-12:
            return None

        # Fit a regularized local variogram, not an additive objective model.
        # Squared increments can expose relevance even when signed effects
        # cancel because of interactions. Tied pairs remain in the regression.
        root_gap = gaps.sqrt()
        design = (
            self.x[first] != self.x[second]
        ).to(dtype=torch.double) / root_gap[:, None]
        baseline = (
            squared_changes.sum() / gaps.sum().clamp_min(1.0)
        ).clamp_min(1e-12)
        target = squared_changes / (baseline * root_gap)

        gram = design.t() @ design
        # Pair comparisons are dependent. The number of observations, rather
        # than the much larger number of pairs, controls effective complexity.
        effective_support = max(1, min(self.length, count - 1))
        regularization = design.shape[0] / float(effective_support)
        rhs = (
            design.t() @ target
            + regularization
            * torch.ones(self.length, dtype=torch.double)
        )
        fit = self._factor(gram, rhs, noise=regularization)
        if fit is None:
            return None

        raw = fit[1].clamp_min(0.0)
        average = raw.mean()
        if not bool(torch.isfinite(average)) or float(average) <= 1e-12:
            return None

        # Positive weights preserve a PSD sequence kernel. The uniform floor
        # prevents apparent neutrality from permanently suppressing exploration.
        relevance = 0.25 + 0.75 * raw / average
        if float(relevance.max() - relevance.min()) <= 1e-6:
            return None
        return relevance

    def _weighted_hamming(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        """Returns pairwise relevance-weighted Hamming distances."""
        if self.relevance is None:
            return self._hamming(a, b)
        result = torch.empty(
            (a.shape[0], b.shape[0]), dtype=torch.double
        )
        for start in range(0, a.shape[0], 128):
            # Convert equality indicators, never categorical token indices.
            different = (
                a[start:start + 128, None, :] != b[None, :, :]
            ).to(dtype=torch.double)
            result[start:start + 128] = different @ self.relevance
        return result

    @staticmethod
    def _local_kernels(
        a: torch.Tensor, b: torch.Tensor, widths
    ):
        # Each aligned substring match is a categorical equality kernel.
        # Averaging these gives a PSD interaction kernel with unit diagonal.
        widths = sorted(set(widths))
        kernels = {
            width: torch.empty(
                (a.shape[0], b.shape[0]), dtype=torch.double
            )
            for width in widths
        }
        if not widths:
            return kernels

        for start in range(0, a.shape[0], 128):
            matches = a[start:start + 128, None, :] == b[None, :, :]
            current_width = 1
            for width in widths:
                # Widths are powers of two. Reusing shorter matches keeps
                # computation linear in sequence length per kernel scale.
                while current_width < width:
                    matches = (
                        matches[:, :, :-current_width]
                        & matches[:, :, current_width:]
                    )
                    current_width *= 2
                kernels[width][start:start + 128] = (
                    matches.sum(dim=-1, dtype=torch.double)
                    / matches.shape[-1]
                )
        return kernels

    def _kernel(
        self, distances: torch.Tensor, ell: float, pair_weight: float
    ) -> torch.Tensor:
        # Squared categorical agreement is a PSD kernel containing interactions
        # between every pair of positions, without enumerating position pairs.
        agreement = 1.0 - distances / self.length
        return (
            (1.0 - pair_weight) * torch.exp(-distances / ell)
            + pair_weight * agreement.square()
        )

    @staticmethod
    def _factor(
        kernel: torch.Tensor, target: torch.Tensor, noise: float = 1e-3
    ):
        eye = torch.eye(kernel.shape[0], dtype=torch.double)
        for jitter in (noise, 10.0 * noise, 100.0 * noise):
            try:
                chol, info = torch.linalg.cholesky_ex(kernel + jitter * eye)
                if int(info) != 0:
                    continue
                alpha = torch.cholesky_solve(
                    target.unsqueeze(-1), chol
                ).squeeze(-1)
                if torch.isfinite(chol).all() and torch.isfinite(alpha).all():
                    return chol, alpha
            except RuntimeError:
                continue
        return None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns predictive mean and variance, each of shape (M,), in score units."""
        x = x.detach().to(device="cpu", dtype=torch.long).reshape(-1, self.length)
        if not self.models:
            return (
                torch.full((x.shape[0],), self.y_mean, dtype=torch.double),
                torch.full((x.shape[0],), self.y_std ** 2, dtype=torch.double),
            )

        distances = self._hamming(x, self.x)
        widths = [item[2] for item in self.models if item[2] > 0]
        local_kernels = self._local_kernels(x, self.x, widths)
        weighted_distances = None
        if any(item[2] < 0 for item in self.models):
            weighted_distances = self._weighted_hamming(x, self.x)
        means, variances = [], []
        for ell, pair_weight, width, chol, alpha in self.models:
            if width > 0:
                cross = (
                    (1.0 - pair_weight) * local_kernels[width]
                    + pair_weight * (1.0 - distances / self.length).square()
                )
            elif width < 0:
                cross = self._kernel(
                    weighted_distances, ell, pair_weight
                )
            else:
                cross = self._kernel(distances, ell, pair_weight)
            try:
                projected = torch.linalg.solve_triangular(
                    chol, cross.t(), upper=False
                )
                mean = cross @ alpha
                variance = (1.0 - projected.square().sum(dim=0)).clamp_min(1e-10)
                if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
                    raise RuntimeError("Nonfinite GP prediction")
            except RuntimeError:
                mean = torch.zeros(x.shape[0], dtype=torch.double)
                variance = torch.ones(x.shape[0], dtype=torch.double)
            means.append(mean)
            variances.append(variance)

        means = torch.stack(means)
        variances = torch.stack(variances)
        weights = self.weights[:, None]
        mean = (weights * means).sum(dim=0)
        # Include disagreement between kernels, not only conditional GP variance.
        variance = (
            weights * (variances + (means - mean[None, :]).square())
        ).sum(dim=0)
        return (
            self.y_mean + self.y_std * mean,
            (self.y_std ** 2 * variance).clamp_min(1e-12),
        )

    def feasibility(self, x: torch.Tensor) -> torch.Tensor:
        """Returns approximate feasibility probabilities of shape (M,)."""
        x = x.detach().to(device="cpu", dtype=torch.long).reshape(-1, self.length)
        if self.constraint is None:
            return torch.ones(x.shape[0], dtype=torch.double)
        ell, prior, alpha = self.constraint
        cross = torch.exp(-self._hamming(x, self.all_x) / ell)
        probabilities = prior + cross @ alpha
        return torch.nan_to_num(
            probabilities, nan=prior, posinf=1.0, neginf=0.02
        ).clamp(0.02, 1.0)

# BOLoop Logic

class BayesianOptimizationLoop:
    """Constrained BO using conditional mutations and multi-scale recombination."""

    def __init__(
        self,
        eval_fn: Callable[[torch.Tensor], torch.Tensor],
        bounds: torch.Tensor,
        seq_length: int,
        num_states: int,
    ) -> None:
        """Stores the objective and domain, initializes local state, and returns None."""
        self.eval_fn = eval_fn
        self.bounds = bounds
        self.seq_length = int(seq_length)
        self.num_states = int(num_states)
        self.train_x = None
        self.train_y = None
        self.gen = torch.Generator(device="cpu").manual_seed(0)
        self._seen = set()
        self._stall = 0
        self._step = 0

    def initialize_dataset(self, n_points: int) -> None:
        """Explicitly evaluates an initial dataset and returns None; run never calls it."""
        self.train_x = self.eval_fn.sample_initial(n_points).to(dtype=torch.long)
        self.train_y = self.eval_fn(self.train_x).reshape(-1, 1).to(dtype=torch.double)

    def _learn_allowed_transitions(self) -> None:
        # Free feasible samples provide structural evidence and segment donors,
        # not objective labels.
        n_structure = max(
            64,
            min(
                1024,
                int(math.ceil(
                    8.0 * self.num_states * math.log1p(self.seq_length)
                )),
            ),
        )
        samples = self.eval_fn.sample_initial(n_structure).detach().to(
            device="cpu", dtype=torch.long
        )
        finite = torch.isfinite(self.train_y.reshape(-1))
        self.structure = torch.unique(
            torch.cat([samples, self.train_x[finite]], dim=0), dim=0
        )

        L, v = self.seq_length, self.num_states
        # Bound auxiliary memory for unusually large alphabets. Matched
        # recombination remains available without dense transition tables.
        self.allowed = (
            torch.zeros((v, v), dtype=torch.bool)
            if v * v <= 2_000_000 else None
        )
        self.position_allowed = (
            torch.zeros((L, v), dtype=torch.bool)
            if self.allowed is not None else None
        )
        self.edge_allowed = (
            torch.zeros((max(0, L - 1), v, v), dtype=torch.bool)
            if self.allowed is not None and L * v * v <= 2_000_000 else None
        )
        self._register_feasible(self.structure)

    def _register_feasible(self, x: torch.Tensor) -> None:
        if self.allowed is None or x.shape[0] == 0:
            return
        positions = torch.arange(self.seq_length)[None, :].expand(x.shape[0], -1)
        self.position_allowed[positions.reshape(-1), x.reshape(-1)] = True
        if self.seq_length > 1:
            left = x[:, :-1].reshape(-1)
            right = x[:, 1:].reshape(-1)
            self.allowed[left, right] = True
            if self.edge_allowed is not None:
                self.edge_allowed[
                    positions[:, :-1].reshape(-1), left, right
                ] = True

    def fit_surrogate(self) -> Surrogate:
        """Fits and returns the objective ensemble and its feasibility model."""
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(
        self, model: Surrogate
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Returns feasibility-weighted UCB with alternating exploration strength."""
        patience = max(1.0, math.sqrt(self.seq_length))
        plateau = self._stall / (self._stall + patience)
        beta = (0.5, 1.0, 2.0)[self._step % 3] * (1.0 + 0.5 * plateau)

        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, variance = model.forward(x)
            optimistic = mean + beta * variance.clamp_min(1e-12).sqrt()
            # Scores are nonnegative when feasible. Constraint violations are
            # modeled separately and never inserted as low objective values.
            return optimistic.clamp_min(0.0) * model.feasibility(x)

        return acq

    def _novel(self, candidates: torch.Tensor) -> torch.Tensor:
        # Hashing avoids a candidate-by-observation-by-position comparison.
        seen = set(self._seen)
        keep = []
        for index, row in enumerate(candidates.tolist()):
            key = tuple(row)
            if key not in seen:
                seen.add(key)
                keep.append(index)
        if not keep:
            return candidates[:0]
        return candidates[torch.tensor(keep, dtype=torch.long)]

    def _mutate(
        self, candidates: torch.Tensor, plateau: float, max_edits: int = 0
    ) -> torch.Tensor:
        if candidates.shape[0] == 0 or self.allowed is None:
            return candidates
        mutable = torch.nonzero(
            self.position_allowed.sum(dim=1) > 1
        ).reshape(-1)
        if mutable.numel() == 0:
            return candidates

        L = self.seq_length
        n = candidates.shape[0]
        local_radius = max(1, min(L, int(math.ceil(math.log2(L + 1) / 2.0))))
        max_radius = max(
            local_radius,
            min(L, int(math.ceil(math.sqrt(L) * (1.0 + plateau)))),
        )
        edits = torch.randint(
            1, local_radius + 1, (n,), generator=self.gen
        )
        broad = torch.rand(n, generator=self.gen, dtype=torch.double) < (
            0.2 + 0.3 * plateau
        )
        wider = torch.exp(
            torch.rand(n, generator=self.gen, dtype=torch.double)
            * math.log(max_radius + 1.0)
        ).to(dtype=torch.long).clamp(1, max_radius)
        edits[broad] = wider[broad]
        if max_edits > 0:
            edits.clamp_max_(max_edits)

        # Conditional edits avoid spending the candidate pool on substitutions
        # already contradicted by the feasible structural examples.
        for edit in range(int(edits.max())):
            rows = torch.nonzero(edits > edit).reshape(-1)
            positions = mutable[
                torch.randint(0, mutable.numel(), (rows.numel(),), generator=self.gen)
            ]
            valid = self.position_allowed[positions].clone()
            has_left = positions > 0
            has_right = positions + 1 < L

            if has_left.any():
                left_rows = rows[has_left]
                left_pos = positions[has_left]
                left_tokens = candidates[left_rows, left_pos - 1]
                if self.edge_allowed is not None:
                    valid[has_left] &= self.edge_allowed[
                        left_pos - 1, left_tokens, :
                    ]
                else:
                    valid[has_left] &= self.allowed[left_tokens]

            if has_right.any():
                right_rows = rows[has_right]
                right_pos = positions[has_right]
                right_tokens = candidates[right_rows, right_pos + 1]
                if self.edge_allowed is not None:
                    valid[has_right] &= self.edge_allowed[
                        right_pos, :, right_tokens
                    ]
                else:
                    valid[has_right] &= self.allowed[:, right_tokens].t()

            valid[
                torch.arange(rows.numel()), candidates[rows, positions]
            ] = False
            possible = valid.any(dim=1)
            if possible.any():
                tokens = torch.multinomial(
                    valid[possible].to(dtype=torch.double),
                    1,
                    generator=self.gen,
                ).reshape(-1)
                candidates[rows[possible], positions[possible]] = tokens
        return candidates

    def _bridge_mutate(
        self, candidates: torch.Tensor, plateau: float
    ) -> torch.Tensor:
        # Single-token edits can be trapped even when short feasible block
        # changes exist. Choose donors conditional on BOTH fixed boundaries.
        n = candidates.shape[0]
        L = self.seq_length
        if n == 0:
            return candidates
        if L < 2:
            return self._mutate(candidates, plateau, max_edits=1)

        finite = torch.isfinite(self.train_y.reshape(-1))
        donors = torch.cat(
            [self.structure, self.train_x[finite]], dim=0
        )
        if donors.shape[0] == 0:
            return candidates

        max_span = min(
            L,
            max(2, int(math.ceil(math.sqrt(L) * (1.0 + 0.5 * plateau)))),
        )
        starts = torch.randint(0, L, (n,), generator=self.gen)
        spans = torch.exp(
            math.log(2.0)
            + torch.rand(n, generator=self.gen, dtype=torch.double)
            * math.log((max_span + 1.0) / 2.0)
        ).to(dtype=torch.long).clamp(2, max_span)
        ends = (starts + spans).clamp_max(L)

        compatible = torch.ones(
            (n, donors.shape[0]), dtype=torch.bool
        )
        has_left = starts > 0
        if has_left.any():
            positions = starts[has_left] - 1
            compatible[has_left] &= (
                donors[:, positions].t()
                == candidates[has_left, positions][:, None]
            )
        has_right = ends < L
        if has_right.any():
            positions = ends[has_right]
            compatible[has_right] &= (
                donors[:, positions].t()
                == candidates[has_right, positions][:, None]
            )

        rows = torch.nonzero(compatible.any(dim=1)).reshape(-1)
        if rows.numel():
            indices = torch.multinomial(
                compatible[rows].to(dtype=torch.double),
                1,
                generator=self.gen,
            ).reshape(-1)
            selected = donors[indices]
            positions = torch.arange(L)[None, :]
            segment = (
                (positions >= starts[rows, None])
                & (positions < ends[rows, None])
            )
            children = torch.where(segment, selected, candidates[rows])
            # Do not turn a failed local move into a fresh feasible draw.
            recombined = (children != selected).any(dim=1)
            candidates[rows[recombined]] = children[recombined]
        return candidates

    def _contrast_candidates(self, parents: torch.Tensor) -> torch.Tensor:
        """Returns structurally screened transfers of observed edit blocks."""
        if parents.shape[0] == 0:
            return parents

        values = self.train_y.reshape(-1)
        finite = torch.isfinite(values)
        observed = self.train_x[finite]
        values = values[finite]
        count = observed.shape[0]
        if count < 2:
            return parents

        distances = Surrogate._hamming(observed, observed)
        distances.fill_diagonal_(float(self.seq_length + 1))
        neighbor_count = min(
            count - 1, max(1, int(math.ceil(math.log2(count))))
        )
        neighbors = torch.topk(
            distances, k=neighbor_count, dim=1, largest=False
        ).indices
        first = torch.arange(count)[:, None].expand_as(neighbors).reshape(-1)
        second = neighbors.reshape(-1)
        differences = values[second] - values[first]
        informative = differences.abs() > 1e-12
        if not bool(informative.any()):
            return parents

        first = first[informative]
        second = second[informative]
        positive = differences[informative] > 0.0
        lower = torch.where(positive, first, second)
        upper = torch.where(positive, second, first)

        # A pair can occur in both neighbor lists. Count its evidence only once.
        pairs = torch.unique(lower * count + upper)
        lower = pairs // count
        upper = pairs % count
        sizes = distances[lower, upper].clamp_min(1.0)
        strength = (values[upper] - values[lower]) / sizes

        # Small contrasts provide less-confounded edit blocks. Transfer the
        # entire mask rather than independently crediting its coordinates:
        # distant positions inside the mask may interact strongly.
        choices = torch.multinomial(
            strength,
            parents.shape[0],
            replacement=True,
            generator=self.gen,
        )
        worse = observed[lower[choices]]
        better = observed[upper[choices]]
        children = torch.where(better != worse, better, parents)

        valid = (
            (children != parents).any(dim=1)
            & (children != better).any(dim=1)
        )
        if self.seq_length > 1 and self.allowed is not None:
            if self.edge_allowed is not None:
                positions = torch.arange(self.seq_length - 1)[None, :]
                valid &= self.edge_allowed[
                    positions, children[:, :-1], children[:, 1:]
                ].all(dim=1)
            else:
                valid &= self.allowed[
                    children[:, :-1], children[:, 1:]
                ].all(dim=1)

        # An observed contrast is not a causal or additive effect estimate.
        # Acquisition must assess each transfer in its new sequence context.
        children[~valid] = parents[~valid]
        return children

    def _candidates(self) -> torch.Tensor:
        finite = torch.isfinite(self.train_y.reshape(-1))
        observed = self.train_x[finite]
        values = self.train_y.reshape(-1)[finite]
        count = observed.shape[0]
        if count == 0:
            return torch.empty((0, self.seq_length), dtype=torch.long)

        L = self.seq_length
        # Reserve part of the prediction budget for acquisition refinement.
        n = max(512, min(1536, 8 * L + 16 * self.num_states))
        patience = max(1.0, math.sqrt(L))
        plateau = self._stall / (self._stall + patience)

        # Shuffle before ranking so tied observations do not permanently exclude
        # most of the feasible archive from becoming parents.
        permutation = torch.randperm(count, generator=self.gen)
        order = permutation[torch.argsort(values[permutation], descending=True)]
        elite_count = min(count, max(2, int(math.ceil(math.sqrt(count)))))
        elites = observed[order[:elite_count]]
        elite_values = values[order[:elite_count]]
        temperature = (
            values.std(unbiased=False).clamp_min(1e-12)
            / math.sqrt(math.log1p(count))
        )
        elite_weights = torch.softmax(
            (elite_values - elite_values.max()) / temperature, dim=0
        )
        # Concentrate some work around real improvements without starving
        # alternative basins. Equal-score elites retain equal probabilities.
        elite_weights = 0.8 * elite_weights + 0.2 / elite_count
        candidates = elites[
            torch.multinomial(
                elite_weights, n, replacement=True, generator=self.gen
            )
        ].clone()
        diverse = torch.rand(n, generator=self.gen, dtype=torch.double) < (
            0.2 + 0.4 * plateau
        )
        candidates[diverse] = observed[
            torch.randint(0, count, (int(diverse.sum()),), generator=self.gen)
        ]

        # Reserve a minority of the existing population for evidence-guided
        # recombination, rather than increasing the GP prediction workload.
        replay_count = max(1, n // 5)
        replay_parents = candidates[-replay_count:].clone()

        n_cross = n // 2 if self.allowed is not None else n
        keep = torch.ones(n, dtype=torch.bool)
        if n_cross:
            donors = elites[
                torch.multinomial(
                    elite_weights,
                    n_cross,
                    replacement=True,
                    generator=self.gen,
                )
            ].clone()
            archive = torch.rand(
                n_cross, generator=self.gen, dtype=torch.double
            ) < 0.5
            donors[archive] = observed[
                torch.randint(0, count, (int(archive.sum()),), generator=self.gen)
            ]
            structural = torch.rand(
                n_cross, generator=self.gen, dtype=torch.double
            ) < (0.35 + 0.3 * plateau)
            donors[structural] = self.structure[
                torch.randint(
                    0,
                    self.structure.shape[0],
                    (int(structural.sum()),),
                    generator=self.gen,
                )
            ]

            starts = torch.randint(0, L, (n_cross,), generator=self.gen)
            spans = torch.exp(
                torch.rand(n_cross, generator=self.gen, dtype=torch.double)
                * math.log(L + 1.0)
            ).to(dtype=torch.long).clamp(1, L)
            ends = (starts + spans).clamp_max(L)
            positions = torch.arange(L)[None, :]
            matches = candidates[:n_cross] == donors

            # Extend each requested segment to matching boundary tokens. Every
            # resulting adjacent edge then comes from a known-feasible parent.
            # This is structural evidence, not a guarantee of global feasibility.
            left = torch.where(
                matches & (positions < starts[:, None]), positions, -1
            ).max(dim=1).values
            right = torch.where(
                matches & (positions >= ends[:, None]), positions, L
            ).min(dim=1).values
            segment = (positions > left[:, None]) & (positions < right[:, None])
            candidates[:n_cross] = torch.where(
                segment, donors, candidates[:n_cross]
            )
            # Require genuine recombination rather than copying a free draw.
            keep[:n_cross] = (candidates[:n_cross] != donors).any(dim=1)

        split = n_cross + (n - n_cross) // 2
        candidates[n_cross:split] = self._mutate(
            candidates[n_cross:split], plateau
        )
        candidates[split:] = self._bridge_mutate(
            candidates[split:], plateau
        )

        replayed = self._contrast_candidates(replay_parents)
        transferred = (replayed != replay_parents).any(dim=1)
        replay_rows = (
            torch.nonzero(transferred).reshape(-1) + n - replay_count
        )
        # Failed or unchanged transfers leave the ordinary bridge proposals
        # intact, so flat observations cannot disable the original exploration.
        candidates[replay_rows] = replayed[transferred]
        keep[replay_rows] = True
        return self._novel(candidates[keep])

    def optimize_and_query(
        self, acq_function: Callable[[torch.Tensor], torch.Tensor]
    ) -> bool:
        """Evaluates one unseen acquisition-selected candidate and returns success."""
        candidates = self._candidates()
        if candidates.shape[0] == 0:
            candidates = self._candidates()
        if candidates.shape[0] == 0:
            # Only a fallback for a structurally disconnected or tiny domain;
            # these feasible points are still ranked by the acquisition.
            candidates = self._novel(self.structure)
        if candidates.shape[0] == 0:
            return False

        with torch.no_grad():
            acquisition = torch.nan_to_num(
                acq_function(candidates),
                nan=-1e100,
                posinf=1e100,
                neginf=-1e100,
            )
            # Break numerical acquisition ties without lexicographic bias.
            scale = max(float(acquisition.abs().max()), 1e-8)
            acquisition = acquisition + (
                1e-10 * scale
                * torch.rand(
                    candidates.shape[0], generator=self.gen, dtype=torch.double
                )
            )
            best_index = int(acquisition.argmax())
            proposed = candidates[best_index].unsqueeze(0)

            # Optimize the acquisition, not just its initial random population.
            # Several parents preserve alternative basins; the original winner
            # survives unless a refined candidate has better acquisition.
            parent_count = min(
                candidates.shape[0],
                max(2, int(math.ceil(math.sqrt(candidates.shape[0])))),
            )
            parent_indices = torch.topk(
                acquisition, k=parent_count
            ).indices
            n_refine = max(64, min(384, candidates.shape[0] // 3))
            chosen = parent_indices[
                torch.randint(
                    0, parent_count, (n_refine,), generator=self.gen
                )
            ]
            refined = candidates[chosen].clone()
            patience = max(1.0, math.sqrt(self.seq_length))
            plateau = self._stall / (self._stall + patience)
            split = n_refine // 2
            refined[:split] = self._mutate(
                refined[:split], plateau, max_edits=1
            )
            refined[split:] = self._bridge_mutate(
                refined[split:], plateau
            )
            refined = self._novel(refined)

            if refined.shape[0]:
                refined_acquisition = torch.nan_to_num(
                    acq_function(refined),
                    nan=-1e100,
                    posinf=1e100,
                    neginf=-1e100,
                )
                refined_acquisition = refined_acquisition + (
                    1e-10 * scale
                    * torch.rand(
                        refined.shape[0],
                        generator=self.gen,
                        dtype=torch.double,
                    )
                )
                refined_index = int(refined_acquisition.argmax())
                if (
                    float(refined_acquisition[refined_index])
                    > float(acquisition[best_index])
                ):
                    proposed = refined[refined_index].unsqueeze(0)

        finite_before = self.train_y.reshape(-1)
        finite_before = finite_before[torch.isfinite(finite_before)]
        previous_best = float(finite_before.max()) if finite_before.numel() else -math.inf

        # This is the only objective call made by an optimization iteration.
        result = self.eval_fn(proposed.to(device=self.bounds.device))
        result = result.detach().reshape(-1, 1).to(device="cpu", dtype=torch.double)
        self._seen.add(tuple(proposed[0].tolist()))
        self.train_x = torch.cat([self.train_x, proposed], dim=0)
        self.train_y = torch.cat([self.train_y, result], dim=0)

        if torch.isfinite(result).all():
            self._register_feasible(proposed)
        improved = bool(torch.isfinite(result).all()) and (
            float(result[0, 0]) > previous_best + 1e-12
        )
        self._stall = 0 if improved else self._stall + 1
        self._step += 1
        return True

    def run(self, iterations: int) -> float:
        """Runs budgeted single-query BO from supplied data and returns the best score."""
        if self.train_x is None or self.train_y is None:
            return 0.0
        self.train_x = self.train_x.detach().to(device="cpu", dtype=torch.long)
        self.train_y = self.train_y.detach().reshape(-1, 1).to(
            device="cpu", dtype=torch.double
        )
        self._seen = {tuple(row) for row in self.train_x.tolist()}

        # Small factorizations are often slower with a large BLAS thread pool.
        # Restore the caller's setting even if an external evaluator raises.
        previous_threads = torch.get_num_threads()
        try:
            if previous_threads != 1:
                torch.set_num_threads(1)
            self._learn_allowed_transitions()
            for _ in range(max(0, int(iterations))):
                model = self.fit_surrogate()
                if not self.optimize_and_query(self.get_acquisition(model)):
                    break
        finally:
            if previous_threads != 1:
                torch.set_num_threads(previous_threads)

        values = self.train_y.reshape(-1)
        values = values[torch.isfinite(values)]
        return float(values.max()) if values.numel() else 0.0
