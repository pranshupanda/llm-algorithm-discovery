import math
import time
from typing import Callable, Optional, Tuple

import torch

# Surrogate Model Logic

class Surrogate:
    """Evidence-weighted sequence GPs with pairwise and higher-order interactions."""

    NOISE = 1e-4

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Fits finite observations and stores a small mixture of exact GPs."""
        y = train_y.detach().reshape(-1).to(device="cpu", dtype=torch.double)
        mask = torch.isfinite(y)
        self.x = train_x.detach().to(device="cpu", dtype=torch.long)[mask]
        y = y[mask]
        self.length = train_x.shape[1]
        short_limit = min(
            self.length, max(2, int(math.sqrt(self.length)))
        )
        self._pooled_windows = max(
            1, int(math.log2(max(1, short_limit)))
        )
        # Long exact-match windows model larger conjunctions without assuming
        # that all positions interact. Keep the original short-window pool.
        self._window_limit = max(2, self.length // 2)
        self.y_mean = float(y.mean()) if y.numel() else 0.5
        scale = float(y.std(unbiased=False)) if y.numel() else 0.0
        # A tied dataset must retain uncertainty, but small nonzero score
        # differences must not be overwhelmed by an arbitrary amplitude floor.
        self.y_std = (
            scale if scale > 1e-12
            else 1.0 / math.sqrt(12.0 * (y.numel() + 1))
        )
        self.y = (y - self.y_mean) / self.y_std
        self.models = []
        self.weights = torch.empty(0, dtype=torch.double)
        if not y.numel():
            return

        self._adapt_positions()
        similarity, local, adaptive = self._similarities(self.x, self.x)

        # Center categorical features using inputs, not responses. Their
        # normalized inner product remains a valid kernel for unseen tokens.
        self._center_mean = similarity.mean(0)
        self._center_total = float(self._center_mean.mean())
        self._center_norm = (
            1.0 - 2.0 * self._center_mean + self._center_total
        ).clamp_min(1e-12)

        scales = sorted({
            1.0,
            max(1.0, math.sqrt(self.length)),
            max(1.0, self.length / 4.0),
            float(max(1, self.length)),
        })
        specs = [-1.0, -2.0] + scales
        if self.relevance_strength > 0.25:
            specs.append(-3.0)

        extra_specs = []
        short_count = min(self._pooled_windows, local.shape[0])
        if short_count > 1:
            extra_specs.extend(
                -4.0 - index for index in range(short_count)
            )
        if self._center_total < 1.0 - 1e-12:
            extra_specs.append(-0.5)
        specs.extend(extra_specs)

        wide_specs = [
            -4.0 - index
            for index in range(short_count, local.shape[0])
        ]
        specs.extend(wide_specs)

        # Preserve the old family's prior. All longer-window experts share
        # half an original model's prior mass, so adding resolutions does not
        # automatically favor a rougher model on a small archive.
        # The factor two matches the evidence temperature below.
        extra_penalty = 2.0 * math.log(max(1, len(extra_specs)))
        wide_penalty = 2.0 * math.log(max(1, 2 * len(wide_specs)))
        fits = []
        for spec in specs:
            fitted = self._factor(
                self._kernel(similarity, local, adaptive, spec)
            )
            if fitted is None:
                continue
            chol, alpha = fitted
            evidence = float(
                -0.5 * (self.y @ alpha)
                - torch.log(torch.diagonal(chol)).sum()
            )
            if spec == -3.0:
                # Penalize supervised relevance fitting rather than letting
                # an extra flexible kernel win solely by fitting the archive.
                evidence -= 0.5 * self.relevance_strength
            if spec in extra_specs:
                evidence -= extra_penalty
            if spec in wide_specs:
                evidence -= wide_penalty
            if math.isfinite(evidence):
                fits.append((evidence, spec, chol, alpha))

        # Model averaging protects against choosing one spurious length-scale
        # from a small, heavily tied dataset.
        fits.sort(key=lambda item: item[0], reverse=True)
        # Repeated ties can make marginal likelihood reject every rough
        # hypothesis before a narrow improvement has been discovered.
        # Retain the shortest-scale model with the existing mixture floor.
        rough = next(
            (item for item in fits if item[1] == scales[0]), None
        )
        retained = fits[:3]
        if rough is not None and all(
            item[1] != rough[1] for item in retained
        ):
            retained.append(rough)
        fits = retained
        if fits:
            evidence = torch.tensor([item[0] for item in fits], dtype=torch.double)
            weights = torch.softmax((evidence - evidence.max()) / 2.0, dim=0)
            self.weights = 0.95 * weights + 0.05 / len(fits)
            self.models = [(item[1], item[2], item[3]) for item in fits]

            # Acquisition prediction dominates runtime. Compute long windows
            # only as far as a retained expert actually requires.
            retained_windows = self._pooled_windows
            for spec, _, _ in self.models:
                if spec <= -4.0:
                    retained_windows = max(
                        retained_windows, int(-spec - 4.0) + 1
                    )
            self._window_limit = min(
                self.length, 2 ** retained_windows
            )

    def _adapt_positions(self) -> None:
        """Estimates shrunk positional relevance from nearby observed differences."""
        self.position_weights = torch.full(
            (self.length,), 1.0 / self.length, dtype=torch.double
        )
        self.relevance_strength = 0.0
        n = self.x.shape[0]
        if n < 3:
            return

        # Each point contributes at most one comparison with an earlier point.
        # This avoids treating O(n^2) dependent pairs as independent evidence.
        distances = self._hamming(self.x, self.x)
        ids = torch.arange(n)
        previous = ids.unsqueeze(0) < ids.unsqueeze(1)
        distances = distances.masked_fill(~previous, math.inf)
        nearest, neighbor = distances.min(1)
        use = (
            torch.isfinite(nearest)
            & (nearest > 0.0)
            & (nearest <= max(2.0, math.sqrt(self.length)))
        )
        if int(use.sum()) < max(3, int(math.sqrt(n))):
            return

        distance = nearest[use]
        other = neighbor[use]
        response = (self.y[use] - self.y[other]).square() / distance
        average = float(response.mean())
        if not math.isfinite(average) or average <= 1e-12:
            return

        # A multiedit comparison gives fractional evidence to its changed
        # positions. Shrink heavily: tied observations must not freeze a
        # coordinate that matters only through a higher-order interaction.
        response = (response / average).clamp_max(
            math.sqrt(response.numel() + 1.0)
        )
        changed = (self.x[use] != self.x[other]).to(dtype=torch.double)
        credit = changed / distance.unsqueeze(1)
        relevance = (
            2.0 + (credit * response.unsqueeze(1)).sum(0)
        ) / (2.0 + credit.sum(0))
        relevance = relevance.clamp(0.25, 4.0)
        self.position_weights = relevance / relevance.sum()
        self.relevance_strength = float(
            (self.length * self.position_weights - 1.0).square().sum()
        )

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Returns pairwise Hamming distances without converting token tensors."""
        return (a.unsqueeze(1) != b.unsqueeze(0)).sum(-1, dtype=torch.double)

    def _similarities(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        match = a.unsqueeze(1) == b.unsqueeze(0)
        similarity = match.sum(-1, dtype=torch.double) / self.length
        if self.relevance_strength > 0.25:
            adaptive = match.to(dtype=torch.double) @ self.position_weights
        else:
            adaptive = similarity

        # Keep each PSD window kernel separately. Averaging before fitting
        # can bury a sparse long-conjunction signal beneath short-window
        # similarity. The original pooled kernel remains available.
        windows = []
        width = 1
        while 2 * width <= min(self.length, self._window_limit):
            match = match[..., :-width] & match[..., width:]
            width *= 2
            windows.append(
                match.sum(-1, dtype=torch.double)
                / (self.length - width + 1)
            )
        local = (
            torch.stack(windows, dim=0)
            if windows else similarity.unsqueeze(0)
        )
        return similarity, local, adaptive

    def _kernel(
        self,
        similarity: torch.Tensor,
        local: torch.Tensor,
        adaptive: torch.Tensor,
        spec: float,
    ) -> torch.Tensor:
        # Each component has unit diagonal and is PSD. Retaining the pooled
        # models lets evidence reject unnecessary interaction complexity.
        pairwise = 0.5 * (similarity + similarity.square())
        # Extending the hypothesis family must not silently change every
        # existing kernel by averaging in nearly identity-like long windows.
        pooled = local[:self._pooled_windows].mean(0)

        if spec <= -4.0:
            index = int(-spec - 4.0)
            return 0.25 * pairwise + 0.75 * local[index]

        if spec == -0.5:
            # All kernel calls use the training archive as their second
            # argument. These are centered, normalized categorical features;
            # their squared inner product captures nonlocal pair effects
            # without the large constant component of raw token agreement.
            row_mean = similarity.mean(1)
            row_norm = (
                1.0 - 2.0 * row_mean + self._center_total
            ).clamp_min(1e-12)
            centered = (
                similarity
                - row_mean.unsqueeze(1)
                - self._center_mean.unsqueeze(0)
                + self._center_total
            ) / (
                row_norm.unsqueeze(1) * self._center_norm.unsqueeze(0)
            ).sqrt()
            interaction = 0.5 * (centered + centered.square())
            return 0.75 * interaction + 0.25 * pooled

        if spec == -3.0:
            adaptive_pair = 0.5 * (adaptive + adaptive.square())
            return 0.75 * adaptive_pair + 0.25 * pooled
        if spec == -1.0:
            return pairwise
        if spec == -2.0:
            return 0.25 * pairwise + 0.75 * pooled
        distance = self.length * (1.0 - similarity).clamp_min(0.0)
        return (
            0.15 * pairwise
            + 0.15 * pooled
            + 0.70 * torch.exp(-distance / spec)
        )

    def _factor(
        self, kernel: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        eye = torch.eye(kernel.shape[0], dtype=torch.double)
        for jitter in (self.NOISE, 1e-3, 1e-2, 1e-1):
            try:
                chol, info = torch.linalg.cholesky_ex(kernel + jitter * eye)
                if int(info) != 0:
                    continue
                alpha = torch.cholesky_solve(self.y.unsqueeze(1), chol).flatten()
                if bool(torch.isfinite(alpha).all()):
                    return chol, alpha
            except RuntimeError:
                continue
        return None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns predictive mean and variance, each shaped (M,), in score units."""
        x = x.detach().to(device="cpu", dtype=torch.long)
        n = x.shape[0]
        mean = torch.full((n,), self.y_mean, dtype=torch.double)
        variance = torch.full((n,), self.y_std ** 2, dtype=torch.double)
        if not self.models:
            return mean, variance

        # Chunking bounds the temporary categorical comparison tensors.
        for start in range(0, n, 256):
            stop = min(n, start + 256)
            similarity, local, adaptive = self._similarities(
                x[start:stop], self.x
            )
            mixture_mean = torch.zeros(stop - start, dtype=torch.double)
            second_moment = torch.zeros_like(mixture_mean)
            for weight, (spec, chol, alpha) in zip(self.weights, self.models):
                cross = self._kernel(similarity, local, adaptive, spec)
                component_mean = cross @ alpha
                try:
                    solved = torch.linalg.solve_triangular(
                        chol, cross.t(), upper=False
                    )
                    component_var = (
                        1.0 - solved.square().sum(0)
                    ).clamp_min(1e-10)
                except RuntimeError:
                    component_var = torch.ones_like(component_mean)
                mixture_mean += weight * component_mean
                second_moment += weight * (
                    component_var + component_mean.square()
                )

            # Total variance includes disagreement between plausible kernels.
            mean[start:stop] = self.y_mean + self.y_std * mixture_mean
            variance[start:stop] = (
                second_moment - mixture_mean.square()
            ).clamp_min(1e-10) * self.y_std ** 2

        mean = torch.nan_to_num(mean, nan=self.y_mean, posinf=1.0, neginf=0.0)
        variance = torch.nan_to_num(
            variance, nan=self.y_std ** 2,
            posinf=self.y_std ** 2, neginf=1e-16,
        ).clamp_min(1e-16)
        return mean, variance

# BOLoop Logic

class BayesianOptimizationLoop:
    """Constrained BO with multiscale, feasible-parent evolutionary proposals."""

    def __init__(
        self,
        eval_fn: Callable[[torch.Tensor], torch.Tensor],
        bounds: torch.Tensor,
        seq_length: int,
        num_states: int,
    ) -> None:
        """Stores the objective and domain and creates a private deterministic RNG."""
        self.eval_fn = eval_fn
        self.bounds = bounds
        self.seq_length = seq_length
        self.num_states = num_states
        self.train_x: Optional[torch.Tensor] = None
        self.train_y: Optional[torch.Tensor] = None
        self.gen = torch.Generator().manual_seed(0)
        # Unusable memory proposals must not perturb the existing search RNG.
        self._contrast_gen = torch.Generator().manual_seed(1)
        self._step = 0
        self._stall = 0
        self._fast = False
        self._seen = set()
        self._known_feasible = set()
        self._n_structure = min(
            1024, max(256, 8 * seq_length + 8 * num_states)
        )

    def initialize_dataset(self, n_points: int) -> None:
        """Explicitly evaluates initial data for external callers; run never calls this."""
        self.train_x = self.eval_fn.sample_initial(n_points).to(
            device="cpu", dtype=torch.long
        )
        self.train_y = self.eval_fn(self.train_x).detach().reshape(-1, 1).to(
            device="cpu", dtype=torch.double
        )

    def _learn_allowed_transitions(self) -> None:
        free = self.eval_fn.sample_initial(self._n_structure).to(
            device="cpu", dtype=torch.long
        )
        finite = torch.isfinite(self.train_y.reshape(-1))
        self.structure = torch.cat([free, self.train_x[finite]], dim=0)
        x = self.structure
        length, states = self.seq_length, self.num_states

        self.allowed = torch.zeros(states, states, dtype=torch.bool)
        if length > 1:
            self.allowed[x[:, :-1].reshape(-1), x[:, 1:].reshape(-1)] = True
        else:
            self.allowed.fill_(True)

        counts = torch.zeros(length, states, dtype=torch.double)
        counts.scatter_add_(
            1, x.t(), torch.ones(length, x.shape[0], dtype=torch.double)
        )
        # Flatten empirical frequencies to retain rare feasible alternatives.
        self.token_weights = counts.sqrt()
        self._known_feasible.update(
            row.tobytes() for row in x.contiguous().numpy()
        )

    def fit_surrogate(self) -> Surrogate:
        """Returns an interaction-aware GP mixture fitted only to finite scores."""
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(
        self, model: Surrogate
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Returns feasibility-weighted expected improvement or exploratory UCB."""
        n = self.train_x.shape[0]
        use_ei = self._step % 4 in (0, 2)
        multiplier = (0.15, 0.35, 0.70, 1.0)[self._step % 4]
        beta = multiplier * math.sqrt(2.0 * math.log(n + 2.0))
        finite = torch.isfinite(self.train_y.reshape(-1))
        incumbent = (
            float(self.train_y.reshape(-1)[finite].max())
            if bool(finite.any()) else model.y_mean
        )
        negative = self.train_x[~finite]
        positive = self.train_x[finite]
        if negative.shape[0]:
            stride = max(1, int(math.sqrt(self.structure.shape[0])))
            positive = torch.cat([positive, self.structure[::stride]], dim=0)
        constraint_scale = max(1.0, math.sqrt(self.seq_length))

        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, variance = model.forward(x)
            sigma = variance.clamp_min(1e-16).sqrt()
            if use_ei:
                # EI concentrates effort around plausible improvements after
                # a discovery. UCB steps still explore through long plateaus.
                improvement = mean - incumbent
                z = improvement / sigma
                cdf = 0.5 * torch.erfc(-z / math.sqrt(2.0))
                pdf = torch.exp(-0.5 * z.square()) / math.sqrt(
                    2.0 * math.pi
                )
                values = (improvement * cdf + sigma * pdf).clamp_min(0.0)
            else:
                values = mean.clamp(0.0, 1.0) + beta * sigma
            if negative.shape[0]:
                # This is a separate kernel-smoothed feasibility model.
                # Constraint violations never become artificial objective scores.
                pos_mass = torch.exp(
                    -Surrogate._hamming(x, positive) / constraint_scale
                ).sum(1)
                neg_mass = torch.exp(
                    -Surrogate._hamming(x, negative) / constraint_scale
                ).sum(1)
                probability = (1.0 + pos_mass) / (
                    1.0 + pos_mass + neg_mass
                ).clamp_min(1e-12)
                known = torch.tensor(
                    [
                        row.tobytes() in self._known_feasible
                        for row in x.contiguous().numpy()
                    ],
                    dtype=torch.bool,
                )
                probability[known] = 1.0
                values = values * probability
            return values

        return acq

    def _filter(self, candidates: torch.Tensor) -> torch.Tensor:
        if not candidates.shape[0]:
            return candidates
        valid = self.allowed[
            candidates[:, :-1], candidates[:, 1:]
        ].all(1)
        candidates = candidates[valid].contiguous()
        # Hashing avoids an additional candidates x observations x L tensor.
        local_seen = set()
        keep = []
        for index, row in enumerate(candidates.numpy()):
            key = row.tobytes()
            if key not in self._seen and key not in local_seen:
                local_seen.add(key)
                keep.append(index)
        return candidates[torch.tensor(keep, dtype=torch.long)]

    def _mutate(self, parents: torch.Tensor, max_edits: int) -> torch.Tensor:
        candidates = parents.clone()
        n, length = candidates.shape
        if not n:
            return candidates
        max_edits = max(1, min(length, max_edits))
        edits = torch.randint(
            1, max_edits + 1, (n,), generator=self.gen
        )
        small = torch.rand(n, generator=self.gen, dtype=torch.double) < 0.75
        edits[small] = torch.randint(
            1, min(3, max_edits) + 1,
            (int(small.sum()),), generator=self.gen,
        )

        # Condition each edit on both neighbors. This spends candidate compute
        # on actual alternative paths rather than mostly rejected substitutions.
        for edit in range(max_edits):
            rows = torch.nonzero(edits > edit).flatten()
            if not rows.numel():
                break
            positions = torch.randint(
                0, length, (rows.numel(),), generator=self.gen
            )
            weights = self.token_weights[positions].clone()
            if length > 1:
                left = candidates[rows, (positions - 1).clamp_min(0)]
                right = candidates[
                    rows, (positions + 1).clamp_max(length - 1)
                ]
                weights *= (
                    (positions == 0).unsqueeze(1) | self.allowed[left]
                )
                weights *= (
                    (positions == length - 1).unsqueeze(1)
                    | self.allowed[:, right].t()
                )
            weights.scatter_(
                1, candidates[rows, positions].unsqueeze(1), 0.0
            )
            possible = weights.sum(1) > 0.0
            if bool(possible.any()):
                tokens = torch.multinomial(
                    weights[possible], 1, generator=self.gen
                ).flatten()
                candidates[rows[possible], positions[possible]] = tokens
        return candidates

    def _bridge_mutate(
        self, parents: torch.Tensor, max_span: int
    ) -> torch.Tensor:
        """Returns block mutations conditioned on both unchanged boundary tokens."""
        candidates = parents.clone()
        n, length = candidates.shape
        if not n or self.num_states <= 1:
            return candidates
        max_span = max(1, min(length, max_span))

        # Dense state transitions are efficient for small alphabets. For
        # large alphabets, avoid spending more than several kernel-row costs
        # on constructing one proposal.
        observations = max(1, self.train_x.shape[0])
        if self.num_states ** 2 * max_span > 4 * length * observations:
            return self._mutate(parents, min(3, max_span))

        widths = []
        width = min(2, max_span)
        while width < max_span:
            widths.append(width)
            width *= 2
        widths.append(max_span)
        groups = torch.randint(
            0, len(widths), (n,), generator=self.gen
        )
        transition = self.allowed.to(dtype=torch.double)

        # Backward messages retain paths that can reach the right boundary;
        # forward sampling then respects the left boundary as well. Unlike
        # successive single edits, this can change a locally frozen block.
        for group, span in enumerate(widths):
            rows = torch.nonzero(groups == group).flatten()
            if not rows.numel():
                continue
            count = rows.numel()
            starts = torch.randint(
                0, length - span + 1, (count,), generator=self.gen
            )
            ends = starts + span
            message = torch.ones(
                count, self.num_states, dtype=torch.double
            )
            bounded = ends < length
            if bool(bounded.any()):
                right = parents[rows[bounded], ends[bounded]]
                message[bounded] = transition[:, right].t()

            messages = []
            for offset in range(span - 1, -1, -1):
                mass = self.token_weights[starts + offset] * message
                mass = mass / mass.sum(1, keepdim=True).clamp_min(1e-300)
                messages.append(mass)
                if offset:
                    message = mass @ transition.t()

            valid = torch.ones(count, dtype=torch.bool)
            for offset in range(span):
                positions = starts + offset
                weights = messages[span - 1 - offset].clone()
                left = candidates[rows, (positions - 1).clamp_min(0)]
                weights *= (
                    (positions == 0).unsqueeze(1) | self.allowed[left]
                )
                possible = weights.sum(1) > 0.0
                valid &= possible
                # A zero-mass row is restored to its parent below.
                weights[~possible] = 1.0
                tokens = torch.multinomial(
                    weights, 1, generator=self.gen
                ).flatten()
                candidates[rows, positions] = tokens

            if not bool(valid.all()):
                candidates[rows[~valid]] = parents[rows[~valid]]
        return candidates

    def _coordinate_neighbors(
        self, seeds: torch.Tensor, limit: int
    ) -> torch.Tensor:
        """Returns budgeted, transition-compatible single-coordinate neighbors."""
        if seeds.shape[0] == 0 or limit <= 0:
            return seeds[:0].clone()

        # Enumerate legal moves, not arbitrary substitutions that can be
        # blocked by their neighbors. Subsample only when the proposal budget
        # cannot cover the neighborhood.
        valid = (self.token_weights > 0.0).unsqueeze(0).expand(
            seeds.shape[0], -1, -1
        ).clone()
        if self.seq_length > 1:
            valid[:, 1:, :] &= self.allowed[seeds[:, :-1]]
            valid[:, :-1, :] &= self.allowed.t()[seeds[:, 1:]]
        valid.scatter_(2, seeds.unsqueeze(2), False)

        moves = torch.nonzero(valid)
        if moves.shape[0] == 0:
            return seeds[:0].clone()
        if moves.shape[0] > limit:
            moves = moves[torch.randperm(
                moves.shape[0], generator=self.gen
            )[:limit]]

        candidates = seeds[moves[:, 0]].clone()
        candidates[
            torch.arange(moves.shape[0]), moves[:, 1]
        ] = moves[:, 2]
        return candidates

    def _linked_crossover(
        self, parents: torch.Tensor, donors: torch.Tensor
    ) -> torch.Tensor:
        """Returns recombinations of complete disagreement runs between shared anchors."""
        n, length = parents.shape
        if n == 0:
            return parents.clone()

        different = parents != donors
        starts = different.clone()
        starts[:, 1:] &= ~different[:, :-1]
        labels = starts.cumsum(1)
        counts = starts.sum(1)
        scale = counts.clamp_min(1).to(dtype=torch.double)

        # Equal tokens delimit exchangeable runs. Copying complete runs
        # preserves the parents' adjacent transitions at every splice.
        # Several separated runs can combine nonlocal improvements without
        # replacing the entire intervening background.
        rates = torch.exp(
            torch.rand(n, generator=self.gen, dtype=torch.double)
            * scale.log()
        ) / scale
        selected = torch.rand(
            (n, length + 1), generator=self.gen, dtype=torch.double
        ) < rates.unsqueeze(1)

        # Guarantee an attempted exchange when the parents differ, while
        # retaining a log-uniform range of recombination scales.
        forced = (
            torch.rand(n, generator=self.gen, dtype=torch.double) * scale
        ).floor().long() + 1
        selected[torch.arange(n), forced] = True
        exchange = different & selected.gather(1, labels)
        return torch.where(exchange, donors, parents)

    def _contrast_crossover(
        self, parents: torch.Tensor, fallback: torch.Tensor
    ) -> torch.Tensor:
        """Returns novel edit transfers and reversions from observed improving pairs."""
        count, length = parents.shape
        if count == 0 or length < 2:
            return fallback

        finite = torch.isfinite(self.train_y.reshape(-1))
        observed = self.train_x[finite]
        scores = self.train_y.reshape(-1)[finite]
        if observed.shape[0] < 2:
            return fallback

        # Nearby improving contrasts identify candidate linkage groups without
        # assuming that their constituent edits have independent effects.
        # Distant comparisons are too confounded to justify transferring edits.
        distances = Surrogate._hamming(observed, observed)
        improving = scores.unsqueeze(1) > scores.unsqueeze(0)
        distances.masked_fill_(~improving, math.inf)
        nearest, source_ids = distances.min(1)
        useful = (
            torch.isfinite(nearest)
            & (nearest > 0.0)
            & (nearest <= max(2.0, 2.0 * math.sqrt(length)))
        )
        target_ids = torch.nonzero(useful).flatten()
        if not target_ids.numel():
            return fallback

        source_ids = source_ids[target_ids]
        gain = scores[target_ids] - scores[source_ids]
        strength = (
            gain / gain.max().clamp_min(1e-300)
            / nearest[target_ids]
        ).sqrt()
        # Mix gain-based credit with uniform sampling: a small observed gain
        # can still identify a useful interaction in another background.
        weights = (
            0.5 * strength / strength.sum().clamp_min(1e-300)
            + 0.5 / target_ids.numel()
        )
        selected = torch.multinomial(
            weights, count, replacement=True,
            generator=self._contrast_gen,
        )
        before = observed[source_ids[selected]]
        after = observed[target_ids[selected]]
        changed = before != after
        widths = changed.sum(1, dtype=torch.double).clamp_min(1.0)

        reverse = torch.rand(
            count, generator=self._contrast_gen, dtype=torch.double
        ) < 0.5

        # Whole forward transfers preserve potentially epistatic improvements.
        # Partial reversions search within the same small contrast subspace:
        # an improving multiedit proposal may contain detrimental hitchhikers.
        rates = torch.exp(
            torch.rand(
                count, generator=self._contrast_gen, dtype=torch.double
            ) * widths.log()
        ) / widths
        partial = changed & (
            torch.rand(
                (count, length),
                generator=self._contrast_gen,
                dtype=torch.double,
            ) < rates.unsqueeze(1)
        )
        forced = torch.multinomial(
            changed.to(dtype=torch.double), 1,
            generator=self._contrast_gen,
        )
        partial.scatter_(1, forced, True)

        exchange = torch.where(reverse.unsqueeze(1), partial, changed)
        bases = torch.where(reverse.unsqueeze(1), after, parents)
        donors = torch.where(reverse.unsqueeze(1), before, after)
        proposals = torch.where(exchange, donors, bases)

        # Keep the original candidate slot when a transfer is unusable.
        # Actual feasibility is still learned separately from eval_fn results.
        valid = self.allowed[
            proposals[:, :-1], proposals[:, 1:]
        ].all(1)
        local_seen = set()
        for index, row in enumerate(proposals.contiguous().numpy()):
            key = row.tobytes()
            if (
                not bool(valid[index])
                or key in self._seen
                or key in local_seen
            ):
                valid[index] = False
            else:
                local_seen.add(key)
        return torch.where(valid.unsqueeze(1), proposals, fallback)

    def _refine_candidates(
        self, candidates: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        """Returns local offspring of diverse high-acquisition candidates."""
        if not candidates.shape[0]:
            return candidates

        elite_count = min(
            candidates.shape[0],
            max(2, int(math.ceil(math.sqrt(self.train_x.shape[0])))),
        )
        permutation = torch.randperm(
            candidates.shape[0], generator=self.gen
        )
        order = permutation[
            torch.argsort(values[permutation], descending=True)
        ][:min(candidates.shape[0], 8 * elite_count)]
        ranked = candidates[order]
        selected = [ranked[0]]
        separation = max(1, int(math.sqrt(self.seq_length) / 2.0))
        for row in ranked[1:]:
            distance = (torch.stack(selected) != row).sum(1)
            if bool((distance >= separation).all()):
                selected.append(row)
                if len(selected) >= elite_count:
                    break

        elites = torch.stack(selected)
        n = min(
            512, max(128, 4 * self.seq_length + 16 * self.num_states)
        )
        parents = elites[torch.randint(
            0, elites.shape[0], (n,), generator=self.gen
        )]
        split = n // 2
        point = self._mutate(parents[:split], min(3, self.seq_length))
        bridge = self._bridge_mutate(
            parents[split:],
            max(2, int(math.sqrt(self.seq_length) / 2.0)),
        )
        # These are acquisition-search states, not objective observations.
        # The chosen final sequence alone is sent to eval_fn.
        return self._filter(torch.cat([point, bridge], dim=0))

    def _candidates(self) -> torch.Tensor:
        finite = torch.isfinite(self.train_y.reshape(-1))
        seeds = self.train_x[finite]
        scores = self.train_y.reshape(-1)[finite]
        if not seeds.shape[0]:
            return self._filter(self.structure)

        length = self.seq_length
        n = min(1536, max(512, 8 * length + 32 * self.num_states))
        if self._fast:
            n = min(n, 256)
        else:
            # Reserve approximately one third of the original prediction
            # budget for a second, acquisition-directed search generation.
            n = max(256, 2 * n // 3)

        # Randomize before ranking so ties do not permanently exclude most
        # observed sequences from the parent population.
        permutation = torch.randperm(seeds.shape[0], generator=self.gen)
        order = permutation[torch.argsort(scores[permutation], descending=True)]
        elite_count = min(
            seeds.shape[0], max(2, int(math.ceil(math.sqrt(seeds.shape[0]))))
        )
        elites = order[:elite_count]
        parent_ids = torch.randint(
            0, seeds.shape[0], (n,), generator=self.gen
        )
        use_elite = torch.rand(
            n, generator=self.gen, dtype=torch.double
        ) < 0.75
        parent_ids[use_elite] = elites[torch.randint(
            0, elite_count, (int(use_elite.sum()),), generator=self.gen
        )]
        # Spread incumbent exploitation across all proposal operators.
        # On plateaus, all tied champions remain eligible; the first observed
        # maximizer must not permanently anchor the search.
        champions = torch.nonzero(scores == scores.max()).flatten()
        champion_rows = torch.arange(0, n, 4)
        parent_ids[champion_rows] = champions[torch.randint(
            0, champions.numel(), (champion_rows.numel(),),
            generator=self.gen,
        )]
        parents = seeds[parent_ids]

        # Retain small moves even after long stalls, while progressively opening
        # larger Hamming neighborhoods. A tie is not a convergence criterion.
        root_length = math.sqrt(length)
        expansion = min(1.0, self._stall / max(1.0, 2.0 * root_length))
        radius = min(length, max(2, int(root_length * (0.25 + expansion))))
        n_point = n // 2
        split = n_point // 2
        neighbor_count = max(1, int(math.sqrt(elite_count)))
        neighbors = self._coordinate_neighbors(
            seeds[elites[:neighbor_count]], split // 2
        )
        # Replace part of the mutation budget rather than adding more GP
        # predictions. Random multiedits still cross interaction barriers.
        mutants = self._mutate(
            parents[:split - neighbors.shape[0]], radius
        )
        bridge_span = radius
        if not self._fast and expansion >= 1.0:
            # Once the existing neighborhood has fully expanded, open longer
            # contiguous paths rather than scattering more independent edits.
            # Boundary conditioning preserves learned feasible structure;
            # the bridge sampler still includes its smaller dyadic widths.
            bridge_span = min(
                length,
                max(radius, 2 ** int(math.log2(self._stall + 1))),
            )
        bridges = self._bridge_mutate(
            parents[split:n_point], bridge_span
        )

        n_cross = n - n_point
        donors = self.structure[torch.randint(
            0, self.structure.shape[0], (n_cross,), generator=self.gen
        )].clone()
        good_donor = torch.rand(
            n_cross, generator=self.gen, dtype=torch.double
        ) < 0.5
        donors[good_donor] = seeds[elites[torch.randint(
            0, elite_count, (int(good_donor.sum()),), generator=self.gen
        )]]

        # Log-uniform block sizes bridge scales without presuming an objective
        # interaction order. Free feasible samples supply building blocks, not
        # a replacement stream of random objective evaluations.
        spans = torch.exp(
            torch.rand(n_cross, generator=self.gen, dtype=torch.double)
            * math.log(length + 1.0)
        ).floor().long().clamp(1, length)
        starts = (
            torch.rand(n_cross, generator=self.gen, dtype=torch.double)
            * (length - spans + 1)
        ).floor().long()
        positions = torch.arange(length).unsqueeze(0)
        segment = (
            (positions >= starts.unsqueeze(1))
            & (positions < (starts + spans).unsqueeze(1))
        )
        crossovers = torch.where(segment, donors, parents[n_point:])
        # Contiguous blocks and separated, anchor-compatible runs explore
        # complementary interaction structures. Neither presumes that the
        # objective decomposes into independent positions.
        linked_count = n_cross // 2
        crossovers[:linked_count] = self._linked_crossover(
            parents[n_point:n_point + linked_count],
            donors[:linked_count],
        )

        # Reserve a modest part of the existing crossover budget for learned
        # edit groups. Keep broad exploration and the prediction budget intact.
        if not self._fast:
            memory_count = n_cross // 4
            memory_start = linked_count
            memory_stop = memory_start + memory_count
            crossovers[memory_start:memory_stop] = self._contrast_crossover(
                parents[
                    n_point + memory_start:n_point + memory_stop
                ],
                crossovers[memory_start:memory_stop],
            )

        # A small, acquisition-ranked global reserve permits recovery when a
        # local feasible component contains no useful unexplored neighbors.
        reserve_ids = torch.randperm(
            self.structure.shape[0], generator=self.gen
        )[:max(1, n // 8)]
        reserve = self.structure[reserve_ids]
        return self._filter(
            torch.cat(
                [neighbors, mutants, bridges, crossovers, reserve], dim=0
            )
        )

    def optimize_and_query(
        self, acq_function: Callable[[torch.Tensor], torch.Tensor]
    ) -> bool:
        """Evaluates one unseen acquisition maximizer and returns whether it queried."""
        candidates = self._candidates()
        if not candidates.shape[0]:
            candidates = self._filter(self.structure)
        if not candidates.shape[0]:
            # Enlarging the free archive does not consume objective queries.
            for _ in range(2):
                self._n_structure *= 2
                self._learn_allowed_transitions()
                candidates = self._candidates()
                if candidates.shape[0]:
                    break
        if not candidates.shape[0]:
            # An exhausted finite feasible domain cannot support distinct queries.
            return False

        with torch.no_grad():
            values = acq_function(candidates)
            values = torch.nan_to_num(
                values, nan=-1e30, posinf=1e30, neginf=-1e30
            )
            if not self._fast:
                refined = self._refine_candidates(candidates, values)
                if refined.shape[0]:
                    refined_values = torch.nan_to_num(
                        acq_function(refined),
                        nan=-1e30, posinf=1e30, neginf=-1e30,
                    )
                    candidates = torch.cat([candidates, refined], dim=0)
                    values = torch.cat([values, refined_values], dim=0)

            # Relative jitter breaks genuine ties without overwhelming small
            # expected improvements on low-amplitude objectives.
            tie_scale = 1e-12 * max(1e-12, float(values.abs().max()))
            values = values + tie_scale * torch.rand(
                values.shape, generator=self.gen, dtype=torch.double
            )
            best = candidates[int(values.argmax())].unsqueeze(0)

        key = best.contiguous().numpy()[0].tobytes()
        self._seen.add(key)
        result = self.eval_fn(best).detach().reshape(1, 1).to(
            device="cpu", dtype=torch.double
        )
        self.train_x = torch.cat([self.train_x, best], dim=0)
        self.train_y = torch.cat([self.train_y, result], dim=0)

        value = float(result.item())
        if math.isfinite(value):
            self._known_feasible.add(key)
        if math.isfinite(value) and value > self._best:
            self._best = value
            self._stall = 0
        else:
            self._stall += 1
        return True

    def run(self, iterations: int) -> float:
        """Uses the supplied starting data, queries once per step, and returns the best."""
        if self.train_x is None or self.train_y is None:
            return 0.0
        started = time.monotonic()
        previous_threads = torch.get_num_threads()
        # Small factorizations and categorical comparisons otherwise pay
        # disproportionate thread-launch costs. Restore the caller's setting.
        try:
            if previous_threads != 1:
                torch.set_num_threads(1)
            self.train_x = self.train_x.detach().to(
                device="cpu", dtype=torch.long
            )
            self.train_y = self.train_y.detach().reshape(-1, 1).to(
                device="cpu", dtype=torch.double
            )
            finite_y = self.train_y.reshape(-1)
            finite_y = finite_y[torch.isfinite(finite_y)]
            self._best = float(finite_y.max()) if finite_y.numel() else 0.0
            self._seen = {
                row.tobytes() for row in self.train_x.contiguous().numpy()
            }
            self._known_feasible = set()
            self._stall = 0
            self._fast = False
            self._learn_allowed_transitions()
            model = None

            with torch.no_grad():
                for step in range(max(0, iterations)):
                    self._step = step
                    # Reserve time for all remaining real queries on slow CPUs.
                    # The reduced mode still uses mean, uncertainty and
                    # structured candidates; it does not switch to random search.
                    elapsed = time.monotonic() - started
                    warmup = max(1, int(math.sqrt(max(1, iterations))))
                    projected = (
                        elapsed * max(1, iterations) / max(1, step)
                    )
                    self._fast = (
                        self._fast
                        or elapsed > 40.0
                        or (step >= warmup and projected > 48.0)
                    )
                    if model is None or not self._fast or step % 2 == 0:
                        model = self.fit_surrogate()
                    if not self.optimize_and_query(self.get_acquisition(model)):
                        break
            return float(self._best)
        finally:
            if torch.get_num_threads() != previous_threads:
                torch.set_num_threads(previous_threads)

# Evaluation is performed by the caller; importing this module has no side effects.
