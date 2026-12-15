import math
from typing import Callable, Dict, Tuple

import torch

# Surrogate Model Logic

class Surrogate:
    """Small ensemble of exact GPs with complementary sequence kernels."""

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Fits interaction-aware GPs to finite observations and returns None."""
        x = train_x.detach().to(device="cpu", dtype=torch.long)
        y = train_y.detach().reshape(-1).to(device="cpu", dtype=torch.double)
        mask = torch.isfinite(y)
        self.x = x[mask]
        y = y[mask]
        self.length = x.shape[1]
        self.models = []
        self.weights = torch.empty(0, dtype=torch.double)

        self.y_mean = float(y.mean()) if y.numel() else 0.0
        scale = float(y.std(unbiased=False)) if y.numel() > 1 else 0.0
        # A tied dataset contains no evidence that the entire objective is flat.
        self.y_std = scale if scale > 1e-10 else math.sqrt(1.0 / 12.0)
        self.y = (y - self.y_mean) / self.y_std
        if not y.numel():
            return

        dist, interactions, local, long_local, windows = self._features(
            self.x, self.x, include_long=True
        )
        L = max(1, self.length)
        scales = sorted(set(float(L ** p) for p in (0.0, 0.25, 0.5, 0.75, 1.0)))
        # Negative identifiers denote individual motif widths. Keep the
        # original mixtures when the observations cannot distinguish widths.
        window_options = tuple(
            -float(width)
            for width in sorted(windows)
            if not torch.equal(windows[width], local)
            and not torch.equal(windows[width], long_local)
        )
        fits = []
        for ell in scales:
            radial = torch.exp(-dist / ell)
            for mix in (0.0, 0.5, 1.0, 2.0, 3.0) + window_options:
                # Individual widths prevent an informative interaction order
                # from being diluted by shorter or nearly identity kernels.
                if mix not in (0.0, 0.5) and ell != scales[0]:
                    continue
                if mix < 0.0:
                    kernel = windows[int(-mix)]
                elif mix == 3.0:
                    if torch.equal(long_local, local):
                        continue
                    kernel = long_local
                elif mix == 2.0:
                    kernel = local
                else:
                    kernel = (1.0 - mix) * radial + mix * interactions
                fit = self._factor(kernel)
                if fit is None:
                    continue
                chol, alpha = fit
                evidence = (
                    -0.5 * (self.y @ alpha)
                    - torch.log(torch.diagonal(chol)).sum()
                )
                if bool(torch.isfinite(evidence)):
                    fits.append((float(evidence), ell, mix, chol, alpha))

        if fits:
            # Evidence alone can favor a brittle resolution on sparse data.
            # Require the new widths to predict held-out observations at
            # least as well as the evidence-selected original local model.
            references = [item for item in fits if item[2] in (2.0, 3.0)]
            if references:
                reference = max(references, key=lambda item: item[0])
                reference_loo = self._loo_score(reference[3], reference[4])
                if math.isfinite(reference_loo):
                    fits = [
                        item for item in fits
                        if item[2] >= 0.0
                        or self._loo_score(item[3], item[4]) >= reference_loo
                    ]

            fits.sort(key=lambda item: item[0], reverse=True)
            # All motif resolutions share one prediction slot. Global
            # Hamming and pairwise models remain complementary alternatives.
            selected = []
            families = set()
            for item in fits:
                family = (
                    2.0 if item[2] >= 2.0 or item[2] < 0.0 else item[2]
                )
                if family in families:
                    continue
                selected.append(item)
                families.add(family)
                if len(selected) == 3:
                    break
            fits = selected
            evidence = torch.tensor([item[0] for item in fits], dtype=torch.double)
            # Tempered evidence avoids brittle kernel switches with little data.
            self.weights = torch.softmax(0.5 * (evidence - evidence.max()), dim=0)
            self.models = [item[1:] for item in fits]

    @staticmethod
    def _hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a.unsqueeze(1) != b.unsqueeze(0)).sum(-1).to(torch.double)

    @staticmethod
    def _features(
        a: torch.Tensor,
        b: torch.Tensor,
        include_long: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[int, torch.Tensor],
    ]:
        equal = a.unsqueeze(1) == b.unsqueeze(0)
        L = a.shape[1]
        matches = equal.sum(-1).to(torch.double)
        agreement = matches / max(1, L)
        windows = {}
        if L > 1:
            window = equal[..., :-1] & equal[..., 1:]
            adjacent = window.sum(-1).to(torch.double) / (L - 1)
            windows[2] = 0.25 * agreement + 0.75 * adjacent
            motifs = adjacent.clone()
            longer = torch.zeros_like(adjacent)
            width, levels, long_levels = 2, 1, 0
            limit = min(L, max(2, int(math.sqrt(L))))
            # Reuse the same geometric-window computation for both pooled
            # and resolution-specific kernels. No subsets are enumerated.
            extended_limit = max(limit, L // 2) if include_long else limit
            while 2 * width <= extended_limit:
                window = window[..., :-width] & window[..., width:]
                width *= 2
                similarity = (
                    window.sum(-1).to(torch.double) / (L - width + 1)
                )
                windows[width] = 0.25 * agreement + 0.75 * similarity
                if width <= limit:
                    motifs += similarity
                    levels += 1
                else:
                    longer += similarity
                    long_levels += 1
            motifs /= levels
            longer = longer / long_levels if long_levels else motifs
        else:
            adjacent = agreement
            motifs = agreement
            longer = agreement

        # Exact window agreement is a categorical product kernel. Every
        # alternative is PSD with unit diagonal, including its additive
        # component for transferring information between imperfect matches.
        interactions = (
            0.5 * agreement.square() + 0.25 * adjacent + 0.25 * motifs
        )
        local = 0.25 * agreement + 0.75 * motifs
        long_local = 0.25 * agreement + 0.75 * longer
        return L - matches, interactions, local, long_local, windows

    def _factor(self, kernel: torch.Tensor):
        eye = torch.eye(kernel.shape[0], dtype=torch.double)
        for jitter in (1e-3, 1e-2, 1e-1):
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

    @staticmethod
    def _loo_score(chol: torch.Tensor, alpha: torch.Tensor) -> float:
        """Returns exact GP leave-one-out log density up to a shared constant."""
        try:
            # For precision Q, the held-out residual is alpha_i / Q_ii
            # and its predictive variance is 1 / Q_ii. One inverse replaces
            # fitting a separate GP for each held-out observation.
            diagonal = torch.cholesky_inverse(chol).diagonal()
            if not bool(torch.isfinite(diagonal).all()):
                return -math.inf
            diagonal = diagonal.clamp_min(1e-12)
            score = 0.5 * (
                diagonal.log() - alpha.square() / diagonal
            ).sum()
            return float(score) if bool(torch.isfinite(score)) else -math.inf
        except RuntimeError:
            return -math.inf

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns predictive mean and variance, including between-model uncertainty."""
        x = x.detach().to(device="cpu", dtype=torch.long).reshape(-1, self.length)
        count = x.shape[0]
        mean = torch.full((count,), self.y_mean, dtype=torch.double)
        variance = torch.full((count,), self.y_std ** 2, dtype=torch.double)
        if not self.models or count == 0:
            return mean, variance

        # Extend the window computation only if a selected kernel needs it.
        # Resolution selection adds no extra triangular prediction solves.
        short_limit = max(2, int(math.sqrt(self.length)))
        use_long = any(
            parameters[1] == 3.0 or -parameters[1] > short_limit
            for parameters in self.models
        )
        # Bound the temporary comparison tensor independently of sequence size.
        chunk = max(16, min(512, 2000000 // max(1, len(self.x) * self.length)))
        for start in range(0, count, chunk):
            stop = min(count, start + chunk)
            dist, interactions, local, long_local, windows = self._features(
                x[start:stop], self.x, include_long=use_long
            )
            first = torch.zeros(stop - start, dtype=torch.double)
            second = torch.zeros_like(first)
            for weight, parameters in zip(self.weights, self.models):
                ell, mix, chol, alpha = parameters
                if mix < 0.0:
                    kernel = windows[int(-mix)]
                elif mix == 3.0:
                    kernel = long_local
                elif mix == 2.0:
                    kernel = local
                else:
                    kernel = (
                        (1.0 - mix) * torch.exp(-dist / ell)
                        + mix * interactions
                    )
                try:
                    mu = kernel @ alpha
                    solved = torch.linalg.solve_triangular(
                        chol, kernel.t(), upper=False
                    )
                    var = (1.0 - solved.square().sum(0)).clamp_min(1e-10)
                    if not bool(torch.isfinite(mu).all() & torch.isfinite(var).all()):
                        raise RuntimeError("Nonfinite GP prediction")
                except RuntimeError:
                    mu = torch.zeros(stop - start, dtype=torch.double)
                    var = torch.ones_like(mu)
                first += weight * mu
                second += weight * (var + mu.square())

            mean[start:stop] = self.y_mean + self.y_std * first
            variance[start:stop] = (
                (second - first.square()).clamp_min(1e-10) * self.y_std ** 2
            )
        return mean, variance.clamp_min(1e-14)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns predictive mean and standard deviation for compatibility."""
        mean, variance = self.predict(x)
        return mean, variance.sqrt()

# BOLoop Logic

class BayesianOptimizationLoop:
    """Constrained BO with conditional mutations and multiscale recombination."""

    def __init__(
        self,
        eval_fn: Callable,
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
        self._archive = torch.empty((0, self.seq_length), dtype=torch.long)
        self._step = 0
        self._stall = 0
        self._best = -math.inf
        self._patience = max(2, int(math.ceil(math.sqrt(self.seq_length))))
        self._structure_size = None
        self.allowed = None
        self.edge_codes = torch.empty(0, dtype=torch.long)
        self._patches = []

    def initialize_dataset(self, n_points: int) -> None:
        """Explicitly initializes absent data and returns None; run never calls this."""
        if self.train_x is not None and self.train_y is not None:
            return
        self.train_x = self.eval_fn.sample_initial(n_points).to(
            device="cpu", dtype=torch.long
        )
        self.train_y = self.eval_fn(self.train_x).reshape(-1, 1).to(
            device="cpu", dtype=torch.double
        )

    @staticmethod
    def _key(x: torch.Tensor) -> bytes:
        return x.contiguous().numpy().tobytes()

    def _unseen(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        x = torch.unique(x, dim=0)
        keep = torch.tensor(
            [self._key(row) not in self._seen for row in x],
            dtype=torch.bool,
        )
        return x[keep]

    def _learn_allowed_transitions(self) -> None:
        # Free draws supply structural evidence and donors, not objective labels.
        L, v = self.seq_length, self.num_states
        if self._structure_size is None:
            self._structure_size = max(64, min(2048, 4 * L + 4 * v * v))
        extra = self.eval_fn.sample_initial(self._structure_size).to(
            device="cpu", dtype=torch.long
        )
        finite = torch.isfinite(self.train_y).flatten()
        self.structure = torch.unique(
            torch.cat([extra, self.train_x[finite]], dim=0), dim=0
        )
        x = self.structure
        self.edge_codes = torch.unique(
            (x[:, :-1] * v + x[:, 1:]).reshape(-1), sorted=True
        )
        # Dense lookup is faster for ordinary alphabets; sparse lookup bounds
        # memory when category indices have a much larger range.
        if v * v <= 1000000:
            self.allowed = torch.zeros((v, v), dtype=torch.bool)
            if L > 1:
                self.allowed[x[:, :-1].reshape(-1), x[:, 1:].reshape(-1)] = True
        else:
            self.allowed = None

    def _edge_allowed(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if self.allowed is not None:
            return self.allowed[left, right]
        code = left * self.num_states + right
        if self.edge_codes.numel() == 0:
            return torch.zeros_like(code, dtype=torch.bool)
        index = torch.searchsorted(self.edge_codes, code)
        safe_index = index.clamp_max(self.edge_codes.numel() - 1)
        return (index < self.edge_codes.numel()) & (
            self.edge_codes[safe_index] == code
        )

    def fit_surrogate(self) -> Surrogate:
        """Fits and returns the objective GP ensemble, excluding constraint violations."""
        return Surrogate(self.train_x, self.train_y)

    def get_acquisition(
        self, model: Surrogate
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Returns uncertainty-aware UCB weighted by learned feasibility."""
        finite = torch.isfinite(self.train_y).flatten()
        n = max(1, int(finite.sum()))
        period = max(2, int(math.ceil(math.log2(n + 1) / 2.0)))
        phase = self._step % period
        base = math.sqrt(math.log(n + 2.0))
        if phase == period - 1:
            beta = 2.0 * base
        elif phase == 0:
            beta = 0.5 * base
        else:
            beta = base
        beta += math.sqrt(math.log1p(self._stall / self._patience))

        has_failures = not bool(finite.all())
        labels = finite.to(torch.double)
        prior_feasibility = (float(labels.sum()) + 1.0) / (len(labels) + 2.0)
        constraint_scale = max(1.0, self.seq_length ** 0.25)

        def acq(x: torch.Tensor) -> torch.Tensor:
            mean, variance = model.predict(x)
            std = variance.clamp_min(1e-14).sqrt()
            score = (mean + beta * std).clamp_min(0.0)

            if has_failures:
                # Violations train a separate local feasibility estimate, never
                # the objective regression. Distant points retain a beta prior.
                probabilities = torch.empty(len(x), dtype=torch.double)
                for start in range(0, len(x), 256):
                    stop = min(len(x), start + 256)
                    dist = Surrogate._hamming(x[start:stop], self.train_x)
                    weights = torch.exp(-dist / constraint_scale)
                    probabilities[start:stop] = (
                        2.0 * prior_feasibility + weights @ labels
                    ) / (2.0 + weights.sum(-1))
                score *= probabilities.clamp(1e-6, 1.0)

            # Only resolve numerical ties randomly; this does not replace UCB.
            if score.numel():
                epsilon = 1e-10 * (1.0 + float(std.max()))
                score += epsilon * torch.rand(
                    score.shape, dtype=torch.double, generator=self.gen
                )
            return score

        return acq

    def _conditional_mutations(
        self, parents: torch.Tensor, edit_counts: torch.Tensor
    ) -> torch.Tensor:
        # Sequential conditional edits preserve the learned transition support.
        cand = parents.clone()
        if len(cand) == 0:
            return cand
        L, v = self.seq_length, self.num_states
        attempts = max(2, min(8, int(math.ceil(math.log2(v + 1)))))
        for edit in range(int(edit_counts.max())):
            rows = torch.nonzero(edit_counts > edit).flatten()
            if rows.numel() == 0:
                break
            positions = torch.randint(L, (len(rows),), generator=self.gen)
            source = torch.randint(
                len(self.structure), (len(rows), attempts), generator=self.gen
            )
            tokens = self.structure[source, positions[:, None]]
            valid = tokens != cand[rows, positions][:, None]
            if L > 1:
                previous = cand[rows, (positions - 1).clamp_min(0)][:, None]
                following = cand[rows, (positions + 1).clamp_max(L - 1)][:, None]
                valid &= (
                    (positions == 0)[:, None]
                    | self._edge_allowed(previous, tokens)
                )
                valid &= (
                    (positions == L - 1)[:, None]
                    | self._edge_allowed(tokens, following)
                )
            possible = valid.any(dim=1)
            choice = valid.long().argmax(dim=1)
            replacement = tokens[torch.arange(len(rows)), choice]
            cand[rows[possible], positions[possible]] = replacement[possible]
        return cand

    def _bridge_mutations(
        self, parents: torch.Tensor, width_limit: int
    ) -> torch.Tensor:
        # Condition the donor on the requested bridge instead of repeatedly
        # drawing incompatible fragments. Interior transitions are inherited
        # from a feasible donor; only the two junctions need checking here.
        count, L = parents.shape
        if count == 0 or L < 2:
            return parents.clone()

        pool = self.structure
        prior = torch.full(
            (len(pool),), 1.0 / max(1, len(pool)), dtype=torch.double
        )
        finite = torch.isfinite(self.train_y).flatten()
        known = self.train_x[finite]
        values = self.train_y.flatten()[finite]
        if len(known):
            k = max(1, int(math.ceil(math.sqrt(len(known)))))
            cutoff = torch.topk(values, min(k, len(values))).values[-1]
            elites = known[values >= cutoff]
            pool = torch.cat([pool, elites], dim=0)
            prior = torch.cat([
                0.5 * prior,
                torch.full(
                    (len(elites),), 0.5 / len(elites), dtype=torch.double
                ),
            ])
        if len(pool) == 0:
            return parents.clone()

        limit = max(1, min(L - 1, int(width_limit)))
        u = torch.rand(count, dtype=torch.double, generator=self.gen)
        widths = torch.exp(u * math.log(limit)).ceil().long().clamp(1, limit)
        starts = (
            torch.rand(count, dtype=torch.double, generator=self.gen)
            * (L - widths + 1)
        ).long()
        stops = starts + widths
        pivots = starts + (
            torch.rand(count, dtype=torch.double, generator=self.gen) * widths
        ).long()
        rows = torch.arange(count)

        # A changed interior pivot prevents sampling an unchanged fragment.
        # Inspect only three donor positions, avoiding a count-by-pool-by-L
        # comparison tensor even when the free structural library is large.
        valid = pool[:, pivots].t() != parents[rows, pivots][:, None]
        previous = parents[rows, (starts - 1).clamp_min(0)][:, None]
        following = parents[rows, stops.clamp_max(L - 1)][:, None]
        valid &= (
            (starts == 0)[:, None]
            | self._edge_allowed(previous, pool[:, starts].t())
        )
        valid &= (
            (stops == L)[:, None]
            | self._edge_allowed(pool[:, stops - 1].t(), following)
        )

        possible = valid.any(dim=1)
        result = parents.clone()
        if not bool(possible.any()):
            return result

        rows = torch.nonzero(possible).flatten()
        weights = valid[rows].to(torch.double) * prior[None, :]
        selected = torch.multinomial(
            weights, 1, replacement=True, generator=self.gen
        ).flatten()
        donors = pool[selected]
        positions = torch.arange(L)[None, :]
        segment = (
            (positions >= starts[rows][:, None])
            & (positions < stops[rows][:, None])
        )
        trial = torch.where(segment, donors, parents[rows])

        # This is a structural proposal, not a feasibility guarantee for
        # unknown global constraints. The real query still decides feasibility.
        # Whole donor copies are not optimization proposals.
        useful = (trial != donors).any(dim=1)
        result[rows[useful]] = trial[useful]
        return result

    def _remember_patch(self, child: torch.Tensor, value: float) -> None:
        """Stores a directed finite-score contrast as a recombination hypothesis."""
        if not math.isfinite(value):
            return
        finite = torch.isfinite(self.train_y).flatten()
        if not bool(finite.any()):
            return

        known = self.train_x[finite]
        values = self.train_y.flatten()[finite]
        distance = (known != child).sum(dim=1)
        nearest = distance == distance.min()
        # A tied endpoint should not hide an equally close, evaluated
        # contrast. Do not reach farther merely to manufacture a gain.
        informative = nearest & (values != value)
        if not bool(informative.any()):
            return
        reference = values.masked_fill(~informative, -math.inf)
        index = int(reference.argmax())
        gain = value - float(values[index])
        support = child != known[index]
        edits = int(support.sum())
        if gain == 0.0 or edits == 0:
            return

        # A damaging evaluated edit also supplies information: its reverse
        # restores the better observed endpoint. Retaining this direction
        # helps transfer useful alleles even when most new trials lose score.
        donor = child if gain > 0.0 else known[index]
        priority = abs(gain) / math.sqrt(edits)

        # Repeated rediscovery of the same replacement must not flood the
        # library and crowd out other linked changes. Context dependence is
        # still handled by acquisition scoring, not by synthetic labels.
        for position, (old_donor, old_support, old_priority) in enumerate(
            self._patches
        ):
            if torch.equal(support, old_support) and torch.equal(
                donor[support], old_donor[support]
            ):
                if priority > old_priority:
                    self._patches[position] = (
                        donor.clone(), support.clone(), priority
                    )
                return

        self._patches.append(
            (donor.clone(), support.clone(), priority)
        )

    def _patch_mutations(self, parents: torch.Tensor) -> torch.Tensor:
        """Returns applicable linked transfers with compact and anchored variants."""
        result = parents.clone()
        if len(parents) == 0 or not self._patches:
            return result

        patch_donors = torch.stack([patch[0] for patch in self._patches])
        patch_support = torch.stack([patch[1] for patch in self._patches])
        weights = torch.tensor(
            [patch[2] for patch in self._patches], dtype=torch.double
        )
        weights = weights.clamp_min(torch.finfo(torch.double).tiny)
        weights /= weights.max()

        # Incumbents often already contain the highest-priority patches.
        # Condition sampling on applicability instead of repeatedly drawing
        # inert edits and silently falling back to unguided mutations.
        applicable = (
            (parents[:, None, :] != patch_donors[None, :, :])
            & patch_support[None, :, :]
        ).any(dim=2)
        probabilities = applicable.to(torch.double) * weights[None, :]
        rows = torch.nonzero(probabilities.sum(dim=1) > 0.0).flatten()
        if rows.numel() == 0:
            return result

        selected = torch.multinomial(
            probabilities[rows], 1, replacement=True, generator=self.gen
        ).flatten()
        base = parents[rows]
        donors = patch_donors[selected]
        support = patch_support[selected]
        different = base != donors

        # Preserve the original linked move: shared anchors make all edges
        # inherit their position-specific support from the two endpoints.
        starts = different.clone()
        starts[:, 1:] &= ~different[:, :-1]
        component = (starts.long().cumsum(dim=1) - 1).clamp_min(0)
        votes = torch.zeros_like(component)
        votes.scatter_add_(1, component, (support & different).long())
        take = (votes.gather(1, component) > 0) & different
        expanded = torch.where(take, donors, base)
        expanded_ok = (expanded != base).any(dim=1)
        expanded_ok &= (expanded != donors).any(dim=1)

        # Expanding a patch in a new background can overwrite unrelated
        # improvements. Also propose its exact observed support when the
        # learned transition model permits it. Keep all linked sites together;
        # a finite-score contrast does not establish individual-site effects.
        compact = torch.where(support, donors, base)
        compact_ok = (compact != base).any(dim=1)
        compact_ok &= (compact != donors).any(dim=1)
        if self.seq_length > 1:
            compact_ok &= self._edge_allowed(
                compact[:, :-1], compact[:, 1:]
            ).all(dim=1)

        # Retain both move scales rather than replacing the successful
        # anchored operator. The acquisition, not an assumed additive gain,
        # decides which proposed combinations deserve a real query.
        prefer_compact = (torch.arange(len(rows)) % 2 == 0) | ~expanded_ok
        use_compact = compact_ok & prefer_compact
        trial = torch.where(use_compact[:, None], compact, expanded)
        useful = use_compact | expanded_ok
        result[rows[useful]] = trial[useful]
        return result

    def _component_crossover(
        self, parents: torch.Tensor, donors: torch.Tensor
    ) -> torch.Tensor:
        """Returns mosaics formed by exchanging complete disagreement runs."""
        count, L = parents.shape
        if count == 0 or L < 2:
            return parents.clone()

        different = parents != donors
        starts = different.clone()
        starts[:, 1:] &= ~different[:, :-1]
        component = starts.long().cumsum(dim=1) - 1
        total = starts.sum(dim=1)
        available = total.clamp_min(1).to(torch.double)

        # Equal tokens separate disagreement runs. Swapping a whole run
        # therefore inherits every transition, at its original position,
        # from one of the two parents. Several runs can move together without
        # passing through infeasible single-token intermediates.
        first = (
            torch.rand(count, dtype=torch.double, generator=self.gen)
            * available
        ).long()
        offset = 1 + (
            torch.rand(count, dtype=torch.double, generator=self.gen)
            * (available - 1.0)
        ).long()
        blocked = (first + offset) % total.clamp_min(1)

        # Log-uniform move sizes cover sparse and coordinated recombination.
        # Force one exchanged run and retain another to avoid donor copies.
        u = torch.rand(count, dtype=torch.double, generator=self.gen)
        probability = torch.exp(u * available.log()) / available
        decisions = torch.rand(
            (count, L), dtype=torch.double, generator=self.gen
        ) < probability[:, None]
        take = decisions.gather(1, component.clamp_min(0))
        take |= component == first[:, None]
        take &= component != blocked[:, None]
        take &= different & (total >= 2)[:, None]
        return torch.where(take, donors, parents)

    def _diverse_indices(
        self, cand: torch.Tensor, scores: torch.Tensor, count: int
    ) -> torch.Tensor:
        """Returns high-acquisition indices separated in Hamming distance."""
        separation = max(1, int(round(self.seq_length ** 0.25)))
        remaining = scores.clone()
        indices = []
        for _ in range(min(count, len(cand))):
            index = int(remaining.argmax())
            if not math.isfinite(float(remaining[index])):
                break
            indices.append(index)
            distance = (cand != cand[index]).sum(dim=1)
            remaining[distance < separation] = -math.inf
        return torch.tensor(indices, dtype=torch.long)

    def _refine_candidates(
        self, cand: torch.Tensor, scores: torch.Tensor
    ) -> torch.Tensor:
        # A second acquisition-search generation spends computation, not
        # objective calls. No surrogate prediction becomes a training label.
        if len(cand) == 0:
            return cand
        L = self.seq_length
        count = max(2, int(math.ceil(math.log2(len(self.train_x) + 1))))
        indices = self._diverse_indices(cand, scores, count)
        if indices.numel() == 0:
            return torch.empty((0, L), dtype=torch.long)

        # Diversified centers keep refinement from spending its whole budget
        # on nearly identical siblings of the current incumbent.
        size = max(64, min(384, 2 * L + 2 * len(self.train_x)))
        centers = cand[indices]
        parents = centers[torch.arange(size) % len(centers)]
        proposals = parents.clone()
        half = size // 2
        width_limit = max(2, int(math.ceil(math.sqrt(L))))
        proposals[:half] = self._bridge_mutations(
            parents[:half], width_limit
        )
        edits = torch.ones(size - half, dtype=torch.long)
        if L > 1:
            edits[len(edits) // 2:] = 2
        proposals[half:] = self._conditional_mutations(parents[half:], edits)

        # Combine observed linked improvements with acquisition-selected
        # mosaics before spending a query. This creates a second generation
        # of recombination, rather than refining only by unguided local edits.
        # Keep most ordinary mutations, and retain them when a patch is inert.
        if self._patches:
            rows = torch.randperm(size, generator=self.gen)[:max(1, size // 3)]
            patched = self._patch_mutations(parents[rows])
            useful = (patched != parents[rows]).any(dim=1)
            proposals[rows[useful]] = patched[useful]

        changed = (proposals != parents).any(dim=1)
        return self._unseen(proposals[changed])

    def _candidates(self) -> torch.Tensor:
        finite = torch.isfinite(self.train_y).flatten()
        seeds = self.train_x[finite]
        y = self.train_y.flatten()[finite]
        if len(seeds) == 0:
            return torch.empty((0, self.seq_length), dtype=torch.long)

        L, v = self.seq_length, self.num_states
        # Reserve part of the former pool budget for acquisition refinement.
        n = max(256, min(1152, 6 * L + 3 * len(seeds)))
        k = max(1, int(math.ceil(math.sqrt(len(seeds)))))
        cutoff = torch.topk(y, min(k, len(y))).values[-1]
        elite = (y >= cutoff).to(torch.double)

        # Include every observation tied at the elite threshold. Arbitrary
        # top-k tie breaking otherwise collapses the search to a few parents.
        plateau = min(1.0, self._stall / (2.0 * self._patience))
        explore = 0.2 + 0.3 * plateau
        # A top-k cutoff can include almost the entire dataset on a sparse
        # plateau, accidentally giving a rare improvement negligible weight.
        # Balance threshold elites with all tied incumbents; retain the
        # existing uniform exploration component and its stall adaptation.
        incumbent = (y == y.max()).to(torch.double)
        exploitation = (
            0.5 * elite / elite.sum()
            + 0.5 * incumbent / incumbent.sum()
        )
        seed_weights = (
            (1.0 - explore) * exploitation
            + explore / len(seeds)
        )
        parent_index = torch.multinomial(
            seed_weights, n, replacement=True, generator=self.gen
        )
        parents = seeds[parent_index]
        cand = parents.clone()
        keep = torch.ones(n, dtype=torch.bool)

        n_cross = n // 2 if L > 1 else 0
        if n_cross:
            donor_index = torch.multinomial(
                seed_weights, n_cross, replacement=True, generator=self.gen
            )
            donors = seeds[donor_index].clone()
            use_structure = torch.rand(
                n_cross, dtype=torch.double, generator=self.gen
            ) < (0.25 + 0.25 * plateau)
            free_rows = torch.randint(
                len(self.structure), (n_cross,), generator=self.gen
            )
            donors[use_structure] = self.structure[free_rows[use_structure]]

            # Log-uniform widths retain short building blocks, while a broad
            # component can cross valleys requiring coordinated changes.
            u = torch.rand(n_cross, dtype=torch.double, generator=self.gen)
            widths = torch.exp(u * math.log(max(1, L))).ceil().long().clamp(1, L)
            broad = n_cross // 2
            widths[:broad] = torch.randint(
                1, L + 1, (broad,), generator=self.gen
            )
            starts = (
                torch.rand(n_cross, dtype=torch.double, generator=self.gen)
                * (L - widths + 1)
            ).long()
            stops = starts + widths

            # Move each junction outward to an observed legal transition.
            # Donor interiors and parent exteriors are already known feasible
            # under this structural approximation.
            base = parents[:n_cross]
            left_ok = torch.ones((n_cross, L + 1), dtype=torch.bool)
            right_ok = torch.ones_like(left_ok)
            left_ok[:, 1:L] = self._edge_allowed(base[:, :-1], donors[:, 1:])
            right_ok[:, 1:L] = self._edge_allowed(donors[:, :-1], base[:, 1:])
            cuts = torch.arange(L + 1)[None, :]
            left = torch.where(
                left_ok & (cuts <= starts[:, None]), cuts, -1
            ).max(dim=1).values
            right = torch.where(
                right_ok & (cuts >= stops[:, None]), cuts, L + 1
            ).min(dim=1).values
            positions = torch.arange(L)[None, :]
            segment = (positions >= left[:, None]) & (positions < right[:, None])
            cand[:n_cross] = torch.where(segment, donors, base)

            # Complement contiguous fragments with coordinated, separated
            # building blocks. Retain the original proposal when the parents
            # have too few common anchors for a meaningful mosaic.
            n_mosaic = n_cross // 3
            if n_mosaic:
                mosaic = self._component_crossover(
                    base[:n_mosaic], donors[:n_mosaic]
                )
                changed = (mosaic != base[:n_mosaic]).any(dim=1)
                cand[:n_mosaic] = torch.where(
                    changed[:, None], mosaic, cand[:n_mosaic]
                )

            # Do not turn recombination into repeatedly evaluating free draws.
            keep[:n_cross] &= (cand[:n_cross] != donors).any(dim=1)

        n_local = n - n_cross
        radius = min(
            L,
            max(1, int(math.ceil(math.sqrt(L)))),
            max(1, int(round(L ** 0.25))) + self._stall // self._patience,
        )
        edit_counts = torch.randint(
            1, radius + 1, (n_local,), generator=self.gen
        )
        # Preserve single-edit hill climbing alongside coordinated moves.
        edit_counts[:n_local // 2] = 1
        cand[n_cross:] = self._conditional_mutations(
            parents[n_cross:], edit_counts
        )

        # Short bridges fill the gap between isolated token edits and broad
        # crossover. Unlike outward-moving cuts, they stay in a local region.
        n_bridge = n_local // 3
        if n_bridge:
            rows = torch.arange(n - n_bridge, n)
            bridges = self._bridge_mutations(parents[rows], 2 * radius)
            changed = (bridges != parents[rows]).any(dim=1)
            cand[rows[changed]] = bridges[changed]

        # Allocate a minority of the existing pool to learned linked moves.
        # Keep the original proposal whenever a patch makes no useful change.
        # Broad crossover, bridges, and ordinary mutations remain available,
        # so a successful patch cannot freeze exploration on a plateau.
        if self._patches and n_local:
            count = max(1, n_local // 3)
            rows = n_cross + torch.randperm(
                n_local, generator=self.gen
            )[:count]
            patched = self._patch_mutations(parents[rows])
            changed = (patched != parents[rows]).any(dim=1)
            cand[rows[changed]] = patched[changed]

        keep &= (cand != parents).any(dim=1)
        if L > 1:
            keep &= self._edge_allowed(cand[:, :-1], cand[:, 1:]).all(dim=1)
        return self._unseen(cand[keep])

    def optimize_and_query(
        self, acq_function: Callable[[torch.Tensor], torch.Tensor]
    ) -> bool:
        """Evaluates one unseen acquisition maximizer and returns whether a query occurred."""
        cand = self._candidates()
        if len(self._archive):
            cand = self._unseen(torch.cat([cand, self._archive], dim=0))
        if len(cand) == 0:
            # Exhausted neighborhoods should not silently end a flat search.
            # Feasible draws are only an emergency fallback, not the main search.
            cand = self._unseen(self.structure)
            if len(cand) == 0 and self._structure_size < 4096:
                self._structure_size = min(4096, 2 * self._structure_size)
                self._learn_allowed_transitions()
                cand = self._unseen(self.structure)
        if len(cand) == 0:
            return False

        with torch.no_grad():
            # Archived candidates are rescored under the updated objective
            # and constraint models; acquisition values are never cached.
            scores = torch.nan_to_num(
                acq_function(cand), nan=-1e300, posinf=1e300, neginf=-1e300
            )
            refined = self._refine_candidates(cand, scores)
            if len(refined):
                refined_scores = torch.nan_to_num(
                    acq_function(refined),
                    nan=-1e300,
                    posinf=1e300,
                    neginf=-1e300,
                )
                cand = torch.cat([cand, refined], dim=0)
                scores = torch.cat([scores, refined_scores], dim=0)

            index = int(scores.argmax())
            best = cand[index].unsqueeze(0)

            # Preserve a small, diverse population for subsequent search
            # generations instead of discarding every unqueried alternative.
            # Only eval_fn observations ever enter the training dataset.
            archive_count = 2 * max(
                2, int(math.ceil(math.log2(len(self.train_x) + 1)))
            )
            indices = self._diverse_indices(cand, scores, archive_count)
            self._archive = cand[indices].clone()

        self._seen.add(self._key(best[0]))
        # Exactly one real query. Failed evaluations are retained as constraints.
        y = self.eval_fn(best).detach().reshape(1, 1).to(
            device="cpu", dtype=torch.double
        )
        value = float(y.item())
        # Credit is assigned only after the real query, against earlier data.
        self._remember_patch(best[0], value)
        self.train_x = torch.cat([self.train_x, best], dim=0)
        self.train_y = torch.cat([self.train_y, y], dim=0)
        if math.isfinite(value) and value > self._best:
            self._best = value
            self._stall = 0
        else:
            self._stall += 1
        self._step += 1
        return True

    def run(self, iterations: int) -> float:
        """Uses supplied data for one-query BO iterations and returns the best finite score."""
        if self.train_x is None or self.train_y is None:
            return 0.0

        # Small factorizations suffer from thread-launch overhead. Restore the
        # caller's setting afterward; importing this file has no side effects.
        old_threads = torch.get_num_threads()
        try:
            if old_threads != 1:
                torch.set_num_threads(1)
            self.train_x = self.train_x.detach().to(
                device="cpu", dtype=torch.long
            )
            self.train_y = self.train_y.detach().reshape(-1, 1).to(
                device="cpu", dtype=torch.double
            )
            self._seen = {self._key(row) for row in self.train_x}
            finite_y = self.train_y.flatten()
            finite_y = finite_y[torch.isfinite(finite_y)]
            self._best = float(finite_y.max()) if finite_y.numel() else -math.inf
            self._step = 0
            self._stall = 0
            self._patches = []
            self._archive = torch.empty(
                (0, self.seq_length), dtype=torch.long
            )

            if iterations > 0:
                self._learn_allowed_transitions()
                with torch.no_grad():
                    for _ in range(iterations):
                        model = self.fit_surrogate()
                        if not self.optimize_and_query(self.get_acquisition(model)):
                            break
            return self._best if math.isfinite(self._best) else 0.0
        finally:
            if old_threads != 1:
                torch.set_num_threads(old_threads)


