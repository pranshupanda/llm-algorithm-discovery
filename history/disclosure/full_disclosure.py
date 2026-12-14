"""Structure-learning optimizer for the disclosed noiseless integer Ehrlich benchmark.

Learn support sets by active subalphabet tests. Infer ordered, spaced patterns by
matching their contributions jointly to the products returned by the oracle. All
instance-dependent statistics come from initial, sample, or evaluate.
"""
import time
_t0 = time.monotonic()
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import itertools
_import_time = time.monotonic() - _t0

class Optim:

    def __init__(self, initial, sample, evaluate):
        self.ends = time.monotonic() + 54 - _import_time
        self.bitmemo = {}
        self.rep_off = 0
        self.r = np.random.default_rng(293017)
        (self.c, self.k) = {'s128_easy': (2, 4), 's128_med': (4, 4), 's128_xhard': (8, 4), 's128_hard': (4, 8)}[initial['preset']]
        self.S = 128 // self.c - self.k
        x = np.array(sample(640))
        n = np.bincount((x[:, :-1] * 20 + x[:, 1:]).ravel(), minlength=400).reshape(20, 20)
        self.graph(n)
        legal = self.legal
        self.ev = evaluate
        self.x = list(np.array(initial['x']))
        self.v = list(np.rint(np.array(initial['y']) * self.k ** self.c).astype(int))
        self.known = []
        self.legall = np.ones((21, 21), bool)
        self.legall[:20, :20] = legal
        self.bits = 1 << np.arange(20)

    def graph(self, n):
        # A length-three forbidden cyclic interval per row, starts permuted, with a diagonal override.
        idx = np.arange(20)
        blocks = (idx[None, :] - idx[:, None]) % 20 < 3
        forb = blocks[None, :, :] & ~np.eye(20, dtype=bool)[:, None, :]
        allowed = ~np.any(forb & (n > 0)[:, None, :], axis=-1)
        rows = [np.where(a)[0] for a in allowed]
        match = np.full(20, -1, int)

        def aug(i, seen):
            for j in rows[i]:
                if seen[j]:
                    continue
                seen[j] = 1
                if match[j] < 0 or aug(match[j], seen):
                    match[j] = i
                    return True
            return False
        if all((aug(i, np.zeros(20, bool)) for i in range(20))):
            # alternating cycles relative to one perfect matching give all possible assignments
            row2start = np.argsort(match)
            r = allowed[:, row2start].copy()
            for k in range(20):
                r |= r[:, k, None] & r[k, None, :]
            allowed &= (r & r.T)[:, match]
        safe = ~np.any(allowed[:, :, None] & forb, axis=1)
        prob = 1 - (allowed[:, :, None] * forb).sum(1) / allowed.sum(1, keepdims=True).clip(1)
        self.legal = safe | (n > 0) | np.eye(20, dtype=bool)
        pseudo = n + 0.18 * prob
        self.T = pseudo / pseudo.sum(1, keepdims=True)
        self.pi = (n.sum(1) + 0.015) / (n.sum() + 0.3)

    def check(self):
        if len(self.v) >= 110 or time.monotonic() > self.ends or max(self.v) == self.k ** self.c:
            raise StopIteration

    def observe(self, xs):
        self.check()
        xs = xs[:110 - len(self.v)]
        if any((x.shape != (128,) or x.min() < 0 or x.max() >= 20 for x in xs)):
            raise ValueError('invalid internal candidate')
        ys = self.ev([x.astype(int, copy=False).tolist() for x in xs])
        self.x.extend([x.copy() for x in xs])
        self.v.extend([round(y * self.k ** self.c) if np.isfinite(y) else -1 for y in ys])

    def query(self, x):
        self.observe([x])
        return self.v[-1]

    def prep(self):
        self.orders = a = np.indices((20,) * 4, dtype=np.int8).reshape(4, -1).T.copy()
        self.orderw = w = self.pi[a[:, 0]] * self.T[a[:, 0], a[:, 1]] * self.T[a[:, 1], a[:, 2]] * self.T[a[:, 2], a[:, 3]]
        masks = np.bitwise_or.reduce(1 << a.astype(int), axis=1)
        (self.bags, self.inv) = np.unique(masks, return_inverse=True)
        self.bagw = np.bincount(self.inv, weights=w)
        self.om = masks
        self.bagw /= self.bagw.sum()
        self.known = []
        self.Aneg = []
        self.exists = self.bagw > 0

    def alphabet(self, A):
        # randomized feasible walk, cover all selected symbols in center. Require connectivity for positive probes
        sy = np.where(A & self.bits != 0)[0]
        if len(sy) == 0:
            return None
        if self.k == 8 or (self.c == 8 and any((int(m).bit_count() == 1 for m in self.known))):
            x = self.blockrow(sy)
            if x is not None:
                return x
        sub = self.legal[np.ix_(sy, sy)]
        reach = np.linalg.matrix_power(np.eye(len(sy)) + sub, 6) > 0
        if not reach.all():
            return None
        # low-discrepancy walk in chosen support
        x = self.r.choice(sy, 128)
        counts = np.zeros(20)
        r = self.r.random((128, 20))
        for i in range(1, 128):
            counts[x[i - 1]] += 1
            counts *= 0.95
            x[i] = sy[np.argmin(counts[sy] + r[i, sy] * 1.5 + 100 * ~self.legal[x[i - 1], sy])]
        # Every valid window of alignment starts must have an occurrence of each selected symbol.
        for a in sy:
            if np.diff(np.r_[-1, np.where(x == a)[0], 128]).max() > 128 - (self.S + self.k - 1):
                return None
        return x

    def findbags(self, limit):
        # A zero on an alphabet A certifies some support is contained in its complement E.
        # Search the smallest unexplained negative witness. A positive test excludes every
        # candidate subset of the omitted alphabet, not just those inside the current witness.
        bags = self.bags
        allb = 2 ** 20 - 1
        while len(self.known) < self.c and len(self.v) < limit:
            rem = ~np.isin(bags, self.known) & self.exists
            if not np.any(rem):
                break
            inds = np.where(rem)[0]
            b = bags[inds]
            w = self.bagw[inds] ** 0.85
            w /= w.sum()
            # find tightest unexplained clause
            candidates = [E for E in self.Aneg if all((m & E != m for m in self.known))]
            if not self.known:
                candidates.append(allb)

            def sol(E):
                return np.where(b & E == b)[0]
            if candidates:
                ucount = self.c - len(self.known)
                E = min(candidates, key=lambda e: len(sol(e))) if ucount > 1 else int(np.bitwise_and.reduce(candidates))
                si = sol(E)
                if not len(si):
                    break
                if len(si) == 1:
                    self.known.append(int(b[si[0]]))
                    continue
                # propose sub-E, aim for half prior weight and enlarge positive pruning
                bb = b[si]
                ww = w[si]
                mass = max(1e-12, min(1.0, ww.sum()))
                target = (1.0 - ((1.0 + (1.0 - mass) ** ucount) / 2.0) ** (1 / ucount)) / mass
                target = min(0.5, max(0.04, target))
                ww /= ww.sum()
                opts = []
                opts.extend([int(bb[np.argmax(ww)])] * 2)
                opts.extend((E & ~self.bits[self.bits & E != 0]).tolist())
                if len(bb) <= 48:
                    opts.extend(bb.tolist())
                # draw many random subsets using probability of symbols in candidates
                if len(bb) > 3500:
                    rr = self.r.choice(len(bb), 3500, p=ww)
                    bb = bb[rr]
                    ww = np.full(len(rr), 1 / len(rr))
                prob = np.dot(ww, bb[:, None] & self.bits != 0)
                u = self.r.random((180, 20))
                exc = (u < self.r.uniform(0.04, 0.6, (180, 1))) & (prob > 1e-07)
                tests = E & ~(exc @ self.bits)
                tests = np.unique(np.r_[tests, opts])
                masses = ((tests[:, None] & bb == bb) * ww).sum(1)
                ranks = np.argsort(np.abs(masses - target) + 10 * ((masses > 1 - 1e-14) | (masses < 1e-14)))
                Es = tests[ranks]
            else:
                # Need find a new negative. choose complement of representative from each known bag.
                if self.k == 4 and self.known and (len(self.known) >= self.c - 2):
                    superbag = np.isin(b, self.known)
                    for m in self.known:
                        superbag |= b & m == m
                    if w[~superbag].sum() < 0.05:
                        break
                union = np.zeros(180, dtype=int)
                for q in self.known:
                    sy = self.bits[self.bits & q != 0]
                    union |= self.r.choice(sy, len(union))
                Es = np.unique(allb & ~union)
                bb = b if len(b) < 4000 else self.r.choice(b, 4000, p=w)
                hits = Es[:, None] & bb == bb
                mass = hits @ w if bb is b else hits.mean(1)
                Es = Es[np.argsort(-mass + self.r.random(len(Es)) * 0.025)]
            x = None
            for e in Es:
                if e in self.Aneg:
                    continue
                if not np.any(b & e == b):
                    continue
                x = self.alphabet(allb ^ int(e))
                if x is not None:
                    break
            if x is None:
                break
            v = self.query(x)
            if v == 0:
                self.Aneg.append(int(e))
            elif v > 0:
                self.exists &= bags & e != bags

    def make_domain(self, mask):
        ix = np.where((self.om == mask) & (self.orderw > 0))[0]
        a = self.orders[ix]
        ow = self.orderw[ix]
        S = self.S
        ds = np.array([(i, j, e) for e in (S + 1, S + 2) for j in range(2, e) for i in range(1, j)], dtype=np.int16)
        gaps = np.diff(np.column_stack((np.zeros(len(ds)), ds)), axis=1) - 0.5
        gw = 1 / (gaps.max(1) / S) ** 3
        gw /= gw.sum()
        n = len(ds)
        return Domain(self, np.repeat(a, n, axis=0), np.tile(ds, (len(a), 1)), np.repeat(ow, n) * np.tile(gw, len(a)))

    def fill(self, x):
        active = np.where(x >= 0)[0]
        if not len(active):
            x[:] = self.r.integers(20)
            return
        x[:active[0]] = x[active[0]]
        x[active[-1] + 1:] = x[active[-1]]
        for (p, q) in zip(active[:-1], active[1:]):
            a = x[p]
            b = x[q]
            g = q - p
            if self.legal[a, b]:
                pivot = self.r.integers(1, g + 1)
                x[p + 1:p + pivot] = a
                x[p + pivot:q] = b
            elif g >= 2:
                z = np.where(self.legal[a] & self.legal[:, b])[0]
                if not len(z):
                    x[p + 1:q + 1] = a
                    continue
                pivot = self.r.integers(1, g)
                x[p + 1:p + pivot] = a
                x[p + pivot] = self.r.choice(z)
                x[p + pivot + 1:q] = b
            else:
                x[q] = a

    def many(self, ds, ps, extras, hard=False, force=None):
        # Anchor one draw in each slot, then try overlaying alternative hypotheses.
        c = self.c
        k = self.k
        r = self.r
        L = 128 // c
        sites = np.full(130, 20, dtype=int)
        sy = sites[1:-1]
        leg = self.legall
        hom = {}
        for i in range(c):
            d = ds[i]
            j = r.choice(len(d.w), p=ps[i]) if force is None else force[i]
            aa = d.a[j]
            off = np.r_[0, d.ds[j]]
            hi = max(1, L - 1 - off[-1])
            pos = off + i * L + r.integers(hi)
            if (aa == aa[0]).all():
                if aa[0] not in hom:
                    hom[aa[0]] = i
                    sy[i * L:i * L + L - 1] = aa[0]
            else:
                sy[pos] = aa
        x = sy.copy()
        x[x == 20] = -1
        self.fill(x)
        if extras == 0:
            return x
        for it in range(extras):
            i = it % c
            d = ds[i]
            j = r.choice(len(d.w), p=ps[i])
            off = np.r_[0, d.ds[j]]
            a = d.a[j]
            ix = np.arange(128 - off[-1])[:, None] + off
            eq = sy[ix] == a
            ok = ((sy[ix] == 20) | eq).all(1) & leg[sites[ix], a].all(1) & leg[a, sites[ix + 2]].all(1)
            # Check constraints next to previously placed elements.
            if not ok.any() or np.any(eq.all(1)):
                continue
            cost = eq.sum(1) * 0.7 + (x[ix] == a).sum(1) * 1.1 + r.uniform(0, 1.0, len(ix))
            loc = ix[np.argmax(cost - 1000.0 * ~ok)]
            sy[loc] = a
        active = sy != 20
        x[active] = sy[active]
        if not self.legal[x[:-1], x[1:]].all():
            y = sy.copy()
            y[~active] = -1
            self.fill(y)
            x = y
        return x

    def repair(self, ds, ps, base, tries=8):
        x = base.copy()
        c = self.c
        guard = np.zeros(128, bool)
        leg = self.legall
        r = self.r
        for t in range(tries):
            i = (t + self.rep_off) % c
            d = ds[i]
            q = r.choice(len(d.w), p=ps[i])
            a = d.a[q]
            off = np.r_[0, d.ds[q]]
            ix = np.arange(128 - off[-1])[:, None] + off
            eq = x[ix] == a
            match = eq.sum(1)
            mx = match.max()
            valid = (eq | ~guard[ix]).all(1)
            cost = match + r.uniform(size=len(ix))
            loc = ix[np.argmax(cost - 1000.0 * ~valid)]
            if not valid.any():
                continue
            if mx == self.k:
                guard[loc] = True
                continue
            # make only the changes this alignment wants; patch the neighboring transitions
            if t >= self.c and mx <= self.k - 3:
                continue
            patch = x.copy()
            patch[loc] = a
            keep = guard.copy()
            keep[loc] = True
            bad = np.where(~self.legal[patch[:-1], patch[1:]])[0]
            success = True
            for p in bad:
                if self.legal[patch[p], patch[p + 1]]:
                    continue
                choices = []
                for pos in (p, p + 1):
                    if keep[pos]:
                        continue
                    bef = patch[pos - 1] if pos else 20
                    aft = patch[pos + 1] if pos < 127 else 20
                    z = np.where(leg[bef, :20] & leg[:20, aft])[0]
                    if len(z):
                        choices.append((pos, r.choice(z)))
                if not choices:
                    success = False
                    break
                (pos, aa) = choices[r.integers(len(choices))]
                patch[pos] = aa
            if success:
                x = patch
                guard = keep
        self.rep_off = (self.rep_off + 1) % c
        return x

    def polish(self, x, dr, base, steps=3):
        # Alternating alignment and DP consensus: each hypothesized motif votes at a best matching
        # alignment; a max-sum chain pass optimizes the symbols under the feasibility graph.
        c = self.c
        k = self.k
        r = self.r
        n = 52
        id = np.arange(128)
        rows = r.integers(len(dr[0].a), size=(c, n))
        a = np.concatenate([d.a[q] for (d, q) in zip(dr, rows)])
        off = np.concatenate([d.ds[q] for (d, q) in zip(dr, rows)])
        off = np.column_stack((np.zeros(len(a), np.int16), off))
        start = np.arange(128 - self.S)
        loc = off[:, None, :] + start[None, :, None]
        bad = loc[:, :, -1] >= 128
        loc = loc.clip(0, 127)
        ax = np.arange(len(a))
        invalid = -10000 * ~self.legal
        atoms = np.arange(20)
        back = np.empty((128, 20), np.int16)
        orig = x.copy()
        adh = r.uniform(0.2, 0.8)
        for t in range(steps):
            count = (x[loc] == a[:, None, :]).sum(2) - 15 * bad
            s = (count + r.random(count.shape)).argmax(1)
            ix = loc[ax, s]
            m = count[ax, s]
            w = np.exp(0.6 * (m - k)) + 0.025
            w = w.reshape(c, n)
            w = w / (0.35 + w.mean(1, keepdims=True))
            w = w.ravel()
            votes = np.bincount((ix * 20 + a).ravel(), weights=np.repeat(w, k), minlength=2560).reshape(128, 20)
            votes[id, orig] += adh
            votes[id, x] += 0.14
            v = votes[0]
            for j in range(1, 128):
                z = v[:, None] + invalid
                idx = z.argmax(0)
                v = votes[j] + z[idx, atoms]
                back[j] = idx
            x = x.copy()
            x[-1] = v.argmax()
            for j in range(127, 0, -1):
                x[j - 1] = back[j, x[j]]
        return x

    def fixbest(self, ds, ps, bi):
        # Parallel one-/two-mismatch repairs, weighted by which alignments in an incumbent
        # seem essential. Covers many alternative missing letters without redrawing the solved witnesses.
        r = self.r
        c = self.c
        k = self.k
        x = self.x[bi].copy()
        ed = np.zeros((128, 20))
        protect = np.zeros(128)
        guard = np.zeros(128, bool)
        base = self.v[bi]
        strength = r.uniform(0.35, 1.2)
        for (i, (d, p)) in enumerate(zip(ds, ps)):
            if bi >= d.h.shape[1]:
                continue
            h = d.h[:, bi]
            maxm = h.max()
            mmin = max(1, int(np.ceil(base / k ** (c - 1))))
            # Condition on the incumbent outcome, not just the approximate posterior predicted score.
            mask = (h >= min(maxm, mmin)) & (h < k)
            w = p ** 0.76 * (h >= min(maxm, mmin))
            if w.sum() <= 0:
                w = p.copy()
            w /= w.sum()
            z = p ** 0.66 * mask
            if z.sum() > 0:
                w = 0.44 * w + 0.56 * z / z.sum()
            num = 220
            ix = r.choice(len(w), num, p=w)
            a = d.a[ix]
            ds0 = np.column_stack((np.zeros(num, np.int16), d.ds[ix]))
            st = np.arange(128 - self.S)
            loc = st[None, :, None] + ds0[:, None, :]
            ok = loc[:, :, -1] < 128
            loc = loc.clip(0, 127)
            eq = x[loc] == a[:, None, :]
            hit = eq.sum(2)
            sel = np.argmax(hit + r.random(hit.shape) - 20 * ~ok, axis=1)
            row = np.arange(num)
            pos = loc[row, sel]
            eq = eq[row, sel]
            np.add.at(protect, pos[eq], 1.0 / num)
            np.add.at(ed, (pos[~eq], a[~eq]), 1.0 / num)
            jj = r.integers(num)
            guard[pos[jj, eq[jj]]] = True
        score = ed / (0.08 + protect[:, None]) ** strength
        score *= r.random(ed.shape) ** 0.6
        score[guard] = 0
        top = np.argmax(score, axis=1)
        rank = score[np.arange(128), top]
        order = np.argsort(-rank)
        leg = self.legall
        num = int(r.integers(7, 32))
        fixed = 0
        for pos in order:
            if rank[pos] <= 0 or fixed >= num:
                break
            sym = top[pos]
            patch = x.copy()
            patch[pos] = sym
            ok = True
            for adj in (pos - 1, pos + 1):
                if not 0 <= adj < 128:
                    continue
                if adj < pos and (not self.legal[x[adj], sym]) or (adj > pos and (not self.legal[sym, x[adj]])):
                    if guard[adj]:
                        ok = False
                        break
                    bef = patch[adj - 1] if adj else 20
                    aft = patch[adj + 1] if adj < 127 else 20
                    opts = np.where(leg[bef, :20] & leg[:20, aft])[0]
                    if not len(opts):
                        ok = False
                        break
                    patch[adj] = r.choice(opts)
            if ok:
                guard[pos] = True
                x = patch
                fixed += 1
        return x

    def choose(self, ds, ps, turn):
        # lightweight posterior ensemble for simultaneous hedging and discrimination
        k = self.k
        c = self.c
        r = self.r
        h = 160
        dr = []
        pp = []
        xx = []
        preds = []
        best = max(self.v)
        win = np.where(np.array(self.v) == best)[0]
        bi = int(r.choice(win))
        base = self.x[bi]
        for (i, d) in enumerate(ds):
            # some flattening to encourage alternatives, especially if approximate or symmetric
            w = ps[i] ** (0.87 if k == 8 else 0.86)
            w /= w.sum()
            j = r.choice(len(w), h, p=w)
            D = type(d)(self, d.a[j], d.ds[j], np.full(h, 1 / h))
            dr.append(D)
            pp.append(D.w)
        last = False
        for roll in range(9 if k == 8 else 8):
            if k == 8 and roll in (2, 5, 8) and (best >= k ** c * 0.31):
                x = self.fixbest(ds, ps, bi)
            elif roll == 0:
                x = self.many(dr, pp, 0)
            elif roll in (4, 7) and best >= (k - 2) ** c:
                x = self.repair(dr, pp, base, tries=c + c // 2 * (roll == 7))
            else:
                extras = (r.integers(c, 4 * c + 1) if roll % 2 else r.integers(4 * c, 8 * c + 1)) if k == 4 else r.integers(2, c * (2 + roll % 3) + 1)
                x = self.many(dr, pp, extras)
            if k == 8 and roll in (3, 6, 7):
                x = self.polish(x if roll != 7 or best < k ** c * 0.28 else base, dr, base)
            cnt = np.array([d.predict(x) for d in dr], dtype=np.int32)
            v = np.prod(cnt, axis=0)
            full = (v == k ** c).mean()
            mean = v.mean() / k ** c
            (vals, counts) = np.unique(v, return_counts=True)
            p = counts / h
            ent = -np.sum(p * np.log(p))
            unique = not any((np.array_equal(x, y) for y in self.x[-12:]))
            # favour acquisition of fitness and select informative experiments among near ties
            sc = full * 0.65 + mean * (0.46 if k == 8 else 0.34) + ent * (0.042 if k == 8 else 0.045) + r.uniform(0, 0.025) - 0.55 * (not unique)
            if roll == 4 and best >= k ** (c - 1) * (k - 1):
                sc += 0.025
            if k == 8 and roll == 2 and (best >= k ** c * 0.6) and (turn % 4 == 0) and unique:
                sc += 0.5
            xx.append(x)
            preds.append(sc)
        return xx[np.argmax(preds)]

    def gac(self, ds, ns=8):
        # Support consistency of product constraints; avoid multiplying small probabilities.
        for z in range(ns):
            self.check()
            P = []
            cache = {}
            for d in ds:
                if id(d) not in cache:
                    m = np.bitwise_or.reduce(np.uint8(1) << d.h, axis=0)
                    s = (m[:, None] & 1 << np.arange(self.k + 1) > 0).astype(float)
                    s /= s.sum(1, keepdims=True)
                    cache[id(d)] = s
                P.append(cache[id(d)])
            allow = self.msgs(np.stack(P)) > 1e-15
            change = False
            for (i, d) in enumerate(ds):
                if ds.index(d) < i:
                    continue
                ok = np.ones(len(d.w), bool)
                for (j, col) in enumerate(d.h.T):
                    if not allow[i, j].all():
                        ok &= allow[i, j, col]
                if not ok.any():
                    return False
                if not ok.all():
                    d.keep(ok)
                    change = True
            if not change:
                return True
        return True

    def prep8(self):
        # Monte Carlo prior on unordered supports of eight-symbol paths.
        size = 1 << 20
        cnt = np.zeros(size, dtype=np.uint8)
        for bit in range(20):
            n = 1 << bit
            cnt[n:2 * n] = cnt[:n] + 1
        self.bags = np.where((cnt > 0) & (cnt <= 8))[0]
        self.Aneg = []
        self.exists = np.ones(len(self.bags), dtype=bool)
        self.known = []
        t = np.cumsum(self.T, axis=1)
        n = 400000
        state = self.r.choice(20, n, p=self.pi)
        mask = 1 << state
        t[:, -1] = 1.0
        for i in range(7):
            state = (t[state] < self.r.random((n, 1))).sum(1)
            mask |= 1 << state
        self.bagw = np.bincount(mask, minlength=size)[self.bags].astype(float) + 0.015
        self.templates = {}

    def blockrow(self, sy):
        # Find a Hamilton path in the induced feasible graph, or delegate
        path = sy.copy()
        for it in range(120):
            self.r.shuffle(path)
            if np.all(self.legal[path[:-1], path[1:]]):
                break
        else:
            return None
        n = len(path)
        if n == 1:
            return np.full(128, path[0])
        if self.c == 8 and n <= 8:
            wid = np.full(n, 128 // n)
            wid[:128 % n] += 1
            return np.repeat(path, wid)
        wid = np.full(n, 1)
        wid[0] = wid[-1] = 32 if self.k == 8 else 16
        leftover = 128 - wid.sum()
        if n > 2:
            widths = self.r.uniform(0.85, 1.15, n - 2)
            w = leftover * widths / widths.sum()
            wid[1:-1] += w.astype(int)
            leftover = 128 - wid.sum()
            wid[1:1 + leftover] += 1
        else:
            wid[:] = 64
        return np.repeat(path, wid)

    def orders8(self, bag):
        # Enumerate surjections from eight ordered positions onto the identified support.
        sy = np.where(bag & self.bits != 0)[0]
        u = len(sy)
        if u not in self.templates:
            pref = np.zeros((1, 0), np.int8)
            used = np.zeros(1, int)
            cnt = np.array([i.bit_count() for i in range(1 << u)])
            for j in range(8):
                opts = np.arange(u, dtype=np.int8)
                m = used[:, None] | 1 << opts.astype(int)
                (a, b) = np.where(cnt[m] >= u - (7 - j))
                pref = np.column_stack((pref[a], opts[b]))
                used = m[a, b]
            self.templates[u] = pref
        a = sy[self.templates[u]].astype(np.int8)
        w = self.pi[a[:, 0]] * np.prod(self.T[a[:, :-1], a[:, 1:]], axis=1)
        ok = w > 0
        return (a[ok], w[ok])

    def drawsp(self, n):
        w = self.r.uniform(size=(n, 7))
        return np.cumsum((24 * w / w.sum(1, keepdims=True)).astype(np.int16) + 1, axis=1, dtype=np.int16)

    def run8(self):
        # The full eight-letter, seven-gap dictionary would be enormous. Infer orders, then
        # do sequential importance sampling and data-directed neighborhood refinement.
        self.prep8()
        self.findbags(10 + 68)
        self.modelsetup()
        if self.known:
            self.infer8()
        self.local()

    def chainmsg(self, J):
        # The groups are a shuffled segmentation of one stationary path. Sum over possible group orders.
        n = len(J)
        R = self.T / self.pi.clip(1e-10)[None, :]
        C = np.zeros((n, 20, 20))
        for perm in itertools.permutations(range(n)):
            left = [np.ones(20)]
            right = np.ones(20)
            for i in perm[:-1]:
                left.append(left[-1] @ J[i] @ R)
            for t in range(n - 1, -1, -1):
                i = perm[t]
                C[i] += left[t][:, None] * right[None, :]
                right = R @ (J[i] @ right)
        C /= C.max(axis=(1, 2), keepdims=True).clip(1e-150)
        return np.log(C.clip(0.0005)) * 0.8

    def bps(self, ds, kerns, niter=8):
        # Each hypothesis carries an approximate count. Marginalize count noise in each likelihood factor.
        n = len(self.v)
        c = self.c
        k = self.k
        M = np.zeros((c, n, k + 1))
        L = np.zeros_like(M)
        if hasattr(self, 'sM') and self.sM.shape[1] <= n:
            M[:, :self.sM.shape[1]] = self.sM
        C = getattr(self, 'sC', np.zeros((c, 20, 20)))
        for it in range(niter):
            self.check()
            P = []
            ps = []
            J = []
            for (i, d) in enumerate(ds):
                kr = kerns[i]
                msg = np.einsum('nhw,nw->nh', kr, np.exp(M[i]))
                L[i] = np.log(np.maximum(1e-13, msg))
                l = np.log(d.w + 1e-300)
                for (j, col) in enumerate(d.h.T):
                    l += L[i, j, col]
                z = np.exp(np.maximum(-120, l - l.max()))
                z /= z.sum()
                aid = d.a[:, 0].astype(np.int32) * 20 + d.a[:, -1]
                J.append(np.bincount(aid, weights=z, minlength=400).reshape(20, 20))
                w = z * np.exp(C[i].ravel()[aid])
                w /= w.sum()
                ps.append(w)
                s = self.stats(d, w) * np.exp(-L[i])
                s = np.einsum('nh,nhw->nw', s, kr)
                s /= np.maximum(s.sum(axis=1, keepdims=True), 1e-300)
                P.append(s)
            C = 0.55 * C + 0.45 * self.chainmsg(J)
            msg = self.msgs(np.array(P))
            msg /= np.maximum(1e-280, msg.max(2, keepdims=True))
            lm = np.log(msg.clip(1e-12))
            M = M * 0.45 + 0.55 * lm
        self.sC = C
        self.sM = M
        return (ps, L)

    def kernel(self, stage):
        # coarse likelihood accounts for count volatility from unsampled nearby spacings
        n = len(self.x)
        k = self.k
        dist = np.abs(np.arange(k + 1)[:, None] - np.arange(k + 1))
        ls = []
        for (j, x) in enumerate(self.x):
            runs = np.diff(np.r_[0, 1 + np.where(x[:-1] != x[1:])[0], 128])
            if self.v[j] <= 0:
                sig = 0.1
            elif min(runs) >= 31:
                sig = 0.08
            elif j < 10:
                sig = 1.05
            elif j >= self.nbag:
                sig = 0.77
            else:
                sig = 0.31 + min(0.46, 1.7 / np.sqrt(np.mean(runs)))
            sig *= stage
            mat = np.exp(-0.5 * (dist / max(0.08, sig)) ** 2)
            mat[1:, 0] = 0
            mat[0] = 0
            mat[0, 0] = 1
            mat /= mat.sum(1, keepdims=True)
            ls.append(mat)
        return np.array(ls)

    def hmat(self, d):
        d.h = np.asfortranarray(np.column_stack([d.predict(x) if self.v[j] > 0 else np.zeros(len(d.w), np.uint8) for (j, x) in enumerate(self.x)]))

    def wildlib(self, i):
        valid = np.zeros(1 << 20, dtype=bool)
        valid[self.bags] = self.exists
        left = [e for e in self.Aneg if all((m & e != m for m in self.known))]
        num = self.c - len(self.known)
        if left and num == 1:
            ee = np.bitwise_and.reduce(left)
            valid[self.bags[self.bags & ee != self.bags]] = False
        a = self.randunknown(65000)
        (u, ix) = np.unique(a @ self.code, return_index=True)
        lib = [a[ix]]
        bm = np.flatnonzero(valid)
        rankw = self.bagw[np.searchsorted(self.bags, bm)].copy()
        for b in self.known:
            rankw[bm & b == b] *= 2
        opts = list(np.array(self.known)[valid[self.known]])
        if len(bm):
            more = bm[np.argsort(-rankw)[:min(5, len(bm))]]
            opts.extend(more)
            if len(bm) <= 18:
                opts.extend(bm)
        # Separate proposals inside the strongest candidate supports. A strict superset or an identical
        # support need never be the unique cause of a zero, but can still be inferred from finite replies.
        extra = []
        for m in dict.fromkeys(opts):
            self.check()
            (os, w) = self.orders8(m)
            pick = np.argsort(-w)[:min(len(w), 9000 if m in self.known else 2200)]
            lib.append(os[pick])
            extra.append(os[pick[:min(len(pick), 1500 if m in self.known else 220)]] @ self.code)
        a = np.vstack(lib)
        (key, idx) = np.unique(a @ self.code, return_index=True)
        a = a[idx]
        w = self.pi[a[:, 0]] * np.prod(self.T[a[:, :-1], a[:, 1:]], axis=1)
        mask = np.bitwise_or.reduce(1 << a.astype(np.int32), axis=1)
        ok = valid[mask] & (w > 0)
        if ok.any():
            a = a[ok]
            w = w[ok]
        self.wildextra[i] = np.unique(np.concatenate(extra)) if len(extra) else np.zeros(0, int)
        return (a, w)

    def libs8(self):
        c = self.c
        self.wildextra = {}
        self.orderlib = []
        self.libcodes = []
        self.orderbase = []
        self.code = 20 ** np.arange(7, -1, -1)
        for t in range(c):
            if t < len(self.known):
                (a, w) = self.orders8(self.known[t])
            else:
                (a, w) = self.wildlib(t)
            keys = a @ self.code
            ix = np.argsort(keys)
            keys = keys[ix]
            a = a[ix]
            w = w[ix]
            w /= w.sum()
            self.orderlib.append((a, w))
            self.libcodes.append(keys)

    def coarse8(self):
        ds = []
        for (i, (a, w)) in enumerate(self.orderlib):
            rank = np.argsort(-w)
            top = rank[:min(11500, len(w))]
            tail = rank[len(top):]
            if len(tail) > 0:
                top = np.r_[top, self.r.choice(tail, min(1500, len(tail)), p=w[tail] ** 0.65 / (w[tail] ** 0.65).sum(), replace=False)]
            if i in self.wildextra:
                top = np.union1d(top, np.where(np.isin(self.libcodes[i], self.wildextra[i]))[0])
            oi = np.tile(top, 2)
            ed = self.drawsp(len(oi))
            ed[:len(top)] = np.array([4, 8, 12, 16, 20, 24, 28])
            d = BigDom(self, a[oi], ed, w[oi])
            d.oi = oi
            d.h = np.asfortranarray(np.column_stack([d.predict(x) if j >= 10 and self.v[j] > 0 else np.ones(len(oi), np.uint8) for (j, x) in enumerate(self.x)]))
            ds.append(d)
        ker = self.kernel(1.13)
        ker[:10] = 1 / 9
        (ps, _) = self.bps(ds, [ker] * 4, 11)
        new = []
        for (i, (p, d)) in enumerate(zip(ps, ds)):
            (a, w) = self.orderlib[i]
            om = np.bincount(d.oi, weights=p, minlength=len(w))
            om = om ** 0.75 * w ** 0.06
            om /= om.sum()
            ob = 0.986 * om + 0.014 * w
            self.orderbase.append(ob)
            n = 20000
            oi = self.r.choice(len(a), n, p=ob)
            e = BigDom(self, a[oi], self.drawsp(n), w[oi] / ob[oi])
            e.oi = oi
            self.hmat(e)
            new.append(e)
        self.sM[:] = 0
        return new

    def ensure_orders(self, i, aa):
        # Keep the dictionary closed under data-driven local proposals. New orders are allowed for wildcards.
        (a, w) = self.orderlib[i]
        keys = self.libcodes[i]
        code = aa @ self.code
        if i < len(self.known):
            oi = np.minimum(np.searchsorted(keys, code), len(w) - 1)
            return (oi, keys[oi] == code)
        order = np.argsort(keys)
        where = np.minimum(np.searchsorted(keys[order], code), len(w) - 1)
        oi = order[where]
        found = keys[oi] == code
        if not found.all():
            ii = np.where(~found)[0]
            candidate = aa[ii]
            bb = np.bitwise_or.reduce(1 << candidate.astype(np.int32), axis=1)
            v = np.zeros(1 << 20, dtype=bool)
            v[self.bags] = self.exists
            ww = self.pi[candidate[:, 0]] * np.prod(self.T[candidate[:, :-1], candidate[:, 1:]], axis=1)
            ok = v[bb] & (ww > 0)
            ix = ii[ok]
            (new, iu, inv) = np.unique(code[ix], return_index=True, return_inverse=True)
            if len(new):
                # Maintain normalized prior within the expanded library.
                raw = self.pi[a[0, 0]] * np.prod(self.T[a[0, :-1], a[0, 1:]])
                wn = ww[ok][iu] * w[0] / raw
                wt = np.r_[w, wn]
                wt /= wt.sum()
                self.orderlib[i] = (np.vstack((a, aa[ix[iu]])), wt)
                self.libcodes[i] = np.r_[keys, new]
                ob = self.orderbase[i]
                self.orderbase[i] = np.r_[0.985 * ob, 0.015 * wn / wn.sum()]
                oi[ix] = len(w) + inv
                found[ix] = True
        return (oi, found)

    def guide8(self, i, d, p):
        # Invert a good observed alignment: sample offsets, read off an order from the row, and replace
        # missing/mismatching symbols. Concentrates on pathways that can attain a high known score.
        r = self.r
        nr = 72000
        vp = np.array(self.v)
        vmax = max(vp)
        cand = np.where((np.arange(len(vp)) >= self.nbag) & (vp >= vmax * 0.65))[0]
        if not len(cand):
            return (np.array([], int), np.zeros((0, 7), np.int16))
        j = r.choice(cand, p=vp[cand].astype(float) ** 3 / np.sum(vp[cand].astype(float) ** 3))
        x = self.x[j]
        ed = self.drawsp(nr)
        oi0 = r.choice(len(p), 400, p=p)
        aa0 = d.a[oi0]
        ds0 = np.column_stack((np.zeros(len(oi0), np.int16), d.ds[oi0]))
        st = np.arange(104)
        ki = ds0[:, None, :] + st[None, :, None]
        scores = (x[np.minimum(127, ki)] == aa0[:, None, :]).sum(2) - 9 * (ki[:, :, -1] >= 128)
        best = (scores + r.random(scores.shape)).argmax(1)
        ip = r.integers(len(oi0), size=nr)
        q = nr // 2
        z = r.integers(-3, 4, (q, 7))
        keep = r.random((q, 7)) < 0.5
        ed[:q] = np.sort((ed[:q] * 0 + d.ds[oi0[ip[:q]]] + z * keep - np.arange(1, 8)).clip(0, 23), axis=1) + np.arange(1, 8)
        ed[:q, -1] = ed[:q, -1].clip(25, 30)
        starts = best[ip] + r.integers(-3, 4, nr)
        starts[q:q + nr // 4] = i * 32 + r.integers(-4, 8, nr // 4)
        starts[-nr // 4:] = r.integers(102, size=nr // 4)
        starts = np.minimum(starts.clip(0), 127 - ed[:, -1])
        loc = starts[:, None] + np.column_stack((np.zeros(nr, np.int16), ed))
        ss = x[loc].astype(np.int8)
        aa = ss.copy()
        row = np.arange(nr)
        if i < len(self.known):
            sy = np.where(self.bits & self.known[i])[0]
            inside = np.isin(aa, sy)
            # leave one copy of each required letter protected
            used = np.zeros(aa.shape, bool)
            for s in sy:
                vote = aa == s
                ix = np.argmax(vote + r.random(aa.shape) * 0.5, axis=1)
                yes = vote.any(1)
                used[row[yes], ix[yes]] = True
            pref = r.random(aa.shape) + 2 * ~inside - 10 * used
            for s in sy:
                need = ~(aa == s).any(1)
                ix = pref[need].argmax(1)
                aa[row[need], ix] = s
                used[row[need], ix] = True
                pref[row[need], ix] = -12
            bad = ~inside & ~used
            aa[bad] = r.choice(sy, bad.sum())
            ix = (r.random(aa.shape) - 4 * used).argmax(1)
            mut = (r.random(nr) < 0.48) & ~used[row, ix]
            aa[row[mut], ix[mut]] = r.choice(sy, mut.sum())
        else:
            # protect positive supports when we add the resulting orders to the library
            ix = r.integers(8, size=nr)
            mut = r.random(nr) < 0.56
            aa[row[mut], ix[mut]] = r.choice(20, mut.sum(), p=self.pi ** 0.55 / (self.pi ** 0.55).sum())
        mw = self.pi[aa[:, 0]] * np.prod(self.T[aa[:, :-1], aa[:, 1:]], axis=1)
        ok = (mw > 0) & ((aa == ss).sum(1) >= 5)
        aa = aa[ok]
        ed = ed[ok]
        mw = mw[ok]
        if len(mw) == 0:
            return (np.array([], int), np.zeros((0, 7), np.int16))
        # screen against other near-best rows and some informative block probes
        b = BigDom(self, aa, ed, mw)
        l = 0.55 * np.log(mw)
        top = np.where((vp >= vmax * 0.5) & (vp > 0))[0]
        js = np.unique(np.r_[r.choice(top, min(6, len(top)), replace=False), r.choice(np.where(vp > 0)[0], min(9, (vp > 0).sum()), replace=False)])
        for jj in js:
            if jj >= self.sM.shape[1] or jj == j:
                continue
            z = b.predict(self.x[jj])
            ll = self.sM[i, jj]
            sm = np.maximum(ll, np.r_[-18.0, ll[:-1]] - 2.0)
            sm = np.maximum(sm, np.r_[ll[1:], -18.0] - 2.0)
            l += 0.5 * sm[z]
        num = min(3800, len(l))
        ix = np.argpartition(l + r.gumbel(size=len(l)), -num)[-num:]
        (oi, ok) = self.ensure_orders(i, aa[ix])
        return (oi[ok], ed[ix][ok])

    def close8(self, i, d, p):
        # Exhaustively complete a few high-posterior seven-point patterns, including possible changes
        # of origin when an endpoint is replaced. This can introduce a rare order absent from particles.
        r = self.r
        sy = np.where(self.bits & self.known[i])[0] if i < len(self.known) else np.arange(20)
        bi = int(np.argmax(self.v))
        q = p ** 0.58
        q /= q.sum()
        anc = r.choice(len(q), min(18, len(q)), p=q, replace=False)
        outa = []
        outd = []
        for t in anc:
            off = np.r_[0, d.ds[t]].astype(np.int16)
            aa = d.a[t]
            for j in range(8):
                mask = np.arange(8) != j
                v = off[mask]
                b = aa[mask]
                loc = np.arange(v[-1] - 30, v[0] + 31)
                extent = np.maximum(loc, v[-1]) - np.minimum(loc, v[0])
                loc = loc[(extent >= 25) & ~np.isin(loc, v)]
                let = np.array([aa[j]]) if i < len(self.known) and aa[j] not in b else sy
                pos = np.column_stack((np.tile(v, (len(loc), 1)), loc))
                perm = pos.argsort(1)
                pos = np.take_along_axis(pos, perm, axis=1)
                pos = pos[:, 1:] - pos[:, :1]
                a0 = np.column_stack((np.tile(b, (len(let), 1)), let))
                seq = np.take_along_axis(a0[None, :, :], perm[:, None, :], axis=2).reshape(-1, 8)
                outa.append(seq.astype(np.int8))
                outd.append(np.repeat(pos, len(let), axis=0))
        aa = np.concatenate(outa)
        ed = np.concatenate(outd)
        mw = self.pi[aa[:, 0]] * np.prod(self.T[aa[:, :-1], aa[:, 1:]], axis=1)
        ok = mw > 0
        aa = aa[ok]
        ed = ed[ok]
        mw = mw[ok]
        n = len(mw)
        if not n:
            return (np.zeros(0, int), np.zeros((0, 7), np.int16))
        b = BigDom(self, aa, ed, mw)
        l = 0.35 * np.log(mw)
        vp = np.array(self.v)
        ids = np.where((vp > 0) & (np.arange(len(vp)) < self.sM.shape[1]))[0]
        sel = r.choice(ids, min(20, len(ids)), p=vp[ids] ** 0.62 / np.sum(vp[ids] ** 0.62), replace=False)
        for jj in np.unique(np.r_[bi, sel]):
            if jj >= self.sM.shape[1]:
                continue
            z = b.predict(self.x[jj])
            ll = self.sM[i, jj]
            sm = np.maximum(ll, np.r_[-30.0, ll[:-1]] - 2.5)
            sm = np.maximum(sm, np.r_[ll[1:], -30.0] - 2.5)
            l += 0.7 * sm[z]
        num = min(2800, len(l))
        ix = np.argpartition(l + r.gumbel(size=n), -num)[-num:]
        (oi, ok) = self.ensure_orders(i, aa[ix])
        return (oi[ok], ed[ix][ok])

    def renew8(self, i, d, p):
        self.check()
        (a, w) = self.orderlib[i]
        base = self.orderbase[i]
        keys = self.libcodes[i]
        nnew = 15000
        r = self.r
        om = np.bincount(d.oi, weights=p, minlength=len(a))
        om = om ** 0.58 * base ** 0.13
        om /= om.sum()
        proposal = 0.8 * om + 0.2 * base
        # Prior over ordered letters plus coarse/existing posterior, independent fresh spacings
        num = nnew // 4
        oi = r.choice(len(w), num, p=proposal)
        dd = self.drawsp(num)
        ii = [oi]
        sp = [dd]
        # coordinate and segment moves in offset-space
        num = nnew // 3
        pr = p ** 0.78
        pr /= pr.sum()
        ip = r.choice(len(p), num, p=pr)
        off = d.ds[ip].astype(int)
        idx = np.arange(7)
        center = r.integers(7, size=(num, 1))
        mask = abs(idx - center) <= r.integers(0, 7, (num, 1))
        delta = r.integers(-3, 4, (num, 7))
        delta[:num // 3] = delta[:num // 3, :1]
        vals = np.sort(np.clip(off + mask * delta - np.arange(1, 8), 0, 23), axis=1) + np.arange(1, 8)
        vals[:, -1] = np.maximum(vals[:, -1], 25)
        ii.append(d.oi[ip])
        sp.append(vals.astype(np.int16))
        # Move, relabel, insert/delete a motif element, keeping a seven-feature partial alignment.
        num = nnew * 2
        ip = r.choice(len(p), num, p=pr)
        aa = d.a[ip].copy()
        off = np.column_stack((np.zeros(num, np.int16), d.ds[ip]))
        j = r.integers(0, 8, num)
        ix = np.arange(num)
        old = aa[ix, j]
        cnt = (aa == old[:, None]).sum(1)
        re = aa[ix, r.integers(8, size=num)]
        if i >= len(self.known):
            rr = r.random(num) < 0.25
            re[rr] = r.choice(20, rr.sum(), p=self.pi)
        change = (r.random(num) < 0.6) & ((cnt > 1) | (i >= len(self.known)))
        aa[ix, j] = np.where(change, re, old)
        dsnew = off.copy()
        loc = r.integers(-10, 38, num)
        near = r.random(num) < 0.38
        loc[near] = off[ix[near], j[near]] + r.integers(-3, 4, near.sum())
        keep = r.random(num) < 0.26
        loc[keep] = off[ix[keep], j[keep]]
        dsnew[ix, j] = loc
        perm = dsnew.argsort(1)
        dsnew = np.take_along_axis(dsnew, perm, 1)
        aa = np.take_along_axis(aa, perm, 1)
        dsnew -= dsnew[:, :1]
        ok = np.all(dsnew[:, 1:] > dsnew[:, :-1], axis=1) & (dsnew[:, -1] >= 25) & (dsnew[:, -1] <= 30)
        aa = aa[ok]
        dsnew = dsnew[ok, 1:]
        (oi, ok) = self.ensure_orders(i, aa)
        oi = oi[ok]
        dsnew = dsnew[ok]
        jj = r.choice(len(oi), min(len(oi), nnew - num // 4 + 800), replace=False)
        ii.append(oi[jj])
        sp.append(dsnew[jj])
        # Retain good particles, but do not let identical proposals multiply their posterior mass.
        num = min(2500, len(p))
        ip = r.choice(len(p), num, p=0.997 * p + 0.003 / len(p), replace=False)
        ii.append(d.oi[ip])
        sp.append(d.ds[ip])
        oi = np.concatenate(ii)
        ed = np.vstack(sp)
        if len(self.v) - self.nbag > 11 and max(self.v) >= int(0.41 * 8 ** 4) and (time.monotonic() < self.ends - 7):
            (extra, delta) = self.close8(i, d, p)
            oi = np.r_[oi, extra]
            ed = np.vstack((ed, delta))
        if max(self.v) >= int(0.11 * 8 ** 4):
            (extra, delta) = self.guide8(i, d, p)
            oi = np.r_[oi, extra]
            ed = np.vstack((ed, delta))
        (a, w) = self.orderlib[i]
        proposal = np.pad(proposal, (0, len(w) - len(proposal)))
        key = oi.astype(np.int64)
        for j in range(7):
            key = (key << 5) + ed[:, j]
        (_, u) = np.unique(key, return_index=True)
        oi = oi[u]
        ed = ed[u]
        counts = np.bincount(oi, minlength=len(a))
        ww = w[oi] / (counts[oi] + 0.15 * nnew * proposal[oi])
        e = BigDom(self, a[oi], ed, ww)
        e.oi = oi
        self.hmat(e)
        return e

    def infer8(self):
        # New probes enter the product factors exactly. A softened count model for the finite
        # particle approximation prevents implausibly certain exclusions between renewals.
        self.nbag = len(self.v)
        self.libs8()
        ds = self.coarse8()
        n = 0
        while True:
            stage = max(0.56, 1.0 - 0.017 * n)
            kr = self.kernel(stage)
            (ps, L) = self.bps(ds, [kr] * 4, 9 if n % 5 == 0 else 4)
            sols = self.joint4(ds, ps) if n >= 5 and n % 3 == 2 else []
            if len(sols):
                wd = []
                wp = []
                for (i, d) in enumerate(ds):
                    ix = sols[:, i]
                    wd.append(BigDom(self, d.a[ix], d.ds[ix], np.ones(len(ix))))
                    wp.append(np.full(len(ix), 1 / len(ix)))
                x = self.many(wd, wp, 28, force=np.full(4, self.r.integers(len(sols))))
            else:
                x = self.choose(ds, ps, n)
            self.query(x)
            self.check()
            for d in ds:
                d.h = np.asfortranarray(np.column_stack((d.h, d.predict(x))))
            n += 1
            if n % 5 == 0:
                renew = []
                bi = int(np.argmax(self.v))
                for (i, (d, p)) in enumerate(zip(ds, ps)):
                    solved = np.dot(p, d.h[:, bi] == 8) > 0.96 and np.bincount(d.oi, weights=p).max() > 0.975
                    if solved and n >= 10 and (n // 5 + i) % 3 and (max(self.v) >= 0.35 * 8 ** 4):
                        # Downsize a well-resolved group's belief for a few rounds; periodically reopen it.
                        if len(p) > 4400:
                            take = self.r.choice(len(p), 4400, p=0.48 * p + 0.52 / len(p), replace=False)
                            d.oi = d.oi[take]
                            d.keep(take)
                        renew.append(d)
                    else:
                        renew.append(self.renew8(i, d, p))
                ds = renew

    def randunknown(self, num):
        valid = np.zeros(1 << 20, dtype=bool)
        valid[self.bags] = self.exists
        paths = []
        ct = 0
        t = self.T.cumsum(1)
        for it in range(45):
            self.check()
            # A mixture avoids missing rare paths that leave a nearly absorbing state.
            power = (1.0, 0.63, 0.8)[it % 3]
            pr = self.T ** power
            t = (pr / pr.sum(1, keepdims=True)).cumsum(1)
            t[:, -1] = 1
            a = np.empty((100000, 8), np.int8)
            a[:, 0] = self.r.choice(20, len(a), p=self.pi)
            for j in range(1, 8):
                a[:, j] = (t[a[:, j - 1]] < self.r.random((len(a), 1))).sum(1)
            mask = np.bitwise_or.reduce(1 << a.astype(np.int32), axis=1)
            a = a[valid[mask]]
            a = a[:max(5000, num // 3)]
            paths.append(a)
            ct += len(a)
            if ct >= num:
                break
        if ct == 0:
            return self.orders8(self.known[0])[0][:num]
        return np.vstack(paths)[:num]

    def modelsetup(self):
        # Work with integer products of counts throughout. Enumerate reachable partial products.
        k = self.k
        c = self.c
        self.products = np.unique(np.prod(np.array(list(itertools.combinations_with_replacement(range(1, k + 1), c))), axis=1))
        pp = self.products
        self.to = []
        for m in range(1, k + 1):
            yes = np.isin(pp * m, pp)
            self.to.append((np.where(yes)[0], np.searchsorted(pp, pp[yes] * m)))

    def msgs(self, P):
        # P[i,j,m] is the extrinsic probability of count m from variable i at observation j.
        # Compute all product-factor messages by a forward/backward DP over reachable products.
        (c, n, kp) = P.shape
        k = kp - 1
        pp = self.products
        v = np.asarray(self.v)
        target = np.maximum(v[:, None], 1) == pp
        dp = np.zeros((n, len(pp)))
        dp[:, 0] = 1
        fw = []
        for i in range(c - 1):
            fw.append(dp)
            dst = np.zeros_like(dp)
            for (m, (a, b)) in enumerate(self.to):
                dst[:, b] += dp[:, a] * P[i, :, m + 1, None]
            dp = dst
        fw.append(dp)
        bw = target.astype(float)
        res = np.zeros_like(P)
        pnon = 1 - P[:, :, 0]
        for i in range(c - 1, -1, -1):
            dst = np.zeros_like(bw)
            for (m, (a, b)) in enumerate(self.to):
                bb = bw[:, b]
                res[i, :, m + 1] = np.sum(fw[i][:, a] * bb, axis=1)
                dst[:, a] += bb * P[i, :, m + 1, None]
            bw = dst
            res[i, v == 0, 0] = 1
            res[i, v == 0, 1:] = 1 - np.prod(pnon[np.arange(c) != i][:, v == 0], axis=0)[:, None]
            res[i, v < 0, :] = 1
        return res

    def stats(self, d, weights=None):
        if d is None:
            return np.ones((len(self.v), self.k + 1))
        w = weights if weights is not None else d.w / d.w.sum()
        return np.stack([np.bincount(col, weights=w, minlength=self.k + 1) for col in d.h.T])

    def bp(self, ds, iterations=20):
        # Damped sum-product with one categorical latent variable per motif. Each row of
        # observations is one likelihood factor connecting all the latent variables.
        c = self.c
        k = self.k
        n = len(self.v)
        M = np.zeros((c, n, k + 1))
        if hasattr(self, 'oldM') and self.oldM.shape[1] <= n:
            M[:, :self.oldM.shape[1]] = self.oldM
        for it in range(iterations):
            self.check()
            ps = []
            stats = []
            for (i, d) in enumerate(ds):
                # hidden-hypothesis weights incorporating all messages
                l = np.log(d.w + 1e-250)
                for (j, col) in enumerate(d.h.T):
                    l += M[i, j, col]
                w = np.exp(np.maximum(-110, l - l.max()))
                w /= w.sum()
                ps.append(w)
                s = self.stats(d, w) * np.exp(-M[i])
                s /= np.maximum(s.sum(axis=1, keepdims=True), 1e-280)
                stats.append(s)
            msg = self.msgs(np.stack(stats))
            msg /= np.maximum(1e-300, msg.max(2, keepdims=True))
            lm = np.log(np.maximum(1e-14, msg))
            newM = M * 0.45 + lm * 0.55
            if np.max(abs(newM - M)) < 0.005:
                break
            M = newM
        self.oldM = M
        return ps

    def coord4(self, ds, ps):
        # Break exchangeable wildcard symmetries by fitting a handful of joint discrete explanations.
        # On a positive probe, log2(count) and the indicator of count=3 both sum to exact known totals.
        c = self.c
        v = np.array(self.v)
        sel = v > 0
        z = v[sel].copy()
        n3 = np.zeros(len(z))
        while np.any(z % 3 == 0):
            flag = z % 3 == 0
            n3 += flag
            z[flag] //= 3
        target = np.r_[np.log2(v[sel]), n3 * 1.1].astype(np.float32)
        r = self.r
        ns = 12
        assign = np.empty((c, ns), int)
        F = []
        cost = []
        refs = []
        res = np.tile(target[:, None], (1, ns))
        for (i, (d, p)) in enumerate(zip(ds, ps)):
            pp = 0.48 * p + 0.34 * d.w / d.w.sum() + 0.18 / len(p)
            m = min(8000, len(pp))
            ix = np.arange(m) if m == len(p) else r.choice(len(p), m, p=pp, replace=False)
            refs.append(ix)
            H = d.h[ix][:, sel]
            f = np.ascontiguousarray(np.column_stack((np.log2(H.clip(1)), (H == 3) * 1.1)), dtype=np.float32)
            F.append(f)
            cost.append(-(f * f).sum(1, keepdims=True))
            prob = p[ix]
            prob = prob / prob.sum()
            assign[i] = r.choice(m, ns, p=prob)
            res -= f[assign[i]].T
        bests = (res * res).sum(0)
        bestA = assign.copy()
        for it in range(8):
            if it % 3 == 0:
                self.check()
            for i in r.permutation(c):
                f = F[i]
                res += f[assign[i]].T
                score = 2 * (f @ res) + cost[i]
                ls = np.log(ds[i].w[refs[i]].clip(1e-200))[:, None]
                coef = 0.15 if it < 3 else 0.035
                if it in (0, 1, 4):
                    score += r.gumbel(size=score.shape) * (0.6 if it == 4 else 0.35)
                pick = (score + coef * ls).argmax(0)
                assign[i] = pick
                res -= f[pick].T
            energy = (res * res).sum(0)
            yes = energy < bests
            bests[yes] = energy[yes]
            bestA[:, yes] = assign[:, yes]
        worlds = np.argsort(bests)
        use = worlds[bests[worlds] <= bests.min() + 2.1][:8]
        out = np.column_stack([refs[i][bestA[i, use]] for i in range(c)])
        return (out, bests.min())

    def joint4(self, ds, ps):
        # MITM exact-sum check using random linear hashes of prime valuations. Verify every proposed tuple.
        c = self.c
        r = self.r
        val = np.asarray(self.v, dtype=np.int32)
        nj = np.where(val > 0)[0]
        z = val[nj].copy()
        primes = [2, 3] if self.k == 4 else [2, 3, 5, 7]
        rr = r.integers(0, 1 << 47, size=(len(primes), len(z)), dtype=np.int64)
        y = 0
        lut = np.zeros((self.k + 1, len(nj)), np.int64)
        for (t, prime) in enumerate(primes):
            u = z.copy()
            k = np.arange(self.k + 1)
            k[0] = 1
            while np.any(u % prime == 0):
                flag = u % prime == 0
                y += rr[t, flag].sum()
                u[flag] //= prime
            while np.any(k % prime == 0):
                flag = k % prime == 0
                lut[flag] += rr[t]
                k[flag] //= prime
        rank = []
        needs = []
        alpha = 0.08 if r.random() < 0.4 else 0.52
        hashes = []
        inds = []
        slots = []
        for (i, p) in enumerate(ps):
            # identical positive-response signatures are one option for the join, not many
            d = ds[i]
            u = np.zeros(len(p), np.int64)
            for (jj, j) in enumerate(nj):
                col = d.h[:, j]
                u += lut[col, jj]
            order = np.argsort(u)
            val = u[order]
            (_, idx) = np.unique(val, return_index=True)
            starts = np.r_[idx, len(order)]
            mass = np.add.reduceat(p[order], idx)
            a = np.argsort(-mass)
            need = min(len(a), np.searchsorted(np.cumsum(mass[a]), 0.9999) + 1)
            priority = np.log(mass + 1e-250) + alpha * r.gumbel(size=len(mass))
            rank.append(np.argsort(-priority)[:need])
            needs.append(need)
            hashes.append(val[idx])
            inds.append(order)
            slots.append(starts)
        halves = [[], []]
        tot = [0.0, 0.0]
        for i in np.argsort(-np.array(needs)):
            t = np.argmin(tot)
            halves[t].append(i)
            tot[t] += np.log(needs[i]) + 0.001
        code = np.array([0, 0, 1, 0, 2])
        hs = []
        sh = []
        opts = {}
        for part in halves:
            sizes = np.array([needs[i] for i in part])
            lp = np.log(sizes)
            exp = min(1.0, 11.8 / max(0.001, lp.sum()))
            sizes = np.maximum(1, np.floor(sizes ** exp).astype(int))
            h = np.array([0], np.int64)
            for (size, i) in zip(sizes, part):
                ix = rank[i][:size]
                opts[i] = ix
                u = hashes[i][ix]
                h = (h[:, None] + u).ravel()
            sh.append(sizes)
            hs.append(h)
        order = np.argsort(hs[0])
        lhs = hs[0][order]
        rhs = y - hs[1]
        lo = np.searchsorted(lhs, rhs)
        hi = np.searchsorted(lhs, rhs, side='right')
        ids = np.where(hi > lo)[0]
        if not len(ids):
            return []
        ids = r.choice(ids, 64, replace=True)
        left = order[lo[ids] + (r.random(len(ids)) * (hi - lo)[ids]).astype(int)]
        out = np.empty((len(ids), c), np.int32)
        for (t, vv) in enumerate((left, ids)):
            for (i, j) in zip(halves[t], np.unravel_index(vv, tuple(sh[t]))):
                out[:, i] = opts[i][j]
        for i in range(c):
            subset = out[:, i].copy()
            for cls in np.unique(subset):
                wh = subset == cls
                avail = inds[i][slots[i][cls]:slots[i][cls + 1]]
                w = ps[i][avail]
                out[wh, i] = r.choice(avail, wh.sum(), p=w / w.sum())
        val = np.asarray(self.v)
        pred = np.ones((len(out), len(val)), np.int32)
        for (i, d) in enumerate(ds):
            pred *= d.h[out[:, i]]
        return out[np.all((pred == val) | (val < 0), axis=1)]

    def diagnose4(self):
        # Block probes measure just the order: with each run longer than the entire span,
        # an alignment either sits within one run or cuts an adjacent pair at one of k-1 splits.
        from copy import copy
        left = self.c - len(self.known)
        obs = []
        span = self.S + 3
        for (j, x) in enumerate(self.x):
            lens = np.diff(np.r_[0, np.where(x[:-1] != x[1:])[0] + 1, 128])
            if (lens.min() >= span or self.v[j] == 0) and self.v[j] >= 0:
                obs.append(j)
        view = copy(self)
        view.x = [self.x[j] for j in obs]
        view.v = [self.v[j] for j in obs]
        ods = []
        oix = []
        ref = np.where(self.exists[self.inv] & (self.orderw > 0))[0]
        add = self.r
        for i in range(self.c):
            ix = ref if i >= len(self.known) else ref[self.om[ref] == self.known[i]]
            d = Domain(self, self.orders[ix], np.tile([4, 8, 13], (len(ix), 1)), self.orderw[ix])
            d.h = np.asfortranarray(np.column_stack([d.predict(self.x[j]) for j in obs])) if obs else np.empty((len(ix), 0), np.uint8)
            ods.append(d)
            oix.append(ix)
        ps = [d.w / d.w.sum() for d in ods]
        limit = min(15, max(3, (110 - len(self.v) - 6) // 2))
        for t in range(limit + 1):
            self.check()
            if view.v and (t % 3 == 0 or t == limit):
                ps = view.bp(ods, 8 if t == 0 else 5)
            if t == limit:
                break
            ens = []
            for (d, p) in zip(ods, ps):
                pp = 0.86 * p + 0.14 * d.w / d.w.sum()
                ix = add.choice(len(d.w), 128, p=pp)
                ens.append(Domain(self, d.a[ix], d.ds[ix], np.ones(len(ix))))
            best = -100
            out = None
            for z in range(32):
                hits = set()
                for m in add.permutation(self.known):
                    sy = np.where(self.bits & m)[0]
                    if all((s not in hits for s in sy)):
                        hits.add(add.choice(sy))
                for i in range(len(self.known), self.c):
                    if len(hits) >= 8:
                        break
                    a = ens[i].a[add.integers(128)]
                    if not any((s in hits for s in a)):
                        hits.add(add.choice(a))
                sy = list(hits)
                a = ens[-1].a[add.integers(128)]
                while len(sy) < 8:
                    letter = add.choice(a) if add.random() < 0.3 else add.choice(20, p=self.pi ** 0.45 / (self.pi ** 0.45).sum())
                    sy.append(letter)
                path = np.array(sy)
                for _ in range(35):
                    add.shuffle(path)
                    if self.legal[path[:-1], path[1:]].all():
                        break
                else:
                    continue
                x = np.repeat(path, 16)
                h = np.array([d.predict(x) for d in ens], np.int32)
                vals = np.prod(h, axis=0)
                res = np.prod(h[-left:], axis=0)

                def ent(vals):
                    p = np.unique(vals, return_counts=True)[1] / 128
                    return -np.sum(p * np.log(p))
                score = ent(vals) * 0.7 + ent(res) * 0.57 - 2.3 * np.mean(vals == 0) + add.uniform(0, 0.1)
                if score > best:
                    best = score
                    out = x
            if out is None:
                break
            v = self.query(out)
            self.check()
            view.v.append(v)
            view.x.append(out)
            for d in ods:
                d.h = np.asfortranarray(np.column_stack((d.h, d.predict(out))))
        fits = view.joint4(ods, ps) if view.v else []
        # A dictionary priority, not a hard guess about the remaining groups.
        wide = np.zeros(len(self.orders))
        unc = ps[-left:]
        for p in unc:
            wide[ref] += p / left
        if len(fits):
            for i in range(self.c - left, self.c):
                np.add.at(wide, ref[fits[:, i]], 0.16 / (len(fits) * left))
        self.orderhint = 0.88 * wide / wide.sum() + 0.12 * self.orderw / self.orderw.sum()

    def buildunk(self, ds, nunk, budget, seconds):
        # Exclude orders incompatible with a positive reply, regardless of spacing. Then use the most selective
        # exact count constraints first. An inexpensive pilot dictionary precedes the more inclusive pass.
        stop = min(self.ends - 4, time.monotonic() + seconds)
        P = np.stack([self.stats(d) for d in ds] + [self.stats(None)] * nunk)
        P = (P > 0).astype(float)
        P /= P.sum(2, keepdims=True)
        A = self.msgs(P)[-1] > 1e-15
        ok = self.exists[self.inv] & (self.orderw > 0)
        oi = np.where(ok)[0]
        a = self.orders[oi]
        for j in range(len(self.v)):
            sy = np.bincount(self.x[j], minlength=20) > 0
            possible = np.where(A[j])[0]
            if self.v[j] > 0 and len(possible) and (possible[0] > 1):
                ok[oi] &= sy[a].sum(1) >= possible[0]
            if self.v[j] == 0 and nunk == 1 and (len(possible) == 1) and (possible[0] == 0):
                ok[oi] &= ~sy[a].any(1)
        oi = np.where(ok)[0]
        S = self.S
        spacing = np.array([(i, j, e) for e in (S + 1, S + 2) for j in range(2, e) for i in range(1, j)], dtype=np.int16)
        gaps = np.diff(np.column_stack((np.zeros(len(spacing)), spacing)), axis=1) - 0.5
        gw = 1 / (gaps.max(1) / S) ** 3
        n = len(spacing)
        priority = getattr(self, 'orderhint', self.orderw)
        oi = oi[np.argsort(-priority[oi])]
        complete = len(oi) * n <= budget
        maxorder = max(35, budget // n)
        if not complete and len(oi) > maxorder:
            nkeep = int(0.85 * maxorder)
            tail = oi[nkeep:]
            p = self.orderw[tail] ** 0.6
            oi = np.r_[oi[:nkeep], self.r.choice(tail, maxorder - nkeep, replace=False, p=p / p.sum())]
        if not len(oi):
            return (None, False)
        pick = self.r.choice(oi, 1500)
        di = self.r.integers(n, size=len(pick))
        pilot = Domain(self, self.orders[pick], spacing[di], np.ones(len(di)))
        rej = np.array([np.mean(~A[j, pilot.predict(x)]) for (j, x) in enumerate(self.x)])
        js = np.argsort(-rej)
        out = []
        size = 0
        batch = max(1, 28000 // n)
        for s0 in range(0, len(oi), batch):
            self.check()
            ix = oi[s0:s0 + batch]
            d = Domain(self, np.repeat(self.orders[ix], n, axis=0), np.tile(spacing, (len(ix), 1)), np.repeat(self.orderw[ix], n) * np.tile(gw, len(ix)))
            d.h = np.empty((len(d.w), len(js)), dtype=np.uint8, order='F')
            for j in js:
                d.h[:, j] = d.predict(self.x[j])
                keep = A[j, d.h[:, j]]
                if not np.all(keep):
                    d.keep(keep)
                if not len(d.w):
                    break
            if len(d.w):
                out.append(d)
                size += len(d.w)
            if time.monotonic() > stop or size > 185000:
                complete = False
                break
        if not out:
            return (None, False)
        d = out[0]
        d.ix = None
        d.a = np.concatenate([e.a for e in out])
        d.ds = np.concatenate([e.ds for e in out])
        d.w = np.concatenate([e.w for e in out])
        d.h = np.asfortranarray(np.concatenate([e.h for e in out]))
        return (d, complete)

    def infer4(self):
        # Start from known supports; if some are redundant or undiscovered, fit free groups
        # with progressively larger ordered/spaced motif dictionaries.
        orig = [self.make_domain(m) for m in self.known]
        unk = self.c - len(orig)
        expanded = 0
        complete = False
        ds = []
        n = 0
        marker = 0
        if self.c == 8 and unk >= 2 and (unk >= 3 or any((m.bit_count() == 1 for m in self.known))) and (len(self.v) < 94):
            self.diagnose4()
        while True:
            self.check()
            if not ds or (unk and (not complete) and (n - marker >= (5 if expanded == 1 else 8) or not good) and (expanded < 4) and (len(self.v) < 109)):
                for d in orig:
                    d.h = np.asfortranarray(np.column_stack([d.predict(x) for x in self.x]))
                ds = []
                for e in orig:
                    d = Domain(self, e.a, e.ds, e.w)
                    d.h = e.h
                    ds.append(d)
                if unk:
                    budgets = [125000, 1200000, 4200000, 8000000]
                    (d, complete) = self.buildunk(ds, unk, budgets[expanded], 4 if expanded == 0 else 10)
                    if d is None:
                        ds = []
                        expanded += 1
                        if expanded >= 4:
                            return
                        continue
                    ds.extend([d] * unk)
                    expanded += 1
                self.oldM = np.zeros((self.c, len(self.v), 5))
                marker = n
            good = self.gac(ds, 5)
            work = []
            for (i, d) in enumerate(ds):
                if len(d.w) > 20000:
                    l = np.log(d.w + 1e-250) * 0.55
                    if n > marker:
                        for (j, col) in enumerate(d.h.T[:self.oldM.shape[1]]):
                            l += 0.45 * self.oldM[i, j, col]
                    weight = np.exp(np.maximum(-100, l - l.max()))
                    weight /= weight.sum()
                    weight = 0.94 * weight + 0.06 * d.w / d.w.sum()
                    j = self.r.choice(len(d.w), 8500 if unk >= 3 else 16000, p=weight)
                    e = Domain(self, d.a[j], d.ds[j], d.w[j] / weight[j])
                    e.h = np.asfortranarray(d.h[j])
                    work.append(e)
                else:
                    work.append(d)
            ps = self.bp(work, (8 if n == marker else 4) if unk >= 3 else 11 if n == marker else 5)
            n += 1
            sols = self.joint4(work, ps)
            if not len(sols) and unk >= 2 and (n % 3 != 1 or n == 1) and (time.monotonic() < self.ends - 2):
                (sols, err) = self.coord4(work, ps)
            if len(sols) > 0:
                sd = []
                sp = []
                for (i, d) in enumerate(work):
                    ix = sols[:, i]
                    e = Domain(self, d.a[ix], d.ds[ix], np.ones(len(ix)))
                    sd.append(e)
                    sp.append(e.w / e.w.sum())
                primary = self.r.integers(len(sols))
                x = self.many(sd, sp, 60, force=np.full(self.c, primary))
            else:
                x = self.choose(work, ps, n)
            xs = [x]
            if unk >= 2 and (not complete) and (sum((len(d.w) for d in ds)) > 55000) and (len(self.v) < 108):
                # Refit on multiple independent posterior experiments per expensive broad-domain pass.
                xs.append(self.many(work, ps, self.c + 3))
                if unk >= 3:
                    xs.append(self.many(work, ps, self.c * 4 + 5))
            xs = xs[:110 - len(self.v)]
            self.observe(xs)
            self.check()
            for (i, d) in enumerate(ds):
                if i == ds.index(d):
                    d.h = np.asfortranarray(np.column_stack([d.h] + [d.predict(xx) for xx in xs]))

    def run(self):
        self.prep()
        self.findbags(10 + min(84, 19 * self.c))
        self.modelsetup()
        self.infer4()
        self.local()

    def local(self):
        # adaptive chunk mutations
        x = self.x[np.argmax(self.v)].copy()
        best = max(self.v)
        while True:
            child = x.copy()
            start = self.r.integers(128)
            length = self.r.integers(10, 70)
            ids = (start + np.arange(length)) % 128
            for i in ids:
                legal = self.legall[child[i - 1] if i else 20, :20] & self.legall[:20, child[i + 1] if i < 127 else 20]
                p = (self.T[x[(i - 1) % 128]] * 0.55 + self.pi * 0.45) * legal
                if p.sum() > 0:
                    child[i] = self.r.choice(20, p=p / p.sum())
            v = self.query(child)
            if v >= best:
                best = v
                x = child

class Domain:
    """Dictionary of complete hypotheses. a: letters, ds: nonzero cumulative offsets,
 w: importance weights, h (built by the caller): per-hypothesis, per-probe counts."""

    def __init__(self, opt, a, ds, w):
        self.o = opt
        self.a = a
        self.ds = ds
        self.w = w
        self.ix = None

    def keep(self, m):
        self.a = self.a[m]
        self.ds = self.ds[m]
        self.w = self.w[m]
        self.h = np.asfortranarray(self.h[m])
        self.ix = None

    def predinit(self, x):
        K = self.o.k
        D = self.o.S + K
        key = x.tobytes()
        obj = self.o
        bc = obj.bitmemo
        if key not in bc:
            board = np.arange(20)[:, None] == x[None, :]
            ix = np.arange(D)[:, None] + np.arange(64)
            bc[key] = tuple((np.packbits(board[:, (ix + base).clip(0, 127)], axis=-1, bitorder='little').view('<u8').ravel() for base in (0, 64)))
            if len(bc) > 220:
                del bc[next(iter(bc))]
        if self.ix is None:
            p = self.a.astype(np.int32) * D
            p[:, 1:] += self.ds
            self.ix = p.T.copy()
            self.fit = np.iinfo(np.uint64).max >> self.ds[:, -1].astype(np.uint64)
        return bc[key]

    def predict(self, x):
        # Bit-parallel matching at 64 base alignments per word.
        m = None
        for (base, bb) in enumerate(self.predinit(x)):
            (h0, h1, h2, h3) = bb[self.ix]
            g0 = h0 | h1
            g1 = h2 | h3
            d0 = h0 & h1
            d1 = h2 & h3
            u = g0 | g1
            v = d0 | d1 | g0 & g1
            w = g0 & d1 | d0 & g1
            z = d0 & d1
            if base:
                u &= self.fit
                v &= self.fit
                w &= self.fit
                z &= self.fit
            cnt = (u != 0).astype(np.uint8)
            cnt += v != 0
            cnt += w != 0
            cnt += z != 0
            m = cnt if base == 0 else np.maximum(m, cnt)
        return m

class BigDom(Domain):
    """Eight-letter variant using bit-sliced carry-save addition and a lexicographic max."""

    def predict(self, x):
        m = None
        for (base, bits) in enumerate(self.predinit(x)):
            h = bits[self.ix]

            def add(x, y, z):
                r = x ^ y
                return (r ^ z, x & y | r & z)
            (u0, v0) = add(h[0], h[1], h[2])
            (u1, v1) = add(h[3], h[4], h[5])
            (u2, v2) = add(h[6], u0, u1)
            b0 = u2 ^ h[7]
            v3 = u2 & h[7]
            (u3, w0) = add(v0, v1, v2)
            b1 = u3 ^ v3
            w1 = u3 & v3
            b2 = w0 ^ w1
            b3 = w0 & w1
            fit = self.fit if base else np.uint64(18446744073709551615)
            top = b3 & fit != 0
            four = b2 & fit != 0
            fit = np.where(four, b2 & fit, fit)
            two = b1 & fit != 0
            fit = np.where(two, b1 & fit, fit)
            one = b0 & fit != 0
            r = (four.astype(np.uint8) << 2) + (two.astype(np.uint8) << 1) + one
            r[top] = 8
            m = r if base == 0 else np.maximum(m, r)
        return m

def solve(initial, sample, evaluate):
    if max(initial['y']) >= 1:
        return
    op = Optim(initial, sample, evaluate)
    try:
        if op.k == 4:
            op.run()
        else:
            op.run8()
    except StopIteration:
        return
    except (ArithmeticError, ValueError, IndexError, RuntimeError, MemoryError):
        # A numerical degeneracy in a truncated candidate set should not lose prior observations.
        try:
            op.local()
        except (StopIteration, ArithmeticError, ValueError, IndexError, RuntimeError, MemoryError):
            return
