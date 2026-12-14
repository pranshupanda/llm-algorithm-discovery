"""Fit two regularized categorical similarity models, trading additive extrapolation
against local interpolation according to their recent prediction errors. Mutations
are guided by surrogate gains and randomized posterior-like draws; crossover,
feasibility prediction and within-batch spacing diversify the trials. This assumes
that shared site values convey information and that good partial assignments can
often be combined.
"""
import numpy as np
import torch
from scipy.sparse import csr_matrix


def _matches(a, b):
    at = np.ascontiguousarray(a.T)
    bt = np.ascontiguousarray(b.T)
    out = np.zeros((len(a), len(b)), np.uint8)
    for x, y in zip(at, bt):
        out += x[:, None] == y
    return out


class _Fit:
    def __init__(self, k, nugget):
        self.k = k
        self.noise = nugget
        self.C = torch.empty((4230, 4230), dtype=torch.float64)
        self.n = 0

    def extend(self, x):
        while self.n < len(x):
            i = self.n
            j = min(i + 160, len(x))
            gram = self.k[_matches(x[i:j], x[:j])]
            d = torch.from_numpy(gram[:, i:].copy())
            d.diagonal().add_(self.noise)
            if i:
                u = torch.linalg.solve_triangular(
                    self.C[:i, :i], torch.from_numpy(gram[:, :i]).T,
                    upper=False)
                d.addmm_(u.T, u, beta=1., alpha=-1.)
                self.C[i:j, :i] = u.T
            self.C[i:j, i:j] = torch.linalg.cholesky(d)
            self.n = j

    def inv(self, rhs):
        t = torch.from_numpy(np.ascontiguousarray(rhs))
        return torch.cholesky_solve(t, self.C[:self.n, :self.n]).numpy()


class _Prior:
    def __init__(self, rng, l, s, amp):
        self.a = rng.normal(size=(s, l, 20)) / np.sqrt(l)
        self.b = rng.normal(size=(s, l, 20, 20)) * np.sqrt(amp / l)
        self.i = np.arange(l)
        self.p = np.empty((s, l), int)
        for p in self.p:
            order = rng.permutation(l)
            p[order] = np.roll(order, 1)
        self.inv = np.argsort(self.p, axis=1)

    def pred(self, x):
        out = np.empty((len(x), len(self.p)))
        for j, p in enumerate(self.p):
            out[:, j] = (self.a[j, self.i, x].sum(1) +
                         self.b[j, self.i, x, x[:, p]].sum(1))
        return out

    def grad(self, x, j):
        f = (self.a[j] + self.b[j, self.i, :, x[self.p[j]]] +
             self.b[j, self.inv[j], x[self.inv[j]], :])
        return f - f[self.i, x, None]


def solve(initial, evaluate):
    torch.set_num_threads(3)
    rng = np.random.default_rng(72031)
    seen = set()
    data, values = [], []

    def add(rows, ys):
        for row, y in zip(rows, ys):
            x = np.asarray(row, np.uint8)
            key = x.tobytes()
            if key not in seen:
                seen.add(key)
                data.append(x.copy())
                values.append(float(y))

    add(initial["x"], initial["y"])
    l = len(data[0])
    site = np.arange(l)
    t = np.arange(l + 1) / l
    kernels = [0.6 + t + 0.045*t**2 + 0.003*t**5,
               0.6 + t + 1.1*t**2 + 0.55*t**4 + 0.22*t**10 +
               0.045*np.exp((t-1)*l/2.5)]
    models = [_Fit(kernels[0], 0.00035), _Fit(kernels[1], 0.002)]
    fk = 0.8 + t + 0.8*t**2 + 0.5*t**6 + 0.22*np.exp((t-1)*l/2)
    fm = _Fit(fk, 0.035)
    ns = 5
    log_err_ratio = 0.
    for rnd in range(32):
        xx = np.stack(data)
        yy = np.array(values)
        good = yy != -1.
        x = xx[good]
        y = yy[good]
        best = np.argmax(y)
        ranking = np.argsort(-y)
        z = y - y.mean()
        scale = max(1e-12, np.std(y))
        recent = y[-384:]
        unit = max(1.e-9*scale, y[best]-np.quantile(recent, .65),
                   .18*(np.quantile(recent, .92)-np.quantile(recent, .12)))
        # More conservative constraints when the optimizer is repeatedly rejected.
        fc = unit * (1.2 + 2.7*(1-good[-256:].mean()))
        hasf = not good.all()

        def design(a):
            n = len(a)
            col = (site * 20 + a).astype(np.int32).ravel()
            mat = csr_matrix((np.ones(n*l), col,
                              np.arange(0, (n+1)*l, l, dtype=np.int32)),
                             shape=(n, 20*l))
            return mat.T.tocsr()

        features = design(x)
        if hasf:
            fm.extend(xx)
            fcenter = np.mean(good)
            fa = fm.inv((good.astype(float) - fcenter)[:, None])[:, 0]
            ffeatures = design(xx)
        prior, coeff, sigma = [], [], []
        for h, mod in enumerate(models):
            mod.extend(x)
            pr = _Prior(rng, l, ns, [0.045, 1.1][h])
            noise = rng.normal(size=(len(x), ns)) * np.sqrt(mod.noise)
            rhs = np.column_stack((z, -pr.pred(x) - noise))
            a = mod.inv(rhs)
            sd = np.sqrt(max(np.sum(z*a[:, 0])/len(x), 0.))
            sd = np.clip(sd, .12*scale, 5*scale)
            prior.append(pr)
            coeff.append(a)
            sigma.append(sd)
        w = np.clip(1/(1+np.exp(-np.clip(4*log_err_ratio, -6, 6))), .055, .945)

        cnt = np.array([np.bincount(col, minlength=20) for col in x.T])
        unseen = cnt == 0
        # Absent categories in an otherwise well-sampled initial design are
        # less attractive but are not ruled out.
        misscost = unit * min(.48, unseen.mean()*1.8) * (.6 + .7*hasf)
        p_unseen = misscost * unseen
        elite = ranking[:min(len(x), 180)]
        diverse = [best]
        mind = np.count_nonzero(x[elite] != x[best], axis=1)
        for _ in range(min(15, len(elite)-1)):
            j = np.argmax((mind + rng.uniform(0, .85, len(elite))) /
                          (1 + np.arange(len(elite)) / 42))
            diverse.append(elite[j])
            mind = np.minimum(mind, np.count_nonzero(x[elite] != x[elite[j]], axis=1))

        def grad(k, a, m, des, parent):
            delta = np.diff(k)
            v = np.column_stack((a * delta[np.minimum(m, l-1)],
                                 a * delta[np.maximum(m.astype(int)-1, 0)]))
            hist = (des @ v).reshape(l, 20, 2)
            g = hist[:, :, 0] - hist[site, parent, 1][:, None]
            g[site, parent] = 0
            return g

        candidates = {}
        def propose(row):
            key = row.tobytes()
            if key not in seen and key not in candidates:
                candidates[key] = row.copy()

        def pickparent():
            if rng.random() < .35:
                return x[rng.choice(diverse)]
            r = min(len(ranking)-1, int(rng.exponential(rng.choice([3., 15., 50.]))))
            return x[ranking[r]]

        for anchor in range(55):
            if anchor < 12:
                p = x[best].copy()
            elif anchor < 26:
                p = x[diverse[(anchor-12) % len(diverse)]].copy()
            else:
                p = pickparent().copy()
                if rng.random() < .59:
                    other = pickparent()
                    if rng.random() < .6:
                        mix = rng.random(l) < rng.uniform(.15, .85)
                    else:
                        lo, hi = sorted(rng.choice(l+1, 2, replace=False))
                        mix = (site >= lo) & (site < hi)
                    p[mix] = other[mix]
                    propose(p)
            h = int(rng.random() >= w)
            s = rng.integers(ns)
            strength = rng.choice([0., .48, .85, 1.1])
            a = coeff[h][:, 0] + strength*sigma[h]*coeff[h][:, s+1]
            m = np.sum(x == p, axis=1).astype(np.int32)
            g = grad(kernels[h], a, m, features, p)
            if strength:
                g += strength*sigma[h]*prior[h].grad(p, s)
            if hasf:
                mf = np.sum(xx == p, axis=1).astype(np.int32)
                g += fc*rng.uniform(.55, 1.35)*grad(fk, fa, mf, ffeatures, p)
            g -= p_unseen - p_unseen[site, p][:, None]
            g[site, p] = -np.inf
            if anchor < 12:
                for j in np.argsort(g.ravel())[::-1][:44]:
                    row = p.copy()
                    row[j//20] = j % 20
                    propose(row)
                for _ in range(8):
                    row = p.copy()
                    i = rng.integers(l)
                    row[i] = rng.integers(20)
                    propose(row)
            finite = g[np.isfinite(g)]
            temp = max(1e-10*scale, .32*(np.quantile(finite, .85) -
                                          np.quantile(finite, .18)),
                       .32*np.std(g.max(axis=1)))
            for j in range(29):
                noisy = g + rng.gumbel(size=g.shape)*temp*rng.choice(
                    [.08, .28, .55, .95, 1.6])
                aa = np.argmax(noisy, axis=1)
                gains = noisy[site, aa]
                if j < 7:
                    n = 1+j % 3
                elif j < 16:
                    n = rng.integers(2, min(l, 8)+1)
                elif j < 23:
                    n = max(1, np.count_nonzero(gains > 0))
                else:
                    n = rng.integers(1, max(3, int(.63*l)))
                pos = np.argsort(gains)[-n:]
                row = p.copy()
                row[pos] = aa[pos]
                propose(row)
            # Preserve co-occurring alleles in some proposals.
            for _ in range(3):
                row = p.copy()
                if rng.random() < .4:
                    i, j = rng.choice(l, 2, replace=False)
                    row[i], row[j] = p[j], p[i]
                else:
                    q = pickparent()
                    mix = rng.random(l) < rng.uniform(.08, .8)
                    row[mix] = q[mix]
                propose(row)

        while len(candidates) < 150:
            p = pickparent().copy()
            ix = rng.choice(l, rng.integers(1, l+1), replace=False)
            p[ix] = rng.integers(20, size=len(ix))
            propose(p)
        pool = np.stack(list(candidates.values()))
        n = len(pool)
        mu = np.empty((2, n))
        draws = np.empty((2, ns, n))
        fp = np.ones(n)
        for lo in range(0, n, 128):
            sl = slice(lo, min(lo+128, n))
            q = pool[sl]
            ma = _matches(q, xx if hasf else x)
            if hasf:
                fp[sl] = fcenter + np.einsum('ij,j->i', fk[ma], fa)
                ma = np.ascontiguousarray(ma[:, good])
            for h in range(2):
                pred = (torch.from_numpy(kernels[h][ma]) @
                        torch.from_numpy(coeff[h])).numpy()
                mu[h, sl] = pred[:, 0] + np.mean(y)
                draws[h, :, sl] = (sigma[h]*(pred[:, 1:]+prior[h].pred(q))).T

        mean = w*mu[0] + (1-w)*mu[1]
        violation = fc*(1-np.clip(fp, -.25, 1.03))
        absence = misscost * unseen[site, pool].sum(axis=1)
        penalty = violation + absence
        db = np.count_nonzero(pool != x[best], axis=1)
        locality = max(1e-10*scale, np.quantile(mean-penalty, .98) -
                       np.quantile(mean-penalty, .72), .08*unit)
        used = np.zeros(n, bool)
        crowd = np.zeros(n)
        picks = []
        # Interleave exploitation, coherent randomized models and close probes.
        for j in range(128):
            h = int(rng.random() >= w)
            if j % 5 < 2:
                acq = mean - penalty
            else:
                s = rng.integers(ns)
                acq = (.75*mu[h]+.25*mean +
                       draws[h, s]*rng.uniform(.52, 1.15) -
                       penalty*rng.uniform(.55, 1.35))
            v = acq - locality*crowd*rng.uniform(.45, 1.3)
            if j % 11 == 5 and np.any((db == 1) & ~used):
                v[db != 1] = -np.inf
            elif j % 13 == 4 and np.any((db <= 3) & ~used):
                v[db > 3] = -np.inf
            v[used] = -np.inf
            i = np.argmax(v)
            picks.append(i)
            used[i] = True
            dist = np.count_nonzero(pool != pool[i], axis=1)
            crowd += np.exp(-dist / (1.65+.033*l))
        rows = pool[picks]
        vals = np.asarray(evaluate(rows.tolist()), dtype=float)
        valid = vals != -1.
        if valid.sum() >= 4:
            resid = mu[:, picks][:, valid] - vals[valid]
            errors = np.sqrt(np.mean(resid**2, axis=1)) + 1e-12*scale
            lr = np.clip(np.log(errors[1]/errors[0]), -2., 2.)
            log_err_ratio = (.55*log_err_ratio + .45*lr) if rnd else lr
        add(rows, vals)
