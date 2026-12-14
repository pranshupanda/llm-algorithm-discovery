import os
import ctypes
import tempfile
import subprocess
import time
import numpy as np


_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
typedef uint64_t U;
typedef struct { U a,b; } pair;
static U low(int n) {return n<=0?0:n>=64?~(U)0:(((U)1<<n)-1);}
void scores(int nr,int n,int k,uint8_t *rows,uint16_t *code,uint8_t *out){
 for(int r=0;r<nr;r++){
  pair base[20]={0}, b[65*20], mask[65];
  for(int i=0;i<128;i++){
   pair *p=base+rows[r*128+i];
   if(i<64)p->a|=(U)1<<i;else p->b|=(U)1<<(i-64);
  }
  for(int d=0;d<=64;d++){
   mask[d]=(pair){~(U)0,low(64-d)};
   for(int s=0;s<20;s++){
    pair p=base[s];
    b[d*20+s]=(pair){d==0?p.a:d==64?p.b:(p.a>>d)|(p.b<<(64-d)),d==64?0:p.b>>d};
   }
  }
  for(int j=0;j<n;j++){
   uint16_t *v=code+j*k;
   pair m=mask[v[k-1]/20];
   int best=0;
   for(int h=0;h<2;h++){
    U a=((U*)&b[v[0]])[h],c=((U*)&b[v[1]])[h];
    U d=((U*)&b[v[2]])[h],e=((U*)&b[v[3]])[h];
    U l=(a^c),t=a&c,g=d^e,f=d&e;
    U x=l^g,y=t^f^(l&g),z=(t&f)|((t^f)&l&g);
    U hi=0;
    if(k==8){
     for(int i=4;i<8;i++){
      U q=((U*)&b[v[i]])[h], cy=q&x;
      x^=q;q=y&cy;y^=cy;hi|=z&q;z^=q;
     }
    }
    U w=((U*)&m)[h];
    int val=0;
    if(hi&w)val=8;
    else{
     if(z&w){val=4;w&=z;}
     if(y&w){val+=2;w&=y;}
     if(x&w)val++;
    }
    if(val>best)best=val;
   }
   out[r*n+j]=best;
  }
 }
}
void blocks(int nr,int n,uint8_t *rows,uint16_t *code,uint8_t *out){
 for(int r=0;r<nr;r++){
  uint32_t base[20]={0}, b[32*20];
  for(int i=0;i<32;i++)base[rows[32*r+i]]|=(uint32_t)1<<i;
  for(int d=0;d<32;d++)for(int s=0;s<20;s++)b[20*d+s]=base[s]>>d;
  for(int j=0;j<n;j++){
   uint16_t *v=code+8*j;
   uint32_t x=0,y=0,z=0,hi=0,w=UINT32_MAX>>(v[7]/20);
   for(int i=0;i<8;i++){
    uint32_t q=b[v[i]],cy=q&x;
    x^=q;q=y&cy;y^=cy;hi|=z&q;z^=q;
   }
   int val=0;
   if(hi&w)val=8;
   else{
    if(z&w){val=4;w&=z;}
    if(y&w){val+=2;w&=y;}
    if(x&w)val++;
   }
   out[r*n+j]=val;
  }
 }
}
void ll(int n,int r,int k,uint8_t *s,double *msg,double *weight){
 memset(weight,0,n*sizeof(double));
 for(int a=0;a<r;a++){
  double *v=msg+a*(k+1);
  uint8_t *q=s+a*n;
  for(int j=0;j<n;j++)weight[j]+=v[q[j]];
 }
}
void posterior(int n,int r,int k,uint8_t *s,double *lp,double *msg,double *weight,double *hist){
 memcpy(weight,lp,n*sizeof(double));
 for(int a=0;a<r;a++){
  double *v=msg+a*(k+1);
  uint8_t *q=s+a*n;
  for(int j=0;j<n;j++)weight[j]+=v[q[j]];
 }
 double mx=-1e200, sum=0;
 for(int j=0;j<n;j++)if(weight[j]>mx)mx=weight[j];
 for(int j=0;j<n;j++){weight[j]=exp(weight[j]-mx);sum+=weight[j];}
 for(int j=0;j<n;j++)weight[j]/=sum;
 memset(hist,0,r*(k+1)*sizeof(double));
 for(int a=0;a<r;a++){
  double *v=hist+a*(k+1);uint8_t *q=s+a*n;
  for(int j=0;j<n;j++)v[q[j]]+=weight[j];
 }
}
static void rec(int i,int c,int k,int rem,double *in,double *out,int *idx,double p){
 if(i==c){
  if(rem==1)for(int g=0;g<c;g++)out[idx[g]]+=p/in[idx[g]];
  return;
 }
 int lo=i==c-1?rem:1;
 for(int m=lo;m<=k && m<=rem;m++)if(rem%m==0){
  idx[i]=i*(k+1)+m;
  rec(i+1,c,k,rem/m,in,out,idx,p*in[idx[i]]);
 }
}
void factor(int r,int c,int k,int *obs,double *in,double *out){
 int idx[8];
 for(int a=0;a<r;a++,in+=c*(k+1),out+=c*(k+1)){
  memset(out,0,c*(k+1)*sizeof(double));
  if(obs[a]>0)rec(0,c,k,obs[a],in,out,idx,1.);
  else for(int g=0;g<c;g++){
   double p=1.;
   for(int j=0;j<c;j++)if(j!=g)p*=1-in[j*(k+1)];
   out[g*(k+1)]=1;
   for(int m=1;m<=k;m++)out[g*(k+1)+m]=1-p;
  }
 }
}
void maskdist(double *pi,double *P,double *out){
 const int M=1<<20;
 double *a=calloc(M*20,sizeof(double)), *b=calloc(M*20,sizeof(double));
 if(!a || !b){free(a);free(b);return;}
 for(int s=0;s<20;s++)a[(1<<s)*20+s]=pi[s];
 for(int i=1;i<8;i++){
  for(int m=1;m<M;m++)if(__builtin_popcount((unsigned)m)<=i){
   int bits=m;
   while(bits){
    int s=__builtin_ctz((unsigned)bits);
    bits&=bits-1;
    double p=a[20*m+s];
    if(!p)continue;
    a[20*m+s]=0;
    for(int t=0;t<20;t++)b[20*(m|(1<<t))+t]+=p*P[20*s+t];
   }
  }
  double *tmp=b;b=a;a=tmp;
 }
 for(int m=0;m<M;m++){
  double p=0;
  if(__builtin_popcount((unsigned)m)<=8)
    for(int s=0;s<20;s++)p+=a[20*m+s];
  out[m]=p;
 }
 free(a);free(b);
}
"""


def _lib():
    d = tempfile.mkdtemp()
    f = os.path.join(d, "m.c")
    with open(f, "w") as w:
        w.write(_C)
    out = os.path.join(d, "m.so")
    subprocess.run(["cc", "-O3", "-fno-strict-aliasing", "-shared", "-fPIC",
                    f, "-o", out, "-lm"], check=True, timeout=10,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lib = ctypes.CDLL(out)
    for name, sig in [("scores", "iiippp"), ("posterior", "iiippppp"),
                      ("factor", "iiippp"), ("ll", "iiippp"),
                      ("maskdist", "ppp"), ("blocks", "iippp")]:
        func = getattr(lib, name)
        func.argtypes = [ctypes.c_int if s == "i" else ctypes.c_void_p for s in sig]
        func.restype = None
    return lib


def solve(initial, sample, evaluate):
    start = time.monotonic()
    rng = np.random.default_rng(8312)
    c, k = {"s128_easy": (2, 4), "s128_med": (4, 4),
            "s128_hard": (4, 8), "s128_xhard": (8, 4)}[initial["preset"]]
    xs = list(np.asarray(initial["x"], dtype=np.uint8).reshape(-1, 128))
    obs = list(np.rint(np.asarray(initial["y"]).ravel() * k**c).astype(int))
    if max(obs) == k**c:
        return
    try:
        lib = _lib()
    except Exception:
        evaluate(np.asarray(sample(110))[10:].tolist())
        return
    pool = np.asarray(sample(1536), dtype=np.int32)
    cnt = np.bincount((pool[:, :-1]*20 + pool[:, 1:]).ravel(),
                      minlength=400).reshape(20, 20)
    ok = cnt > 0
    np.fill_diagonal(ok, True)
    P = (cnt + 0.18) * ok
    P = P / P.sum(1, keepdims=True)
    pi = np.bincount(pool.ravel(), minlength=20) + 0.01
    pi = pi/pi.sum()
    budget = 100

    def ask(rows):
        nonlocal budget
        rows = np.ascontiguousarray(rows, dtype=np.uint8).reshape(-1, 128)
        vals = evaluate(rows.tolist())
        budget -= len(rows)
        res = []
        for row, y in zip(rows, np.asarray(vals).ravel()):
            if np.isfinite(y):
                v = int(round(float(y)*k**c))
                xs.append(row.copy())
                obs.append(v)
                res.append(v)
            else:
                res.append(-1)
        return res

    bit = (1 << np.arange(20)).astype(np.int32)
    allmask = (1 << 20)-1

    def tomask(x):
        return int(np.bitwise_or.reduce(bit[x], initial=0))

    if k == 4:
        paths = np.indices((20,)*4, dtype=np.uint8).reshape(4, -1).T.copy()
        prob = pi[paths[:, 0]].copy()
        for j in range(1, k):
            prob *= P[paths[:, j-1], paths[:, j]]
        ii = prob > 0
        paths, prob = paths[ii], prob[ii]
    else:
        n = 390000
        paths = np.empty((n, k), np.uint8)
        paths[:, 0] = rng.choice(20, n, p=pi)
        cum = P.cumsum(1)
        cum[:, -1] = 1
        for j in range(1, k):
            paths[:, j] = (rng.random((n, 1)) > cum[paths[:, j-1]]).sum(1)
        prob = np.ones(n)/n
    pathmask = np.bitwise_or.reduce(bit[paths], axis=1)
    basew = np.bincount(pathmask, weights=prob, minlength=1 << 20)
    masks = np.arange(1 << 20, dtype=np.int32)
    bc = np.array([i.bit_count() for i in range(256)], np.int32)
    sz = bc[masks & 255]+bc[(masks >> 8) & 255]+bc[masks >> 16]
    if k == 8:
        lib.maskdist(pi.ctypes.data, P.ctypes.data, basew.ctypes.data)
    zeros = []
    tested = set()

    def pos_update(a):
        nonlocal dirty
        basew[(masks & ~a) == 0] = 0.
        dirty = True

    dirty = True
    for x, v in zip(xs, obs):
        if v:
            pos_update(allmask ^ tomask(x))
    known = []

    def probe(a):
        h = np.flatnonzero((bit & a) == 0)
        if not len(h):
            return None
        if len(h) == 1:
            return np.full(128, h[0], np.uint8)
        mat = ok[np.ix_(h, h)]
        reach = np.linalg.matrix_power(mat.astype(float), len(h)) > 0
        if not reach.all():
            return None
        W = 128 - (128//c-1)
        for retry in range(7):
            row = []
            stretch = rng.choice([1, 1, 2, 3]) if len(h) < 13 else 1
            if k == 8 and retry < 3:
                stretch = rng.choice([3, 4, 5, 7])
            while len(row) < 128:
                for s in rng.permutation(h):
                    if row and not ok[row[-1], s]:
                        cand = h[ok[row[-1], h] & ok[h, s]]
                        if len(cand):
                            row.append(int(rng.choice(cand)))
                        else:
                            queue = [(row[-1], [])]
                            visited = {row[-1]}
                            for cur, pre in queue:
                                if ok[cur, s]:
                                    row.extend(pre)
                                    break
                                for z in h[ok[cur, h]]:
                                    if z not in visited:
                                        visited.add(z)
                                        queue.append((z, pre+[int(z)]))
                    row.extend([int(s)] * (rng.integers(1, stretch+1) if stretch > 1 else 1))
            x = np.array(row[:128], np.uint8)
            if all(np.diff(np.r_[-1, np.flatnonzero(x == s), 128]).max() <= W for s in h):
                return x
        return None

    stopalpha = {2: 36, 4: 67 if k == 8 else 59, 8: 69}[c]

    def new_mass():
        w = basew.copy()
        for e in known:
            w[(masks & e) == e] = 0
        mass = w.copy()
        for j in range(20):
            a = mass.reshape(-1, 2, 1 << j)
            a[:, 1] += a[:, 0]
        return w, mass

    while budget > 100-stopalpha and len(known) < c and time.monotonic()-start < 29:
        if dirty:
            w, mass = new_mass()
            dirty = False
        if mass[-1] <= 0:
            break
        active = [a for a in zeros if mass[a] > 0 and all(a&e != e for e in known)]
        A = min(active, key=lambda a: mass[a]) if active else allmask
        constrained = bool(active)
        if constrained:
            subs = np.flatnonzero((w > 0) & ((masks & ~A) == 0))
            j = int(subs[np.argmax(w[subs])])
            if w[j] >= 0.992*mass[A]:
                known.append(j)
                dirty = True
                continue
        nn = 2200
        u = rng.uniform(0.26, 0.98, size=(nn, 1))
        cand = ((rng.random((nn, 20)) < u) @ bit) & A
        if constrained:
            cand = np.r_[cand, A & ~bit, j]
        else:
            for e in known:
                idx = (cand & e) == e
                if idx.any():
                    cand[idx] &= ~rng.choice(bit[(bit & e) != 0], int(idx.sum()))
        target = .5 if constrained else 1.-.44**(1./(c-len(known)))
        err = np.abs(mass[cand]/mass[A] - target) + rng.random(len(cand))*.012
        success = False
        for idx in np.argsort(err):
            a = int(cand[idx])
            if a == allmask or a in tested or mass[a] <= 0:
                continue
            tested.add(a)
            row = probe(a)
            if row is None:
                continue
            v = ask([row])[0]
            if v == 0:
                zeros.append(a)
            elif v > 0:
                pos_update(a)
                if v == k**c:
                    return
            success = True
            break
        if not success:
            if constrained:
                known.append(j)
                dirty = True
            else:
                break

    slack = 128//c-k

    def randoff(n):
        a = rng.random((n, k-1))
        gap = 1 + np.floor(a / a.sum(axis=1, keepdims=True)*slack).astype(np.int32)
        return np.column_stack((np.zeros(n, np.int32), gap.cumsum(1)))

    if k == 4:
        rawoff = randoff(420000)
        key = rawoff[:, 1]*4096 + rawoff[:, 2]*64 + rawoff[:, 3]
        keys, ct = np.unique(key, return_counts=True)
        offs = np.array([np.zeros_like(keys), keys//4096, keys//64 % 64, keys % 64]).T
        offp = ct/ct.sum()

    def edgepaths(e):
        if k == 4:
            ii = pathmask == e
            return paths[ii], prob[ii]
        h = np.flatnonzero(bit & e).astype(np.uint8)
        seq = h[:, None]
        pr = pi[h]
        seen = bit[h]
        for j in range(1, k):
            nxtmask = seen[:, None] | bit[h]
            filt = (sz[nxtmask]+(k-1-j) >= len(h)) & ok[seq[:, -1, None], h]
            rr, ss = np.nonzero(filt)
            pr = pr[rr]*P[seq[rr, -1], h[ss]]
            seen = nxtmask[rr, ss]
            seq = np.column_stack((seq[rr], h[ss]))
        return seq, pr

    edges = known.copy()
    unres = [a for a in zeros if all(e&a != e for e in known)]
    codes, priors = [], []
    allowed = []
    for g in range(c):
        e = edges[g] if g < len(edges) else None
        if e is not None:
            seq, pr = edgepaths(e)
            if len(seq) == 0:
                e = None
        z = allmask
        if e is None:
            ix = basew[pathmask] > 0
            if unres:
                candz = min(unres, key=lambda a: basew[(masks & ~a) == 0].sum())
                part = (pathmask & ~candz) == 0
                if (ix & part).any():
                    ix &= part
                    z = candz
                unres = [a for a in unres if a & candz != candz]
            if not ix.any():
                ix = np.ones(len(paths), bool)
            seq, pr = paths[ix], prob[ix].copy()
            for old in known:
                pr[pathmask[ix] == old] *= .12
        allowed.append((e, z))
        pr = pr/pr.sum()
        if k == 4 and e is not None:
            cd = (seq[:, None, :] + 20*offs[None, :, :]).reshape(-1, k)
            prior = (pr[:, None]*offp[None, :]).ravel()
        else:
            n = 30000 if k == 8 else 22000
            cd = seq[rng.choice(len(seq), n, p=pr)] + 20*randoff(n)
            prior = np.ones(n)/n
        codes.append(np.ascontiguousarray(cd, dtype=np.uint16))
        priors.append(np.ascontiguousarray(np.log(prior + 1e-100)))

    if k == 8:
        keep = [i for i, (v, x) in enumerate(zip(obs, xs)) if v or
                all(e is None or (e & tomask(x)) for e, z in allowed)]
        if keep:
            xs, obs = [xs[i] for i in keep], [obs[i] for i in keep]

    def score(rows, cd):
        rows = np.ascontiguousarray(rows, dtype=np.uint8)
        ans = np.empty((len(rows), len(cd)), np.uint8)
        lib.scores(len(rows), len(cd), k, rows.ctypes.data, cd.ctypes.data, ans.ctypes.data)
        return ans

    tables = [score(xs, cd) for cd in codes]
    weights = [np.exp(p-p.max()) for p in priors]
    weights = [p/p.sum() for p in weights]
    core = [len(cd) for cd in codes]
    msg = None
    eps = .023 if k == 8 else .018 if len(known) < c else .0015
    channel = np.full((k+1, k+1), eps/(k+1))
    for i in range(k+1):
        channel[i, i] += 1.-3*eps
        channel[i, max(i-1, 0)] += eps
        channel[i, min(i+1, k)] += eps

    def belief(rounds):
        nonlocal msg, weights
        r = len(obs)
        if msg is None:
            msg = np.zeros((c, r, k+1))
        elif r != msg.shape[1]:
            msg = np.pad(msg, ((0, 0), (0, r-msg.shape[1]), (0, 0)))
        vals = np.ascontiguousarray(obs, np.int32)
        hist = np.empty_like(msg)
        for it in range(rounds):
            for g in range(c):
                lib.posterior(len(codes[g]), r, k, tables[g].ctypes.data, priors[g].ctypes.data,
                              msg[g].ctypes.data, weights[g].ctypes.data, hist[g].ctypes.data)
            if it == rounds-1 or time.monotonic()-start > 52:
                break
            cavity = hist*np.exp(np.minimum(-msg, 36))
            cavity /= np.maximum(cavity.sum(2, keepdims=True), 1e-100)
            inp = np.ascontiguousarray((cavity @ channel).transpose(1, 0, 2))
            out = np.empty_like(inp)
            lib.factor(r, c, k, vals.ctypes.data, inp.ctypes.data, out.ctypes.data)
            out = (out @ channel.T).transpose(1, 0, 2)
            out /= np.maximum(out.max(2, keepdims=True), 1e-100)
            newmsg = np.log(np.maximum(out, 1e-12))*(.85 if eps > .01 else .97)
            msg = np.ascontiguousarray(.49*msg + .51*newmsg)

    # Refine sampled length-eight motifs with resample/move steps. The
    # permanent prior cloud provides restarts; the adaptive cloud is sampled
    # at a fractional power of the current product of cavity messages.
    lpi = np.log(pi)
    lP = np.log(np.maximum(P, 1.e-150))
    logcell = np.log([1.e-120, 1, 57, 302, 302, 57, 1, 1.e-120])

    def logprior(s, o, g):
        gap = np.diff(o, axis=1)
        rem = 31-o[:, -1]
        lp = (lpi[s[:, 0]] + lP[s[:, :-1], s[:, 1:]].sum(1)
              + logcell[np.clip(rem, 0, 7)]
              - 7*np.log(np.maximum(.01, gap.max(1)-1+rem/7)))
        mask = np.bitwise_or.reduce(bit[s], axis=1)
        e, z = allowed[g]
        valid = (mask == e) if e is not None else ((mask & ~z) == 0) & (basew[mask] > 0)
        return np.where(valid & (rem > 0) & (rem < 7) & (gap.min(1) > 0), lp, -1e8)

    def rejuvenate(g, n, steps):
        r = len(obs)

        def likelihood(table):
            val = np.empty(table.shape[1])
            lib.ll(len(val), r, k, table.ctypes.data, msg[g].ctypes.data, val.ctypes.data)
            return val

        beta = .55
        L = likelihood(tables[g])
        v = priors[g]+beta*L
        p = np.exp(v-v.max())
        Z = v.max()+np.log(p.sum()) - (np.log(2.) if len(p) > core[g] else 0.)
        ii = rng.choice(len(p), n, p=p/p.sum())
        cd = codes[g][ii]
        s, o = (cd % 20).astype(int), (cd//20).astype(int)
        e, z = allowed[g]
        alphabet = np.flatnonzero(bit & (z if e is None else e))
        oldt = np.ascontiguousarray(tables[g][:, ii])
        oldv = L[ii]
        oldp = logprior(s, o, g)
        rr = np.arange(n)
        col = np.arange(8)
        for t in range(steps):
            sy, of = s.copy(), o.copy()
            ty = rng.integers(100, size=n)
            a = rng.integers(8, size=n)
            b = rng.integers(8, size=n)
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            swap = ty < 13
            sy[rr[swap], a[swap]] = s[rr[swap], b[swap]]
            sy[rr[swap], b[swap]] = s[rr[swap], a[swap]]
            rev = (ty >= 13) & (ty < 21)
            sel = np.where((col >= lo[rev, None]) & (col <= hi[rev, None]),
                           hi[rev, None]+lo[rev, None]-col, col)
            sy[rev] = np.take_along_axis(s[rev], sel, axis=1)
            rep = (ty >= 21) & (ty < 32)
            sy[rr[rep], a[rep]] = rng.choice(alphabet, int(rep.sum()))
            fresh = (ty >= 32) & (ty < 43)
            sy[fresh] = codes[g][rng.integers(core[g], size=int(fresh.sum()))] % 20
            redraw = (ty >= 43) & (ty < 54)
            of[redraw] = randoff(int(redraw.sum()))
            i = rng.integers(1, 8, size=n)
            j = np.where(ty < 78, i, np.where(ty > 92, 7, rng.integers(1, 8, size=n)))
            step = rng.choice([-3, -2, -1, -1, -1, 1, 1, 1, 2, 3], n)
            of += (((ty >= 54)[:, None] & (col >= np.minimum(i, j)[:, None]) &
                    (col <= np.maximum(i, j)[:, None]))*step[:, None])
            lp = logprior(sy, of, g)
            good = np.flatnonzero((lp > -1e7) & ((sy != s) | (of != o)).any(1))
            if len(good):
                q = np.ascontiguousarray((sy[good]+20*of[good]), np.uint16)
                tab = score(xs, q)
                val = likelihood(tab)
                ratio = np.where((fresh | redraw)[good], 0., lp[good]-oldp[good])
                acc = beta*(val-oldv[good])+ratio > np.log(rng.random(len(q))+1.e-100)
                ids = good[acc]
                s[ids], o[ids] = sy[ids], of[ids]
                oldt[:, ids] = tab[:, acc]
                oldv[ids], oldp[ids] = val[acc], lp[ids]
        cd = np.ascontiguousarray(s+20*o, np.uint16)
        codes[g] = np.concatenate((codes[g][:core[g]], cd))
        priors[g] = np.r_[priors[g][:core[g]], Z-np.log(n)-beta*oldv]
        tables[g] = np.ascontiguousarray(np.column_stack((tables[g][:, :core[g]], oldt)))
        weights[g] = np.empty(len(codes[g]))

    def repair(x, fixed=None):
        for i in np.flatnonzero(~ok[x[:-1], x[1:]]):
            if ok[x[i], x[i+1]]:
                continue
            j = i if fixed is not None and fixed[i+1] and not fixed[i] else i+1
            options = np.ones(20, bool)
            if j:
                options &= ok[x[j-1]]
            if j < 127:
                options &= ok[:, x[j+1]]
            a = np.flatnonzero(options)
            if len(a):
                x[j] = rng.choice(a)
        return x

    def design(cdraw, ix):
        perm = rng.permutation(c)
        row = np.empty(128, np.uint8)
        fixed = np.zeros(128, bool)
        B = 128//c
        for i, g in enumerate(perm):
            v = cdraw[g][ix]
            off = (v//20).astype(int)
            sy = v % 20
            st = i*B + rng.integers(B - off[-1])
            o = off + st
            cuts = [i*B]
            for j in range(1, k):
                dist = o[j]-o[j-1]
                cuts.append(o[j-1] + rng.integers(1, dist+1))
            cuts.append((i+1)*B)
            for j in range(k):
                row[cuts[j]:cuts[j+1]] = sy[j]
            fixed[o] = True
        repair(row, fixed)
        extra = int(rng.choice([0, 0, 1, 2, 3, 5]))
        for t in range(extra):
            for g in rng.permutation(c):
                v = cdraw[g][rng.integers(len(cdraw[g]))]
                sy, off = (v % 20).astype(np.uint8), v//20
                st = rng.integers(128-int(off[-1]), size=17)
                pos = st[:, None]+off
                conflict = (row[pos] != sy) & fixed[pos]
                good = ~conflict.any(1)
                for a in np.flatnonzero(good)[:4]:
                    pp = pos[a]
                    left = pp[pp > 0]-1
                    right = pp[pp < 127]+1
                    prev = row[pp].copy()
                    row[pp] = sy
                    if ((~ok[row[left], row[left+1]] & fixed[left]).any() or
                        (~ok[row[right-1], row[right]] & fixed[right]).any()):
                        row[pp] = prev
                        continue
                    fixed[pp] = True
                    break
        return repair(row, fixed)

    # Blockwise search: co-optimize each length-32 run pattern across a
    # posterior ensemble before assembling queries. Preserve an incumbent's
    # blocks in some offspring to make complementary discoveries reusable.
    def hardrows(sub, nh):
        N = 144
        slot = np.arange(32)
        elite = np.array([xs[i] for i in np.argsort(obs)[-min(8, len(obs)):][::-1]])
        parents = elite[rng.choice(len(elite), nh, p=(
            (1/(1+np.arange(len(elite)))**1.5) / (1/(1+np.arange(len(elite)))**1.5).sum()))]
        children = np.empty((nh, 128), np.uint8)
        rate = rng.uniform(size=nh)*.9
        for g in range(c):
            cd = codes[g]
            w = weights[g]
            take = rng.choice(len(cd), N, p=w/w.sum())
            o, s = (cd[take]//20).astype(int), cd[take] % 20
            o += rng.integers(32-o[:, -1])[:, None]
            cuts = rng.integers(o[:, :-1]+1, o[:, 1:]+1)
            blk = s[np.arange(N)[:, None], (slot[:, None] >= cuts[:, None, :]).sum(2)]
            pblk = np.ascontiguousarray(elite[:, 32*g:32*(g+1)])
            blk = np.ascontiguousarray(np.concatenate((blk, pblk)), np.uint8)
            test = np.ascontiguousarray(cd[sub[g][:192]])

            def utility(bs):
                out = np.empty((len(bs), len(test)), np.uint8)
                lib.blocks(len(bs), len(test), bs.ctypes.data, test.ctypes.data, out.ctypes.data)
                return out

            pred = utility(blk)
            for _ in range(2):
                av = pred.mean(1)
                winners = np.argsort(-av-rng.random(len(av))*.25)[:24]
                par = blk[rng.choice(winners, N)]
                donor = blk[rng.integers(len(blk), size=N)]
                # Recombine a stretch, perturb run boundaries, or force a
                # posterior alignment without changing the rest of the block.
                a, b = rng.integers(33, size=(2, N))
                mask = (slot >= np.minimum(a, b)[:, None]) & (slot < np.maximum(a, b)[:, None])
                mut = np.where(mask, donor, par)
                ix = np.arange(N//3)
                disp = rng.choice([-3, -2, -1, 1, 2, 3], len(ix))
                mut[ix] = np.where(mask[ix], np.take_along_axis(par[ix],
                    np.clip(slot+disp[:, None], 0, 31), axis=1), par[ix])
                ix = np.arange(N//3, 2*N//3)
                mut[ix] = par[ix]
                mut[ix[:, None], o[ix]] = s[ix]
                mut = np.ascontiguousarray(mut[ok[mut[:, :-1], mut[:, 1:]].all(1)])
                if len(mut):
                    blk = np.concatenate((blk, mut))
                    pred = np.concatenate((pred, utility(mut)))
            ave = pred.mean(1)
            tour = rng.integers(len(blk), size=(nh, 24))
            merit = ave[tour]+.52*pred[tour, rng.integers(len(test), size=(nh, 1))]
            pick = tour[np.arange(nh), merit.argmax(1)]
            useparent = rng.random(nh) < rate
            arr = blk[pick].copy()
            arr[useparent] = parents[useparent, 32*g:32*(g+1)]
            children[:, 32*g:32*(g+1)] = arr
        return [repair(row) for row in children]

    batch = 0
    cache = set(x.tobytes() for x in xs)
    while budget and max(obs) < k**c and time.monotonic()-start < 54:
        belief(13 if batch == 0 else 6)
        if k == 8 and time.monotonic()-start < 47:
            steps = 8 if batch == 0 else 6
            nmove = 4300 if batch < 2 else 5000
            if batch > 0 and (time.monotonic()-start > 32 and budget > 15):
                nmove, steps = 2600, 4
            for g in range(c):
                rejuvenate(g, nmove, steps)
                if time.monotonic()-start > 50:
                    break
            belief(7)
        if batch == 0 and k != 8:
            for g in range(c):
                lim = 18000
                if len(weights[g]) > lim:
                    w0 = weights[g]
                    order = np.argpartition(-w0, lim//2)[:lim//2]
                    mix = .45*w0 + .32*np.exp(priors[g])/np.exp(priors[g]).sum() + .23/len(w0)
                    mix[order] = 0
                    ii = np.sort(np.r_[order, rng.choice(len(w0), lim-len(order),
                                                         replace=False, p=mix/mix.sum())])
                    codes[g] = np.ascontiguousarray(codes[g][ii])
                    priors[g] = np.ascontiguousarray(priors[g][ii])
                    tables[g] = np.ascontiguousarray(tables[g][:, ii])
                    weights[g] = np.ascontiguousarray(w0[ii]/w0[ii].sum())
        N = 34
        sub = [rng.choice(len(w), 384, p=w/w.sum()) for w in weights]
        if k == 8:
            rows = hardrows(sub, 114)
        else:
            draw = []
            for g, w in enumerate(weights):
                soft = (w + 1e-100)**.72
                p = .8*w/w.sum() + .2*soft/soft.sum()
                draw.append(codes[g][rng.choice(len(w), N, p=p)])
            rows = [design(draw, i) for i in range(N)]
        for _ in range(5):
            base = xs[int(rng.choice(np.flatnonzero(obs == np.max(obs))))].copy()
            donor = rows[rng.integers(N)]
            width = rng.integers(12, 65)
            a = rng.integers(129-width)
            base[a:a+width] = donor[a:a+width]
            rows.append(repair(base))
        rows = [row for row in rows if row.tobytes() not in cache and ok[row[:-1], row[1:]].all()]
        if k == 8:
            rows = list({row.tobytes(): row for row in rows}.values())
        if not rows:
            rows = [pool[rng.integers(len(pool))].astype(np.uint8)]
        pred = np.ones((len(rows), 384), np.int32)
        for g in range(c):
            pred *= score(rows, np.ascontiguousarray(codes[g][sub[g]])).astype(np.int32)
        v = pred/k**c
        best = max(obs)/k**c
        utility = (v.mean(1)*.45 + np.maximum(v-best, 0).mean(1) +
                   .21*np.quantile(v, .88, axis=1))
        ent = np.array([1.-np.square(np.unique(p, return_counts=True)[1]/len(p)).sum()
                        for p in pred])
        acq = utility + ent*max(.04, .30*best)
        chosen = []
        bs = 3 if k != 8 or time.monotonic()-start < 43 else 5
        for _ in range(min(len(rows), budget, bs)):
            j = int(np.argmax(acq))
            chosen.append(rows[j])
            cache.add(rows[j].tobytes())
            acq -= (.035+.10*best)*(pred == pred[j]).mean(1)
            acq[j] = -1e6
        nr = len(xs)
        ask(chosen)
        if len(xs) > nr:
            for g in range(c):
                tables[g] = np.concatenate([tables[g], score(xs[nr:], codes[g])])
        batch += 1
    if budget and max(obs) < k**c and time.monotonic()-start < 57:
        out = []
        for i in range(budget):
            a = xs[int(rng.choice(np.flatnonzero(np.asarray(obs) == max(obs))))].copy()
            b = xs[int(rng.choice(np.argsort(obs)[-6:]))] if i % 2 or k == 8 else pool[rng.integers(len(pool))]
            width = rng.integers(10, 69)
            j = rng.integers(129-width)
            z = rng.integers(129-width)
            if k == 8:
                z = j
            a[j:j+width] = b[z:z+width]
            out.append(repair(a))
        ask(out)
