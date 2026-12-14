import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ctypes
import subprocess
import tempfile
import time
import itertools
import math
import numpy as np

_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef unsigned char B;
typedef uint64_t U;
typedef uint16_t H;
static inline int match(const U*x,const int*a,const int*s,U v){
 U A=x[a[0]]&v,Bb=(x[a[1]]>>s[1])&v,C=(x[a[2]]>>s[2])&v,D=(x[a[3]]>>s[3])&v;
 U p=A&Bb,q=C&D,b=A|Bb,c=C|D;
 if(p&q)return 4;
 if((p&c)|(q&b))return 3;
 if(p|q|(b&c))return 2;
 return (b|c)!=0;
}
void masks(int n,int l,B*x,U*b){
 for(int i=0;i<n;i++)for(int j=0;j<l;j++)b[i*20+x[i*l+j]]|=(U)1<<j;
}
static inline void dec(const H*m,int*a,int*s){
 for(int i=0;i<4;i++){a[i]=m[i]%20;s[i]=m[i]/20;}
}
void feats(int l,int k,H*m,int n,U*b,B*out){
 #pragma omp parallel for if(k*n>500000) num_threads(4)
 for(int h=0;h<k;h++){
  int a[4],s[4];dec(m+4*h,a,s);U v=~(U)0>>(64-l+s[3]);
  for(int i=0;i<n;i++)out[h*n+i]=match(b+20*i,a,s,v);
 }
}
void rankm(int l,int k,H*m,int n,int nf,U*b,B*ok,float*t,float*out){
 #pragma omp parallel for if(k>4000) num_threads(5)
 for(int h=0;h<k;h++){
  int a[4],s[4];dec(m+4*h,a,s);U v=~(U)0>>(64-l+s[3]);
  float score=0;
  for(int i=0;i<n;i++){
   int z=match(b+20*i,a,s,v);
   if(!(ok[i]&(1<<z))){score=-1.e20f;break;}
   if(i<nf)score+=t[i*5+z];
  }
  out[h]=score;
 }
}
void gen(int l,int k,B*x,B*tri,H*out){
 for(int h=0;h<k;h++,tri+=3){
  for(int j=0;j<l;j++){
   if(j==tri[0]||j==tri[1]||j==tri[2])continue;
   int p[4],u=0,pos=0;
   for(int t=0;t<4;t++){
    if(t==u && (u==3||j<tri[u])){p[t]=j;pos=t;}
    else{p[t]=tri[u++];}
   }
   int v[4];for(int t=0;t<4;t++)v[t]=20*(p[t]-p[0])+x[p[t]];
   for(int a=0;a<20;a++){
    v[pos]=20*(j-p[0])+a;
    for(int t=0;t<4;t++)*out++=v[t];
   }
  }
 }
}

static uint32_t seed=25472577;
static inline uint32_t rn(){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
static inline float uf(){return (rn()>>8)*(1.f/16777216.f);}
#define K 20
typedef struct{
 int l,nm,fix[64],best[64],bestn,nodes,limit,soft;
 int a[K][4],s[K][4],off[K][64],no[K],ord[K];
 float strength;
 B *edge,*base,*site;
} Ctx;
static inline int permit(B x,int soft){return x==1||(soft&&x==0);}
static void dfs(Ctx*c,int d,int cnt){
 if(cnt>c->bestn){c->bestn=cnt;memcpy(c->best,c->fix,c->l*sizeof(int));}
 if(d>=c->nm||cnt+c->nm-d<=c->bestn||c->nodes++>=c->limit)return;
 int h=c->ord[d], *a=c->a[h],*s=c->s[h];
 int jj[64],nn=0;float vv[64];
 for(int u=0;u<c->no[h];u++){
  int j=c->off[h][u],good=1;float val=0;
  for(int i=0;i<4;i++){
   int p=j+s[i],z=a[i],f=c->fix[p];
   int left=p&&c->fix[p-1]>=0?c->edge[c->fix[p-1]*20+z]:1;
   int right=p+1<c->l&&c->fix[p+1]>=0?c->edge[z*20+c->fix[p+1]]:1;
   if((f>=0&&f!=z)||!permit(left,c->soft)||!permit(right,c->soft)){good=0;break;}
   val+=c->strength*(c->base[p]==z)+.65f*(f>=0);
   if(c->soft)val-=4.f*((left!=1)+(right!=1))+7.f*(c->site[20*p+z]!=1);
  }
  if(good){jj[nn]=j;vv[nn++]=val+2.7f*uf();}
 }
 for(int u=0;u<nn && c->nodes<c->limit && c->bestn<cnt+c->nm-d;u++){
  int t=u;for(int v=u+1;v<nn;v++)if(vv[v]>vv[t])t=v;
  int j=jj[t],save[4];jj[t]=jj[u];vv[t]=vv[u];
  for(int i=0;i<4;i++){save[i]=c->fix[j+s[i]];c->fix[j+s[i]]=a[i];}
  dfs(c,d+1,cnt+1);
  for(int i=0;i<4;i++)c->fix[j+s[i]]=save[i];
 }
 if(!nn)dfs(c,d+1,cnt);
}
void build(int n,int l,B*b,H*m,int nm,B*edge,B*site,float*strength,B*prot){
 for(int r=0;r<n;r++,b+=l,m+=nm*4,prot+=l){
  Ctx c;c.l=l;c.base=b;c.edge=edge;c.site=site;c.soft=strength[r]<0;
  c.strength=fabsf(strength[r]);c.nodes=0;c.limit=l==15?300:75;c.bestn=-1;
  for(int j=0;j<l;j++)c.fix[j]=prot[j]?b[j]:-1;
  int h=0;float pr[K];
  for(;h<nm&&h<K&&m[4*h]!=65535;h++){
   int *s=c.s[h], *a=c.a[h];dec(m+4*h,a,s);
   int no=0;
   for(int j=0;j+s[3]<l;j++){
    int good=1;
    for(int i=0;i<4;i++){int p=j+s[i],z=a[i];
     if(!permit(site[p*20+z],c.soft)||(c.fix[p]>=0&&c.fix[p]!=z)||
        (i&&s[i-1]+1==s[i]&&!permit(edge[a[i-1]*20+z],c.soft))){good=0;break;}
    }
    if(good)c.off[h][no++]=j;
   }
   c.no[h]=no;c.ord[h]=h;pr[h]=(no?no:1000)*(.6f+.9f*uf());
  }
  c.nm=h;
  for(int i=0;i<h;i++){
   int t=i;for(int j=i+1;j<h;j++)if(pr[c.ord[j]]<pr[c.ord[t]])t=j;
   int z=c.ord[t];c.ord[t]=c.ord[i];c.ord[i]=z;
  }
  dfs(&c,0,0);
  float prev[20]={0},cur[20];B back[64][20];
  for(int j=0;j<l;j++){
   for(int a=0;a<20;a++){
    float best=0;int bi=0;
    if(j){best=1.e25f;
     for(int k=0;k<20;k++){
      int e=edge[k*20+a];
      float v=prev[k]+(e==1?0.f:(c.soft&&e==0?8.f:300.f));
      if(v<best){best=v;bi=k;}
     }
    }
    back[j][a]=bi;int e=site[20*j+a];
    cur[a]=best+(e==1?0.f:(c.soft&&e==0?15.f:300.f))+
       (c.best[j]<0||c.best[j]==a?0.f:(c.soft?110.f:45.f))+(b[j]==a?0.f:1.f)+.9f*uf();
   }
   memcpy(prev,cur,sizeof(prev));
  }
  int a=0;for(int k=1;k<20;k++)if(prev[k]<prev[a])a=k;
  for(int j=l-1;j>=0;j--){b[j]=a;a=back[j][a];}
 }
}
"""

def _load():
    d=tempfile.mkdtemp()
    p=os.path.join(d,'opt.c')
    with open(p,'w') as f:f.write(_SRC)
    s=os.path.join(d,'opt.so')
    cmd=['cc','-O3','-fPIC','-shared',p,'-o',s]
    if subprocess.run(cmd+['-fopenmp'],stderr=subprocess.DEVNULL).returncode:
        subprocess.run(cmd,check=True)
    lib=ctypes.CDLL(s)
    I,P=ctypes.c_int,ctypes.c_void_p
    for name,args in [('masks',[I,I,P,P]),('gen',[I,I,P,P,P]),('feats',[I,I,P,I,P,P]),
                      ('rankm',[I,I,P,I,I,P,P,P,P]),('build',[I,I,P,P,I,P,P,P,P])]:
        f=getattr(lib,name)
        f.argtypes=args
        f.restype=None
    return lib

def _ptr(x):return x.ctypes.data

def _code(y):
    a,p=math.frexp(float(y))
    v=int(round(a*(1<<50)))
    d=50-p
    while v and not v&1:
        v>>=1;d-=1
    t=0
    while v>1 and v%3==0:
        v//=3;t+=1
    return t,d-2*t,v==1 and d>=2*t

def solve(initial,evaluate):
    start=time.monotonic()
    lib=_load()
    try:
        from threadpoolctl import threadpool_limits
        limiter=threadpool_limits(limits=1,user_api='blas')
    except ImportError:
        limiter=None
    rng=np.random.default_rng(2043)
    X=np.ascontiguousarray(initial['x'],np.uint8)
    Y=np.array(initial['y'],float)
    par=np.full(len(Y),-1,int)
    one=np.full(len(Y),-1,int)
    l=X.shape[1]
    seen={v.tobytes() for v in X}
    empty=np.zeros((0,4),np.uint16)
    saved=empty
    models=empty
    conf=np.empty(0,float)
    alternatives=[]
    anchors=[]
    scans={}
    ref=int(np.argmax(Y))
    bestval=-1
    age=0
    nfit=0
    mine_elapsed=0.
    exact_pool=None
    exact_n=0
    def uniq(M):
        return np.unique(np.ascontiguousarray(M,np.uint16).view(np.uint64)).view(np.uint16).reshape(-1,4)
    def mask(x):
        b=np.zeros((len(x),20),np.uint64)
        lib.masks(len(x),l,_ptr(x),_ptr(b))
        return b
    def feat(m,b):
        f=np.empty((len(m),len(b)),np.uint8)
        lib.feats(l,len(m),_ptr(m),len(b),_ptr(b),_ptr(f))
        return f
    def maketd(y):
        vals={v:_code(v) for v in set(y) if v>0}
        if not vals or any(not z[2] for z in vals.values()):return None
        return np.array([vals[v][:2] if v>0 else (0,0) for v in y],np.int32)
    def allowed(y,td):
        t,d=td.T
        return np.where(y>0,16+8*(t>0)+4*(d>0)+2*(d>=2),31).astype(np.uint8)
    def drops(q,ry):
        if ry[q]<=0:return {}
        arr=scans.get(q,[])
        ef={}
        for i in arr:
            if ry[i]>=0 and ry[i]<ry[q]-.000000000001:
                p=one[i]
                ef[p]=max(ef.get(p,0),1-ry[i]/ry[q])
        return ef

    def exact():
        # A positive observation with no power-of-two deficit certifies a
        # three-token seed for EVERY latent factor, at an unknown translation.
        nonlocal exact_pool,exact_n
        y=Y[good]
        td=maketd(y)
        if td is None:return
        z=np.flatnonzero((td[:,1]==0)&(y>0))
        if not len(z):return
        k=z[np.argmax(y[z])]
        if exact_pool is None:
            tri=np.array(list(itertools.combinations(range(l),3)),np.uint8)
            mm=np.empty((len(tri)*(l-3)*20,4),np.uint16)
            lib.gen(l,len(tri),_ptr(X[good[k]]),_ptr(tri),_ptr(mm))
            exact_pool=uniq(mm)
        bits=mask(X[good])
        if len(exact_pool) and exact_n<len(y):
            order=exact_n+np.argsort(-y[exact_n:]+.06*rng.random(len(y)-exact_n))
            b=bits[order];ok=allowed(y[order],td[order])
            raw=np.empty(len(exact_pool),np.float32)
            lib.rankm(l,len(exact_pool),_ptr(exact_pool),len(b),0,_ptr(b),_ptr(ok),_ptr(raw),_ptr(raw))
            exact_pool=exact_pool[raw>-1e18]
        exact_n=len(y)
        M=exact_pool
        if not 0<len(M)<=30000:return
        sample=np.unique(np.r_[k,rng.choice(len(y),min(96,len(y)),False),
                             rng.choice(min(128,len(y)),min(64,len(y)),False),
                             rng.choice(z,min(24,len(z)),False)])
        deadline=time.monotonic()+.8
        for attempt in range(4):
            F=feat(M,bits[sample])
            zz=y[sample]==0
            F[:,zz]=np.where(F[:,zz]>0,4,0)
            # Observational equivalence classes: backtrack over classes, not
            # over indistinguishable completions of the same triple.
            _,ix,inv=np.unique(F.view('V%d'%len(sample)).ravel(),return_index=True,return_inverse=True)
            inv=inv.ravel()
            ix=ix[rng.permutation(len(ix))]
            W=F[ix]
            A=np.concatenate((W[:,~zz]==3,np.maximum(0,3-W[:,~zz].astype(np.int8)),W[:,zz]==0),axis=1).astype(np.int8)
            R=np.r_[td[sample[~zz],0],td[sample[~zz],1],np.ones(zz.sum(),np.int32)]
            m=A.shape[1]-zz.sum()
            def boards(test):
                return [int.from_bytes(w.tobytes(),'little') for w in np.packbits(test.T,axis=1,bitorder='little')]
            b1=boards(A>0);b2=boards(A==2)
            allbits=(1<<len(ix))-1
            nodes=[0]
            def search(r,valid,path):
                cols=np.flatnonzero(r>0)
                if not len(cols):return path
                nodes[0]+=1
                if len(path)>=14 or nodes[0]>1600 or time.monotonic()>deadline:return
                few=len(ix)+1
                options=0
                for j in cols:
                    g=valid&b1[j]
                    v=g.bit_count()
                    if not v:return
                    if v<few:few=v;options=g
                while options:
                    i=(options&-options).bit_length()-1
                    bit=1<<i
                    valid^=bit;options^=bit
                    a=A[i]
                    nxt=r-a
                    if len(nxt)>m:nxt[m:]=np.maximum(nxt[m:],0)
                    if np.any(nxt[:m]<0):continue
                    usable=valid
                    for j in np.flatnonzero((a[:m]>0)&(nxt[:m]==0)):
                        usable &= ~b1[j]
                    for j in np.flatnonzero((a[:m]>0)&(nxt[:m]==1)):
                        usable &= ~b2[j]
                    res=search(nxt,usable,path+[i])
                    if res is not None:return res
                    if nodes[0]>1600 or time.monotonic()>deadline:return
            sol=search(R,allbits,[])
            if not sol:return
            sel=ix[sol]
            f=feat(M[sel],bits)
            wrong=np.flatnonzero(np.where(y>0,
                    ((f==3).sum(axis=0)!=td[:,0])|(np.maximum(0,3-f.astype(np.int8)).sum(axis=0)!=td[:,1])|
                    (f.min(axis=0)==0),f.min(axis=0)!=0))
            if len(wrong):
                sample=np.unique(np.r_[sample,rng.choice(wrong,min(48,len(wrong)),False)])
                continue
            out=[]
            for j,i in enumerate(sel):
                cand=M[inv==inv[i]]
                groups=[]
                for s in range(0,len(cand),512):
                    C=cand[s:s+512]
                    ff=feat(C,bits)
                    g=np.all((ff==f[j])|((y==0)&(ff>0)&(f[j]>0)),axis=1)
                    if np.any(g):groups.append(C[g])
                G=np.concatenate(groups)
                # Prior favouring hypotheses with a realizable full alignment.
                pos=G.astype(int)//20;tok=G%20
                npos=np.zeros(len(G))
                for shift in range(l):
                    valid=pos[:,-1]+shift<l
                    valid &= np.all(site[np.minimum(l-1,pos+shift),tok]==1,axis=1)
                    valid &= np.all((np.diff(pos,axis=1)>1)|(edge[tok[:,:-1],tok[:,1:]]==1),axis=1)
                    npos+=valid
                p=(npos+.045)**.64
                out.append((G,p/p.sum()))
            return out

    def mine():
        nonlocal models,alternatives,conf,saved,nfit
        tic=time.monotonic()
        ids=np.flatnonzero(Y>=0)
        n=len(ids)
        y=Y[ids]
        td=maketd(y)
        if td is None:return
        rawok=allowed(y,td)
        bits=mask(X[ids])
        rt=td.copy()
        useful=np.ones(n,bool)
        fs=feat(models,bits)
        locked=[]
        for g in np.argsort(-conf):
            if conf[g]<.55 or (nfit%4==3 and rng.random()<.32):continue
            f=fs[g]
            if np.any(((allowed(y,rt)>>f)&1)==0):continue
            rt[y>0,0]-=(f[y>0]==3)
            rt[y>0,1]-=np.maximum(0,3-f[y>0].astype(np.int32))
            useful &= f!=0
            locked.append(g)
        ok=allowed(y,rt)
        ry=np.full(len(Y),-1.)
        ry[ids]=np.where(y>0,.75**rt[:,0]*.5**rt[:,1],np.where(useful,0.,-1.))
        c=max(1,int(np.max(rt[:,0]+(rt[:,1]+1)//2)))
        if c>18:return
        weights=np.ones(n)
        weights[ids<128]*=2.6
        weights[~useful]*=.12
        for v in set(y):
            ix=y==v
            weights[ix]*=min(3.,(n/(10*max(1,ix.sum())))**.4)
        def sample(sz):
            return rng.choice(n,min(n,sz),replace=False,p=weights/weights.sum())
        s=sample(205)
        e=sample(305)
        e=e[~np.isin(e,s)]
        s=s[np.argsort(ok[s]+rng.random(len(s))*3)]
        order=np.r_[s,e]
        bx=bits[order];o=ok[order]
        T=np.zeros((len(s),5),np.float32)
        pos=y[s]>0
        if not pos.any():return
        for j in (0,1):
            tar=rt[s[pos],j]
            avg=tar.mean()/max(c,len(models)-len(locked))
            for z in range(1,5):
                f=(float(z==3) if j==0 else max(0,3-z))-avg
                T[pos,z]+=(2*(tar-tar.mean())*f-f*f)*(1 if j==0 else .85)
        T[(~pos)&useful[s],0]=2.0
        def rank(M):
            v=np.empty(len(M),np.float32)
            lib.rankm(l,len(M),_ptr(M),len(order),len(s),_ptr(bx),_ptr(o),_ptr(T),_ptr(v))
            return v

        allq=list(dict.fromkeys(anchors[::-1]+list(scans)[::-1]))[:100]
        ed={q:drops(q,ry) for q in allq}
        full=[]
        limits=28 if l==64 else 21
        for q in allq[:50]:
            keys=list(ed[q])
            if len(keys)<4:continue
            if len(keys)>limits:keys=list(rng.choice(keys,limits,replace=False))
            C=np.array(list(itertools.combinations(sorted(keys),4)),int)
            full.append(((C-C[:,:1])*20+X[q,C]).astype(np.uint16))
        if not full:full=[empty]
        viable=[q for q in allq if len(ed[q])>=2]
        chosen=[]
        if viable:
            chosen=[viable[0]]
            oth=[q for q in viable[1:] if len(ed[q])>=3]
            for _ in range(min(2,len(oth))):
                q=max(oth,key=lambda q:(min(1.,ry[q])+.25)*(1+rng.random())*(1 if len(ed[q])>=3 else .2))
                chosen.append(q);oth.remove(q)
        else:chosen=[ref]
        retained=[]
        MM=uniq(np.concatenate(full))
        if len(MM):
            v=rank(MM)
            g=np.flatnonzero(v>-1e18)
            if len(g)>9000:g=g[np.argpartition(v[g]+rng.normal(0,1,len(g)),-9000)[-9000:]]
            retained.append(MM[g])
        for ai,q in enumerate(chosen):
            ef=ed.get(q,{})
            sites=list(ef)
            if len(sites)<6:
                ext=[p for p in rng.permutation(l) if p not in ef]
                sites+=ext[:max(2,6-len(sites))]
            tris=np.array(list(itertools.combinations(sorted(sites),3)),np.uint8)
            limit=(470 if l==64 else 520)//(1+ai)
            if not len(tris):continue
            if len(tris)>limit:
                effects=np.array([ef.get(j,0.) for j in range(l)])[tris]
                w=.27+1.9*np.exp(-16*np.ptp(effects,axis=1))
                w*=np.where(effects.min(axis=1)>0,1,.25)
                tris=tris[rng.choice(len(tris),limit,replace=False,p=w/w.sum())]
            for k in range(0,len(tris),30):
                if time.monotonic()-tic>3.3 or time.monotonic()-start>44:break
                tri=np.ascontiguousarray(tris[k:k+30])
                mm=np.empty((len(tri)*(l-3)*20,4),np.uint16)
                lib.gen(l,len(tri),_ptr(X[q]),_ptr(tri),_ptr(mm))
                v=rank(mm)
                g=np.flatnonzero(v>-1e18)
                if len(g)>700:
                    g=np.r_[g[np.argpartition(v[g]+rng.normal(0,.7,len(g)),-550)[-550:]],
                            rng.choice(g,150,replace=False)]
                if len(g):retained.append(mm[g])
        if retained:
            N=uniq(np.concatenate(retained))
            v=rank(N)
            g=np.flatnonzero(v>-1e18)
            if len(g)>8200:
                g=g[np.argpartition(v[g]+rng.normal(0,1.1,len(g)),-8200)[-8200:]]
            N=N[g]
        else:N=empty
        M=uniq(np.concatenate([N,saved,models]))
        if len(M)==0:return
        raw=np.empty(len(M),np.float32)
        lib.rankm(l,len(M),_ptr(M),n,0,_ptr(bits),_ptr(rawok),_ptr(T),_ptr(raw))
        M=M[raw>-1e18]
        if not len(M):return
        weights[~useful]/=.12
        s=sample(520)
        inv=np.full(len(Y),-1,int);inv[ids]=np.arange(n)
        pi=inv[par[ids]]
        pairs=np.flatnonzero((par[ids]>=0)&(pi>=0)&(y>0)&(y[np.maximum(0,pi)]>0))
        if len(pairs)>280:
            pw=.6+2.0*(y[pairs]!=y[pi[pairs]])+.6*(one[ids[pairs]]>=0)
            pairs=rng.choice(pairs,280,replace=False,p=pw/pw.sum())
        order=np.r_[s,pairs,pi[pairs]]
        bb=bits[order]
        ps=y[s]>0
        ns,npair=len(s),len(pairs)
        def matrix(f,td):
            mats=[];tg=[]
            for j in range(3):
                if j==2 and np.all(ps):continue
                a=((f==3) if j==0 else np.maximum(0,3-f.astype(np.int16)) if j==1 else (f==0)).astype(np.float32)
                t=(td[order,j] if j<2 else y[order]==0).astype(np.float32)
                b=a[:,:ns][:,ps].copy() if j<2 else a[:,:ns].copy()
                u=t[:ns][ps].copy() if j<2 else t[:ns].copy()
                if not len(u):continue
                b-=b.mean(axis=1,keepdims=True);u-=u.mean()
                sc=(1.,.9,1.55)[j]
                mats.append(b*sc);tg.append(u*sc)
                if npair and j<2:
                    mats.append((a[:,ns:ns+npair]-a[:,ns+npair:])*sc*1.45)
                    tg.append((t[ns:ns+npair]-t[ns+npair:])*sc*1.45)
            return np.ascontiguousarray(np.column_stack(mats),np.float32),np.concatenate(tg)
        key=lambda m:m.view(np.uint64).ravel()
        must=np.isin(key(M),key(models))
        if len(M)>2700:
            scores=[]
            for a in range(0,len(M),800):
                A,t=matrix(feat(M[a:a+800],bb),rt)
                scores.append(2*(A@t)-np.einsum('ij,ij->i',A,A))
            v=np.concatenate(scores)
            v+=rng.normal(0,1,len(v))
            v[must]=1e25
            keep=np.argpartition(v,-2140)[-2140:]
            old=np.flatnonzero(np.isin(key(M),key(saved)))
            if len(old)>460:old=rng.choice(old,460,replace=False)
            M=M[np.unique(np.r_[keep,old,rng.choice(len(M),120,replace=False)])]
        A,t=matrix(feat(M,bb),td)
        norms=np.einsum('ij,ij->i',A,A)
        val=A@t
        cache={}
        def gram(i):
            if i not in cache:cache[i]=A@A[i]
            return cache[i]
        ix=[]
        def grow():
            h=2*val-norms
            if ix:h[ix]=-1e22
            i=int(np.argmax(h))
            if h[i]<max(.85,.005*norms[i]):return False
            ix.append(i);val[:]-=gram(i)
            return True
        cap=min(16,max(5,2*int((td[:,0]+(td[:,1]+1)//2).max())+2))
        for _ in range(cap):
            if not grow():break
        if not ix:return
        for it in range(5):
            changed=False
            for j in range(len(ix)-1,-1,-1):
                i=ix[j];val+=gram(i)
                h=2*val-norms;h[ix]=-1e22;h[i]=2*val[i]-norms[i]
                b=int(np.argmax(h))
                if h[b]<.7:
                    ix.pop(j);changed=True;continue
                if h[b]<h[i]+.001:b=i
                ix[j]=b;val-=gram(b);changed|=i!=b
            while len(ix)<cap and grow():changed=True
            if not changed:break
        if not ix:return
        alts=[];cf=[]
        for i in ix:
            h=2*(val+gram(i))-norms
            h[ix]=-1e22;h[i]=2*(val[i]+gram(i)[i])-norms[i]
            top=np.argsort(-h)[:min(140,len(M))]
            dif=np.minimum(0,h[top]-h[top[0]])
            p=np.exp(np.maximum(-55,dif/2.4));p/=p.sum()
            alts.append((M[top],p))
            gap=min(25.,-dif[1]) if len(dif)>1 else 25.
            coeff=1.+val[i]/max(1.,norms[i])
            cf.append(float(np.clip((coeff-.65)*2.6,0,1))*min(1.,.27+gap/8))
        saved=M
        models=M[ix];conf=np.array(cf);alternatives=alts;nfit+=1

    def exact_design(groups):
        # Sample assemblies from the entire surviving equivalence classes.
        # Also try joint placements outside the empirical support, learning
        # exclusions when a failed query isolates a single unknown rule.
        si=site.copy()
        ed=edge.copy()
        bad=X[Y<0]
        if len(bad):
            s=site[np.arange(l),bad]==0
            e=edge[bad[:,:-1],bad[:,1:]]==0
            isolated=s.sum(axis=1)+e.sum(axis=1)==1
            rr,j=np.nonzero(s&isolated[:,None]);si[j,bad[rr,j]]=2
            rr,j=np.nonzero(e&isolated[:,None]);ed[bad[rr,j],bad[rr,j+1]]=2
        n=384
        pp=rng.choice(elites,n)
        rows=X[pp].copy()
        mut=rng.random(rows.shape)<rng.uniform(.0,.9,(n,1))
        noise=X[rng.choice(good,n)]
        rows[mut]=noise[mut]
        ms=np.stack([g[rng.choice(len(g),n,p=.92*p+.08/len(p))] for g,p in groups],axis=1)
        ms=np.ascontiguousarray(ms,np.uint16)
        st=rng.uniform(.1,2.1,n).astype(np.float32)
        st[rng.random(n)<.47]*=-1
        prot=np.zeros_like(rows)
        lib.build(n,l,_ptr(rows),_ptr(ms),len(groups),_ptr(ed),_ptr(si),_ptr(st),_ptr(prot))
        sc=np.ones(n)
        for j in range(len(groups)):
            pos=ms[:,j]//20;tok=ms[:,j]%20
            bestf=np.zeros(n)
            for shift in range(l):
                f=np.sum(rows[np.arange(n)[:,None],np.minimum(l-1,pos+shift)]==tok,axis=1)
                bestf=np.maximum(bestf,np.where(pos[:,-1]+shift<l,f,0))
            sc*=bestf*.25
        unknown=(site[np.arange(l),rows]==0).sum(axis=1)+(edge[rows[:,:-1],rows[:,1:]]==0).sum(axis=1)
        val=sc-.025*np.minimum(unknown,6)+rng.uniform(0,.02,n)
        for j in np.argsort(-val):
            if sc[j]<1 and len(batch)>=50:break
            add(rows[j],pp[j])
            if len(batch)>=96:break

    for rd in range(32):
        best=Y.max()
        if best>=1.:
            evaluate([X[int(np.argmax(Y))].tolist()]*128)
            continue
        good=np.flatnonzero(Y>=0)
        top=good[np.argsort(-Y[good],kind='stable')]
        elites=top[:min(len(top),180)]
        Xg=X[good]
        site=np.zeros((l,20),np.uint8);edge=np.zeros((20,20),np.uint8)
        site[np.arange(l)[None,:],Xg]=1
        edge[Xg[:,:-1],Xg[:,1:]]=1
        ex=None
        if l==15 and rd>=3 and time.monotonic()-start<44:
            tic=time.monotonic()
            ex=exact()
            mine_elapsed+=time.monotonic()-tic
        if ex is None and rd%2 and time.monotonic()-start<43 and mine_elapsed<37:
            tic=time.monotonic()
            mine()
            mine_elapsed+=time.monotonic()-tic
        trusted=np.flatnonzero(conf>.55)
        residual=Y.copy()
        if len(trusted):
            f=feat(models[trusted],mask(X))
            pred=(f*.25).prod(axis=0)
            residual=np.where(pred>0,np.minimum(1.,Y/np.maximum(1e-25,pred)),-1.)
        if best>bestval or age>=2 or rd==0:
            ties=np.flatnonzero(Y==best)
            if best>bestval:
                ref=int(rng.choice(ties))
            else:
                pick=rng.choice(ties,min(175,len(ties)),replace=False)
                if rd%4==0 and len(trusted):
                    sc=residual[good]*(.5+.5*(Y[good]/best)**.35)
                    cand=good[np.argsort(-sc)[:45]]
                    pick=rng.choice(cand,min(len(cand),24),replace=False)
                if anchors:
                    dist=np.min(np.count_nonzero(X[pick,None]!=X[np.array(anchors[-10:])],axis=2),axis=1)
                    ref=int(pick[np.argmax(dist+rng.random(len(pick)))])
                else:ref=int(pick[0])
            bestval=best;age=0;anchors.append(ref)
        batch=[];parents=[]
        def add(r,q):
            b=r.tobytes()
            if b in seen:return False
            seen.add(b);batch.append(r.copy());parents.append(q);return True
        if ex:exact_design(ex)
        if rd:
            wins={}
            for i in range(len(Y)-128,len(Y)):
                q=par[i]
                if Y[i]>Y[q]:
                    d=np.flatnonzero(X[i]!=X[q])
                    if 0<len(d)<=6:wins.setdefault(q,[]).append((i,d))
            for q,it in sorted(wins.items(),key=lambda item:-Y[item[0]])[:4]:
                if len(it)<2:continue
                for _ in range(min(13,len(it)*3)):
                    if len(batch)>=128:break
                    row=X[q].copy()
                    for j in rng.choice(len(it),int(rng.integers(2,len(it)+1)),replace=False):
                        i,d=it[j];row[d]=X[i,d]
                    if np.all(edge[row[:-1],row[1:]]):add(row,q)
        def singles(q,goal):
            if len(batch)>=goal:return
            row=X[q]
            a=site.copy()
            a[1:]&=edge[row[:-1],:]
            a[:-1]&=edge[:,row[1:]].T
            a[np.arange(l),row]=0
            opt=np.argwhere(a)
            if not len(opt):return
            noise=rng.random(a.shape)
            if q in scans:
                for i in scans[q]:
                    j=one[i];noise[j,X[i,j]]=-10
            v=noise[opt[:,0],opt[:,1]]+(opt[:,1]==np.where(a,noise,-12).argmax(axis=1)[opt[:,0]])*2
            for j,z in opt[np.argsort(-v)]:
                r=row.copy();r[j]=z;add(r,q)
                if len(batch)>=goal:break
        goal=(90 if rd<2 else max(l+1,50) if age==0 else 39)
        singles(ref,goal)
        if len(batch)<goal-5:singles(int(rng.choice(elites[:32])),goal)
        sc=np.maximum(0,residual[good])*(.7+.3*(Y[good]/max(best,1e-25))**.45)
        rel=good[np.argsort(-(sc+sc*rng.random(len(sc))*.09))[:100]]
        dq={}
        def sites_for(q,cond):
            key=(q,cond)
            if key not in dq:dq[key]=np.array(list(drops(q,residual if cond else Y)),int)
            return dq[key]
        def propose(sz):
            rows=np.empty((sz,l),np.uint8)
            prot=np.zeros_like(rows)
            nm=max(1,len(models))
            ms=np.full((sz,nm,4),65535,np.uint16)
            strength=rng.uniform(.35,3.2,sz).astype(np.float32)
            pp=[]
            for h in range(sz):
                v=rng.random()
                if v<.34:q=ref
                elif v<.48 and anchors:q=int(rng.choice(anchors[-12:]))
                elif v<.71 and len(trusted):q=int(rng.choice(rel[:int(rng.integers(1,len(rel)+1))]))
                elif v>.95:q=int(rng.integers(min(len(Y),128)))
                else:q=int(rng.choice(elites[:int(rng.integers(1,len(elites)+1))]))
                use=len(models)>0 and rng.random()<.91
                s=sites_for(q,bool(use))
                if len(s) and rng.random()<(.82 if use else .93):
                    protected=s[rng.random(len(s))<rng.uniform(.64,1.16)]
                else:protected=np.empty(0,int)
                row=X[q].copy()
                v=rng.random()
                a,b=sorted(rng.integers(l+1,size=2))
                if v<.22:row[a:b]=X[int(rng.choice(elites)),a:b]
                elif v<.32 and b>a:row[a:b]=np.roll(row[a:b],int(rng.integers(1,l)))
                elif v<.41:row=np.roll(row,int(rng.integers(1,l)))
                if rng.random()<.78:
                    num=int(1+rng.exponential(2.8)) if rng.random()<.52 else int(rng.integers(2,l+1))
                    inds=rng.choice(l,min(l,num),replace=False)
                    if rng.random()<.6:row[inds]=X[int(rng.choice(good)),inds]
                    else:row[inds]=rng.integers(20,size=len(inds))
                if len(protected):
                    sh=0
                    if rng.random()<.17:
                        sh=int(rng.integers(-protected.min(),l-protected.max()))
                    jj=protected+sh
                    valid=site[jj,X[q,protected]].astype(bool)
                    jj=jj[valid]
                    row[jj]=X[q,protected[valid]]
                    prot[h,jj]=1
                if use:
                    t=0
                    for j in rng.permutation(len(models)):
                        if rng.random()<(.045 if conf[j]>.55 else .16):continue
                        if rng.random()<(.32 if conf[j]>.55 else .72):
                            cand,p=alternatives[j]
                            ms[h,t]=cand[rng.choice(len(cand),p=p)]
                        else:ms[h,t]=models[j]
                        t+=1
                if rng.random()<.2:strength[h]*=.17
                rows[h]=row;pp.append(q)
            lib.build(sz,l,_ptr(rows),_ptr(ms),nm,_ptr(edge),_ptr(site),_ptr(strength),_ptr(prot))
            for r,q in zip(rows,pp):
                add(r,q)
                if len(batch)>=128:break
        for _ in range(5):
            if len(batch)>=128:break
            propose(136-len(batch))
        while len(batch)<128:
            r=X[ref].copy();j=rng.choice(l,3,replace=False);r[j]=rng.integers(20,size=3);add(r,ref)
        B=np.array(batch,np.uint8)
        yy=np.asarray(evaluate(B.tolist()),float).reshape(-1)
        dif=B!=X[parents]
        oo=np.where(dif.sum(axis=1)==1,dif.argmax(axis=1),-1)
        for i,q in enumerate(parents):
            if oo[i]>=0 and yy[i]>=0:scans.setdefault(q,[]).append(len(Y)+i)
        X=np.concatenate([X,B]);Y=np.r_[Y,yy];par=np.r_[par,np.array(parents,int)]
        one=np.r_[one,oo];age+=1
