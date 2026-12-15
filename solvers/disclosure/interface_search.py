import os
for _k in ("OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_k]="1"

import numpy as np
import time
import ctypes
import tempfile
import subprocess
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve,solve_triangular

_src=r'''
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
typedef uint64_t U;
typedef unsigned __int128 B;

/* shifted inverted indices, laid out for scanning data points */
void response(unsigned char *x,int n,unsigned char *m,int h,unsigned char *out){
 B *ix=malloc((size_t)128*20*n*sizeof(B));
 if(!ix)return;
 for(int i=0;i<n;i++){
  B f[20]={0};
  for(int k=0;k<128;k++)f[x[i*128+k]]|=((B)1<<k);
  for(int j=0;j<128;j++)for(int a=0;a<20;a++)ix[(20*j+a)*n+i]=f[a]>>j;
 }
 for(int j=0;j<h;j++,m+=7){
  B mask=(~(B)0)>>m[2];
  B *a=ix+m[3]*n,*b=ix+(m[0]*20+m[4])*n,*c=ix+(m[1]*20+m[5])*n,*d=ix+(m[2]*20+m[6])*n;
  for(int i=0;i<n;i++){
   B A=a[i],B1=b[i],C=c[i],D=d[i];
   B r=A&B1,s=C&D,t=A|B1,u=C|D;
   *out++=(unsigned char)((r&s)?4:(((r&u)|(s&t))&mask)?3:((r|s|(t&u))&mask)?2:((t|u)&mask)?1:0);
  }
 }
 free(ix);
}
void rankm(unsigned char*m,int h,int n,float*tbl,float*out){
 for(int j=0;j<h;j++){
  float s=0;
  for(int i=0;i<n;i++)s+=tbl[5*i+*m++];
  out[j]=s;
 }
}
void hashes(unsigned char*m,int h,int n,U*tbl,U*out){
 for(int j=0;j<h;j++){
  U s=0;
  for(int i=0;i<n;i++)s+=tbl[5*i+*m++];
  out[j]=s;
 }
}
typedef struct {float w,a,b;} V;
void mine(unsigned char*x,int n,float*wt,float*y,float*z,int *codes,float *sco){
 int nb=(n+7)/8;
 V lut[16][256];
 for(int i=0;i<nb;i++)for(int j=0;j<256;j++){
  V t={0};
  for(int k=0;k<8;k++)if((j>>k&1) && i*8+k<n){int r=i*8+k;t.w+=wt[r];t.a+=wt[r]*y[r];t.b+=wt[r]*z[r];}
  lut[i][j]=t;
 }
 float W=0; for(int i=0;i<n;i++)W+=wt[i];
 U bits[8000][2];
 int ids[8000];
 for(int e=2;e<128;e++)for(int d=1;d<e;d++){
  memset(bits,0,sizeof(bits));int num=0;
  for(int i=0;i<n;i++){
   unsigned char *p=x+128*i;
   U v=(U)1<<(i%64);
   for(int k=0;k<128-e;k++){
    int a=p[k]*400+p[k+d]*20+p[k+e];
    if(!(bits[a][0]|bits[a][1]))ids[num++]=a;
    bits[a][i/64]|=v;
   }
  }
  float best=-1,b2=-1;int k1=0,k2=0;
  for(int j=0;j<num;j++){
   int a=ids[j];U lo=bits[a][0],hi=bits[a][1];
   if(!(lo&&(lo-1)) && !hi)continue;
   if(__builtin_popcountll(lo)+__builtin_popcountll(hi)<2)continue;
   V t={0};
   for(int b=0;b<nb;b++){
    int u=((b<8?lo:hi)>>(8*(b%8)))&255;
    V v=lut[b][u];t.w+=v.w;t.a+=v.a;t.b+=v.b;
   }
   float v=fmaxf(t.a,t.b);
   v=v>0?v*v/(.9f+t.w*(1-t.w/W)):0;
   if(v>best){b2=best;k2=k1;best=v;k1=a;}
   else if(v>b2){b2=v;k2=a;}
  }
  *codes++=k1;*codes++=k2;*sco++=best;*sco++=b2;
 }
}
void gates(unsigned char*x,int n,int l,int*t,double*w,int h,double*out){
 for(int i=0;i<n;i++,x+=l,out+=l)for(int j=0;j<h;j++){
 int *r=t+6*j, st=r[0],en=r[1],d=r[2],e=r[3],v=r[4],lim=r[5];
 int loc[128],cnt=0;
 if(e){int a=v/400,b=v/20%20,c=v%20;
 for(int k=st;k<en;k++)if(x[k]==a&&x[k+d]==b&&x[k+e]==c)loc[cnt++]=k;}
 else if(d){int a=v/20,b=v%20;
 for(int k=st;k<en;k++)if(x[k]==a&&x[k+d]==b)loc[cnt++]=k;}
 else{for(int k=st;k<en;k++)if(x[k]==v)loc[cnt++]=k;}
 if(cnt>=lim){double val=w[j]/(cnt*(1+(d!=0)+(e!=0)));
 for(int k=0;k<cnt;k++){int b=loc[k];out[b]+=val;if(d)out[b+d]+=val;if(e)out[b+e]+=val;}}
 }
}
'''
def _load():
    try:
        d=tempfile.mkdtemp(dir="/tmp")
        with open(d+"/z.c","w") as f:f.write(_src)
        subprocess.run(["cc","-O3","-std=gnu11","-fPIC","-shared",d+"/z.c","-o",d+"/z.so","-lm"],check=True,timeout=6,stderr=subprocess.DEVNULL)
        c=ctypes.CDLL(d+"/z.so")
        p,i=ctypes.c_void_p,ctypes.c_int
        c.response.argtypes=[p,i,p,i,p]
        c.rankm.argtypes=[p,i,i,p,p]
        c.hashes.argtypes=[p,i,i,p,p]
        c.mine.argtypes=[p,i,p,p,p,p,p]
        c.gates.argtypes=[p,i,i,p,p,i,p]
        return c
    except Exception:return None

def _pointer(a):return a.ctypes.data
def _resp(lib,x,m):
    x=np.ascontiguousarray(x,np.uint8)
    m=np.ascontiguousarray(m,np.uint8)
    out=np.empty((len(m),len(x)),np.uint8)
    # limit working set for large proposal pools
    if len(x)>192:
        return np.concatenate([_resp(lib,x[i:i+192],m) for i in range(0,len(x),192)],axis=1)
    lib.response(_pointer(x),len(x),_pointer(m),len(m),_pointer(out))
    return out

def _rank(lib,m,tbl):
    tbl=np.ascontiguousarray(tbl,np.float32)
    out=np.empty(len(m),np.float32)
    lib.rankm(_pointer(m),len(m),m.shape[1],_pointer(tbl),_pointer(out))
    return out

def _weights(x):
    w=np.ones(len(x))
    for i in range(1,len(x)):
        d=(x[:i]!=x[i]).sum(1).min()
        w[i]=np.clip(.23+d/86,.24,1.)
    return w

def _mine(lib,x,wt,y,z,rng):
    n=len(x)
    w=np.asarray(wt,np.float32)
    def std(a):
        a=a-np.average(a,weights=w)
        return np.ascontiguousarray(a/max(.025,np.average(a**2,weights=w)**.5),np.float32)
    y,z=std(y),std(z)
    ed=np.array([(e,d) for e in range(2,128) for d in range(1,e)],np.int32).repeat(2,axis=0)
    code=np.empty(len(ed),np.int32)
    s=np.empty(len(ed),np.float32)
    lib.mine(x.ctypes.data,n,w.ctypes.data,y.ctypes.data,z.ctypes.data,code.ctypes.data,s.ctypes.data)
    # Sample several span scales. Compensate for the numerous long-offset tests.
    score=s-.65*np.log(1+ed[:,0])
    score+=rng.gumbel(size=len(s))*rng.uniform(.28,1.)
    idx=[]
    for hi,k in [(10,8),(32,14),(72,16),(128,68)]:
        ix=np.flatnonzero(ed[:,0]<hi)
        idx.extend(ix[np.argpartition(score[ix],-k)[-k:]])
    ids=np.unique(idx)
    ids=ids[np.argsort(-score[ids])]
    return np.column_stack((ed[ids,1],ed[ids,0],code[ids]))

def _factor(y):
    if not 0<y<=1:return None
    for c in range(12):
        r=round(-np.log2(y/.75**c))
        if 0<=r<=23 and abs(.75**c*.5**r/y-1)<1e-7:return c,r
    return None

def _completions(tri):
    rows=[]
    for d,e,code in tri:
        t=np.arange(e-127,128)
        t=t[(t!=0)&(t!=d)&(t!=e)]
        pos=np.column_stack((t*0,t*0+d,t*0+e,t))
        ords=pos.argsort(1)
        sy=np.zeros((len(pos),20,4),np.uint8)
        sy[:,:,:3]=[code//400,code//20%20,code%20]
        sy[:,:,3]=np.arange(20)
        sy=np.take_along_axis(sy,ords[:,None,:],axis=2)
        pos=np.take_along_axis(pos,ords,axis=1)
        mat=np.empty((len(t),20,7),np.uint8)
        mat[:,:,:3]=(pos[:,1:]-pos[:,:1])[:,None,:]
        mat[:,:,3:]=sy
        rows.append(mat.reshape(-1,7))
    return np.concatenate(rows)
def _uniform():
    ids=np.arange(160000)
    t=np.empty((len(ids),7),np.uint8)
    t[:,:3]=[1,2,3]
    t[:,3:]=ids[:,None]//np.array([8000,400,20,1])%20
    return t

class _Hunter:
    def __init__(self,lib,rng,easy):
        self.lib,self.rng,self.easy=lib,rng,easy
        self.arc=None
        self.mots=None
        self.el=None
        self.k=None
        self.prev=None
        self.uniform=_uniform()
        self.ts=None
        self.quality=0
        self.n=0
        self.fits=0
    def belief(self,x,y,cc,rr,w):
        # Integrate different available alignment widths using alternative
        # single-word categorical distributions.
        best=-np.inf
        Kmax=7
        for p1,p3 in [(.012,.058),(.14,.036),(.44,.014),(.64,.04)]:
            dp=np.zeros((8,10,20))
            dp[0,0,0]=1
            for k in range(1,8):
                dp[k]=dp[k-1]*.0012
                dp[k,1:]+=dp[k-1,:-1]*p3
                dp[k,:,1:]+=dp[k-1,:,:-1]*(1-p1-p3-.0012)
                dp[k,:,2:]+=dp[k-1,:,:-2]*p1
            if cc.max()>=10 or rr.max()>=20:continue
            for K in range(1,Kmax+1):
                p=dp[K,cc,rr]
                if not p.min()>0:continue
                ix=min(12,len(x))
                loss=np.log(p[:ix]).dot(w[:ix])-1.3*abs(K-(2 if self.easy else 4))
                if loss>best:
                    best=loss
                    ret=K,dp
        return ret if best>-np.inf else (None,None)
    def fit(self,x,y,dt):
        lib,rng=self.lib,self.rng
        cr=[_factor(t) for t in y]
        if None in cr:return False
        cc,rr=np.array(cr).T
        w=_weights(x)
        K,dp=self.belief(x,y,cc,rr,w)
        if K is None:return False
        n=len(x)
        row=np.arange(n)
        def tab(k,c,r):
            res=np.full((n,5),-23.)
            for v,u,h in [(1,0,2),(2,0,1),(3,1,0),(4,0,0)]:
                a=c-u;b=r-h
                ok=(a>=0)&(a<10)&(b>=0)&(b<20)
                res[ok,v]=np.log(dp[k-1,a[ok],b[ok]]+1e-10)
            return res*w[:,None]
        target=cc+np.maximum(0,K-cc-rr)
        alt=np.log(y)
        if self.mots is not None and self.k==K and K>=2:
            prev=_resp(lib,x,self.mots)
            err=abs(np.log(np.maximum(1,prev)*.25)[self.el].sum(1)-alt).dot(w)
            s=self.el[np.argmin(err)]
            part=rng.choice(s,size=K-1,replace=False)
            u=prev[part]
            rc=cc-(u==3).sum(0)
            rb=rr-((u==2)+2*(u==1)).sum(0)
            alt=rc+np.maximum(0,1-rc-rb)+.15*(np.log(y)-np.log(np.maximum(1,u)*.25).sum(0))
        tri=_mine(lib,x,w,target+.07*np.log(y),alt,rng)
        self.ts=tri
        if dt<1.1:tri=tri[:32]
        elif n>60:tri=tri[:70]
        m=_completions(tri)
        if self.arc is not None:m=np.concatenate((self.arc,m))
        if self.fits<=2:m=np.concatenate((m,self.uniform))
        self.fits+=1
        vals=_resp(lib,x,m)
        ranks=_rank(lib,vals,tab(K,cc,rr))
        # Save hypotheses supporting different explanations. A residual
        # conditional search can rescue complementary low marginal fits.
        def top(sc,k):
            if k>=len(sc):return np.arange(len(sc))
            return np.argpartition(sc,-k)[-k:]
        ids=top(ranks+1.15*rng.gumbel(size=len(m)),7500)
        extra=[]
        if K>=2:
            for _ in range(3):
                j=ids[np.argmax(ranks[ids]+rng.gumbel(size=len(ids))*rng.uniform(.9,2.4))]
                u=vals[j]
                rank=_rank(lib,vals,tab(K-1,cc-(u==3),rr-(u==2)-2*(u==1)))
                extra.append(top(rank+rng.gumbel(size=len(m)),1300))
        exact=[]
        if K==2:
            a,b=rng.integers(0,2**61,size=(2,n),dtype=np.uint64)
            tbl=np.ascontiguousarray(np.stack([a^b,2*b,b,a,0*a],axis=-1))
            sig=np.empty(len(m),np.uint64)
            lib.hashes(vals.ctypes.data,len(m),n,tbl.ctypes.data,sig.ctypes.data)
            targethash=(a*cc.astype(np.uint64)+b*rr.astype(np.uint64)).sum(dtype=np.uint64)
            order=sig.argsort();sr=sig[order]
            v=targethash-sig
            ix=np.minimum(len(m)-1,np.searchsorted(sr,v))
            matches=np.flatnonzero(sr[ix]==v)
            if len(matches):
                match=rng.choice(matches,size=min(180,len(matches)),replace=False)
                jj=order[rng.integers(ix[match],np.searchsorted(sr,v[match],"right"))]
                exact=np.stack([match,jj],axis=1)
                extra.append(exact.ravel())
        if self.mots is not None and self.arc is not None:extra.append(np.arange(min(len(self.mots),len(self.arc))))
        ids=np.unique(np.concatenate([ids]+extra))
        M,V,sc=m[ids],np.ascontiguousarray(vals[ids]),ranks[ids]
        paths=[]
        err=[]
        if len(exact):
            for a in np.searchsorted(ids,exact):
                paths.append(a);err.append(0.)
        for _ in range(48 if len(exact)==0 else 8):
            c,r=cc.copy(),rr.copy()
            picked=[]
            for k in range(K,0,-1):
                rank=sc if k==K else _rank(lib,V,tab(k,c,r))
                j=np.argmax(rank+rng.gumbel(size=len(rank))*rng.uniform(.5,1.7))
                picked.append(j)
                u=V[j];c-=u==3;r-=(u==2)+2*(u==1)
            err.append(np.sum(w*(abs(c)+abs(r))))
            paths.append(picked)
        paths=np.array(paths)
        err=np.asarray(err)
        # Include prior explanations if they extrapolated successfully.
        if self.mots is not None and K==self.k:
            old=np.searchsorted(ids,self.el)
            u=V[old]
            loss=abs(cc-(u==3).sum(1))+abs(rr-((u==2)+2*(u==1)).sum(1))
            paths=np.concatenate((paths,old))
            err=np.r_[err,loss@w]
        use=top(-err*2+rng.gumbel(size=len(err)),52)
        path=paths[use]
        best=err.min()
        self.quality=float(np.clip(np.exp(-4*best/w.sum()),0.,1.))
        imp,ip=np.unique(path,return_inverse=True)
        self.el=ip.reshape(path.shape)
        self.mots=np.ascontiguousarray(M[imp])
        self.arc=np.concatenate((self.mots,M[top(sc+rng.gumbel(size=len(sc)),7000)]))
        self.k=K
        self.n=n
        return True

    def dist(self,x,yy):
        if self.el is None:return None
        m=_resp(self.lib,x,self.mots)
        v=np.log(np.maximum(1,m)*.25)[self.el].sum(1)
        loss=(np.minimum(1.3,abs(v-np.log(yy)))*_weights(x)).sum(1)
        p=np.exp(-np.minimum(80,7*(loss-loss.min())))
        ix=self.rng.choice(len(self.el),size=min(24,len(p)),p=p/p.sum())
        paths=self.el[ix]
        ids,ip=np.unique(paths,return_inverse=True)
        return self.mots[ids],ip.reshape(paths.shape),self.quality*np.exp(-loss.min()/max(2,len(x)*.13))

def _counts(a):
    n=len(a)
    off=np.arange(n,dtype=np.int32)[:,None]
    u=np.bincount((off*20+a).ravel(),minlength=n*20).reshape(n,20)
    blocks=[u]
    for gaps in ((1,),(2,3),(4,5,6,7)):
        s=0
        for d in gaps:
            v=a[:,:-d].astype(np.int32)*20+a[:,d:]
            s=s+np.bincount((off*400+v).ravel(),minlength=n*400).reshape(n,400)
        blocks.append(s)
    return u,np.concatenate(blocks,axis=1)

def _rules(pool):
    n,l=pool.shape
    cols=np.ascontiguousarray(pool.T,dtype=np.int32)
    f=np.array([np.bincount(z,minlength=20) for z in cols])/n
    edges=[]
    for i in range(l-1):
        bj=np.arange(l-i-1,dtype=np.int32)[:,None]*400
        c=np.bincount((bj+cols[i]*20+cols[i+1:]).ravel(),minlength=len(bj)*400).reshape(-1,20,20)
        ex=f[i,:,None]*f[i+1:,None,:]*n
        obs=(c==0)&(ex>=1.3)
        p=np.exp(-ex)*(ex>=1.3)
        gap=(ex*(obs-p)).sum((1,2))
        dev=np.sqrt(((ex**2)*p).sum((1,2))+.1)
        big=(obs*ex).max((1,2))
        for t in np.flatnonzero((gap>4.8*dev+3)|(big>=15.5)):
            ban=obs[t] if gap[t]>4.8*dev[t]+3 else ((c[t]==0)&(ex[t]>=14))
            edges.append((max(gap[t]/n,big[t]/n),i,i+1+t,ban.ravel()))
    if not edges:return None
    edges.sort(key=lambda z:-z[0])
    if len(edges)>480:
        deg=np.zeros(l,int);out=[]
        for e in edges:
            if min(deg[e[1]],deg[e[2]])<6 or len(out)<120:
                deg[e[1]]+=1;deg[e[2]]+=1;out.append(e)
                if len(out)>=480:break
        edges=out
    return np.array([e[1] for e in edges]),np.array([e[2] for e in edges]),np.array([e[3] for e in edges])

def _design(x,size):
    n,l=x.shape
    p=(x+size*np.arange(l,dtype=np.int32)).astype(np.int32)
    ind=np.arange(0,(n+1)*l,l,dtype=np.int32)
    return p,sparse.csr_matrix((np.ones(n*l),p.ravel(),ind),shape=(n,size*l))

def _library(x,tri):
    n,l=x.shape
    pre=np.zeros((n,l+1,20),np.int16)
    np.cumsum(x[:,:,None]==np.arange(20),axis=1,out=pre[:,1:])
    blocks=[];meta=[]
    def append(cnt,i,j,d,e,lim):
        hit=cnt>=lim
        num=hit.sum(0)
        idx=np.flatnonzero((num>=2)&(num<=n-2))
        if len(idx):
            blocks.append(hit[:,idx])
            m=np.empty((len(idx),6),np.int32);m[:]=[i,j,d,e,0,lim];m[:,4]=idx
            meta.append(m)
    for w in (1,2,4,8,16,32,64,128):
        for i in range(0,l-w+1,max(1,w//2) if w>=4 else w):
            cnt=pre[:,i+w]-pre[:,i]
            for lim in ([1] if w<=4 else [1,2] if w<=16 else [1,2,3,4] if w<128 else [1,2,3,4,5,6,7,8,10,12]):
                append(cnt,i,i+w,0,0,lim)
    off=np.arange(n,dtype=np.int32)[:,None]
    ds=[1,2,3,4,5,6,7,8,9,10,12,14,16,20,24,32]
    for d,e in [(d,0) for d in ds]+[(1,2),(1,3),(2,3)]:
        end=l-max(d,e);sz=400
        val=x[:,:end].astype(np.int32)*20+x[:,d:d+end]
        if e:val=val*20+x[:,e:];sz=8000
        val+=sz*off
        windows=[(0,end)]
        if d<=3 and not e:windows += [(i,min(i+32,end)) for i in range(0,l-31,16)]
        for i,j in windows:
            cnt=np.bincount(val[:,i:j].ravel(),minlength=sz*n).reshape(n,sz)
            append(cnt,i,j,d,e,1)
            if not e and i==0 and j==end:append(cnt,i,j,d,e,2)
    if tri is not None:
        for d,e,v in tri:
            end=l-e
            hit=((x[:,:end]==v//400)&(x[:,d:d+end]==v//20%20)&(x[:,e:]==v%20)).any(1)
            if 1<hit.sum()<n-1:
                blocks.append(hit[:,None])
                meta.append(np.array([[0,end,d,e,v,1]],np.int32))
    if not blocks:return None,None
    return np.concatenate(blocks,axis=1).astype(np.float32),np.concatenate(meta)

def _channels(y):
    out=[]
    for v in y:
        z=v
        odd=None
        for k in range(33):
            j=round(z)
            if j>=1 and abs(z-j)<1e-8:
                odd=j;break
            z*=2
        if odd is None:return None
        den=k
        while odd%2==0:odd//=2;den-=1
        c=h=0
        while odd%3==0:odd//=3;c+=1
        while odd%5==0:odd//=5;h+=1
        if odd>31:return None
        r=den-2*c-2*h
        out.append([-r*np.log(1.5),-(r+c)*np.log(4/3),np.log(odd)+h*np.log(1.25)])
    return np.array(out).T

def _gatefit(x,y,q,K,noise,rng,tri):
    n=len(x)
    raw,meta=_library(x,tri)
    if raw is None:return None
    K=K+1.5
    K.flat[::n+1]+=max(.03,noise)
    L=np.linalg.cholesky(K).astype(np.float32)
    def wh(a):return solve_triangular(L,np.asfortranarray(a,np.float32),lower=True,check_finite=False)
    raw-=raw.mean(0)
    F=wh(raw)
    norms=np.sqrt((F*F).sum(0)).clip(.01)
    F=np.ascontiguousarray(F/norms)
    T=wh(y-y.mean())
    Q=[wh(v-v.mean()) for v in q if v.std()>1e-6] if q is not None else []
    if not Q:Q=[T]
    bet=np.zeros(len(norms));dual=np.zeros(n)
    for Y,frac,reps in [(T,.48,4)]+[(v,.52,3) for v in Q]:
        marg=abs(Y@F);size=min(2600,len(marg))
        ix=np.argpartition(marg*(.6+.6*rng.random(len(marg))),-size)[-size:]
        H=np.ascontiguousarray(F[:,ix])
        for _ in range(reps):
            diag=np.ones(size,np.float32);R=np.eye(n,dtype=np.float32)
            v=Y.copy();sel=[];lam=rng.uniform(10,35)
            for k in range(min(14,max(3,n//5))):
                cor=v@H
                r2=np.minimum(.999,cor**2/(max(1e-8,float(Y@v))*(diag+1./lam)))
                gain=-n*np.log1p(-r2)-np.log1p(lam*diag)
                gain[sel]=-1e5
                j=int(np.argmax(gain+rng.gumbel(size=size)*rng.uniform(.8,1.9)))
                if gain[j]<(5.7 if k else 4.):break
                z=(R@H[:,j])/np.sqrt(diag[j]+1/lam)
                R-=np.outer(z,z);v=R@Y
                diag=np.maximum(.0001,diag-(z@H)**2)
                sel.append(j)
            if sel:
                ids=ix[sel]
                bet[ids]+=(frac/reps)*lam*(v@H[:,sel])/norms[ids]
            dual+=v*(frac/reps)
    explained=1.-np.sum((T-wh(raw@bet))**2)/max(1e-8,float(T@T))
    keep=np.flatnonzero(abs(bet)>.003)
    return (solve_triangular(L.T,dual,lower=False,check_finite=False),
            np.ascontiguousarray(meta[keep]),np.ascontiguousarray(bet[keep]),np.clip(.18+.77*explained,.12,.93))

def _model(x,y,components,center,bscale,posvar,pairvar,cache,rng,refit,tri):
    n,l=x.shape
    pos,A=_design(x,20)
    _,B=_design(x[:,:-1].astype(np.int32)*20+x[:,1:],400)
    BT=B.T.tocsr();AT=A.T.tocsr()
    _,bag=_counts(x);G=(bag-center)*bscale
    KG=np.einsum('ik,jk->ij',G,G,optimize=False)
    KB=(B@BT).toarray()/pairvar
    KA=(A@AT).toarray()/posvar
    mu=np.mean(y[:10]);s=max(.08,np.std(y[:16]),.55*np.std(y))
    yh=(y-mu)/s
    rhs=np.column_stack((np.ones(n),yh))
    def fit(K,noise):
        K=K.copy();K.flat[::n+1]+=noise
        cf=cho_factor(K,lower=True,check_finite=False)
        q,v=cho_solve(cf,rhs,check_finite=False).T
        mean=v.sum()/(q.sum()+.5);alpha=v-mean*q
        cost=((n+1)*np.log((yh.dot(alpha)+1)/(n+1))+2*np.log(np.diag(cf[0])).sum()+np.log(q.sum()+.5))
        return cost,alpha
    best=None
    for g in (.025,.4,.90):
        for noise in (.006,.1):
            a,b=(1-g)*.82,(1-g)*.18
            loss,v=fit(a*KA+b*KB+g*KG,noise)
            loss+=2*g
            if best is None or loss<best[0]:best=loss,a,b,g,noise,v
    _,a,b,g,noise,v=best
    w=np.ones(20*l);coef=w*0
    pair=np.zeros(400*(l-1));bagcoef=np.zeros(len(center))
    for step,frac in enumerate((.10,.21,.69)):
        if step:
            Aw=A.copy();Aw.data=w[pos].ravel()
            _,v=fit(a/posvar*(Aw@AT).toarray()+b*KB+g*KG,noise*.75)
        p=(a/posvar)*w*(AT@v)
        coef+=frac*p
        pair+=frac*b/pairvar*(BT@v)
        bagcoef+=frac*g*bscale*np.einsum('i,ij->j',v,G)
        if step!=2:
            amp=abs(p);typ=max(.013,np.mean(amp[pos]),.22*np.percentile(amp,95))
            w=.19+np.minimum(45.,(amp/typ)**1.5)
            w+=(.17*w.reshape(l,20).max(1)).repeat(20)
            w/=max(.5,np.mean(w[pos])**.65)
    def unpack(p,pc,gc):
        return (p.reshape(l,20)+gc[:20],pc.reshape(l-1,400)+gc[20:420],
                np.concatenate((np.tile(gc[420:820],(2,1)),np.tile(gc[820:],(4,1)))))
    c,d,e=unpack(coef,pair,bagcoef);gates=None
    if refit:
        out=_gatefit(x,yh,components/s if components is not None else None,a*KA+b*KB+g*KG,noise,rng,tri)
        if out is not None:
            v,t,weights,mix=out
            cc,dd,ee=unpack(a/posvar*(AT@v),b/pairvar*(BT@v),g*bscale*np.einsum('i,ij->j',v,G))
            cache[:]=[cc*s,dd*s,ee*s,t,weights*s,mix]
    if cache:
        cc,dd,ee,t,weights,mix=cache;mix*=rng.uniform(.8,1.04)
        c=c*(1-mix)+cc*(mix/s);d=d*(1-mix)+dd*(mix/s);e=e*(1-mix)+ee*(mix/s)
        gates=t,np.ascontiguousarray(weights*(mix/s))
    return c,d,e,gates,yh,s

def _local(z,c,d,e,gates,lib):
    ar=np.arange(128);p=c[ar,z];a=z.astype(np.int32)*20
    w=d[ar[:-1],a[:,:-1]+z[:,1:]]*.5
    p[:,:-1]+=w;p[:,1:]+=w
    for k in range(2,8):
        w=e[k-2,a[:,:-k]+z[:,k:]]*.5
        p[:,:-k]+=w;p[:,k:]+=w
    if gates and len(gates[0]):
        t,v=gates
        p=np.ascontiguousarray(p)
        lib.gates(z.ctypes.data,len(z),128,t.ctypes.data,v.ctypes.data,len(t),p.ctypes.data)
    return p

def _fix(mask,a,b,fixed,rng):
    for r in range(len(mask)):
        ch=a[r]!=b[r];parent=np.arange(128)
        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]];i=parent[i]
            return i
        for v in fixed:
            src=np.flatnonzero(ch&(a[r]==v));dst=np.flatnonzero(ch&(b[r]==v))
            if len(src)!=len(dst):continue
            u=src[np.argsort(mask[r,src]+rng.random(len(src))*.8)]
            w=dst[np.argsort(mask[r,dst]+rng.random(len(dst))*.8)]
            for i,j in zip(u,w):parent[root(i)]=root(j)
        roots=np.array([root(i) for i in range(128)])
        den=np.bincount(roots,minlength=128)
        num=np.bincount(roots,weights=mask[r],minlength=128)
        mask[r]=(rng.random(128)*den<num)[roots]

def _repair(rules,mask,a,b,rng):
    i,j,tab=rules;ix=np.arange(len(i))
    ij=tab[ix,b[:,i].astype(np.int32)*20+a[:,j]]
    ji=tab[ix,a[:,i].astype(np.int32)*20+b[:,j]]
    grow=rng.random(len(mask))<.28
    for _ in range(12):
        mi,mj=mask[:,i],mask[:,j]
        r1,k1=np.nonzero(ij&mi&~mj);r2,k2=np.nonzero(ji&mj&~mi)
        if not (len(k1)+len(k2)):break
        mask[r1,np.where(grow[r1],j[k1],i[k1])]=grow[r1]
        mask[r2,np.where(grow[r2],i[k2],j[k2])]=grow[r2]

def _plant(z,md,fr,rng,fixed):
    motifs,path,_=md
    n=len(z)
    protected=np.zeros(z.shape,bool)
    frlog=np.log(.009+fr)
    # Mix single proposed decompositions with multi-hypothesis pools.
    paths=path[rng.integers(len(path),size=n)]
    k=paths.shape[1]
    extra=path[rng.integers(len(path),size=n)]
    ids=np.column_stack((paths,extra))
    go=rng.random(n)
    for i in range(2*k):
        active=(go<1) if i<k else (go<.42)
        for mi in np.unique(ids[active,i]):
            ix=np.flatnonzero(active&(ids[:,i]==mi))
            m=motifs[mi];ofs=[0]+list(map(int,m[:3]))
            sy=m[3:]
            ar=np.arange(128-ofs[-1])
            val=rng.random((len(ix),len(ar)))*1.55
            for j in range(4):
                p=ar+ofs[j]
                eq=z[ix[:,None],p]==sy[j]
                val+=eq*rng.uniform(.9,2.3,(len(ix),1))+.13*frlog[p,sy[j]]
                val-=(fr[p,sy[j]]==0)*100+protected[ix[:,None],p]*(~eq)*36
            dest=val.argmax(1)
            use=val[np.arange(len(ix)),dest]>-15
            for j in range(4):
                p=dest+ofs[j]
                if len(fixed):
                    for t in np.flatnonzero(use&(z[ix,p]!=sy[j])):
                        old=z[ix[t],p[t]]
                        if old in fixed or sy[j] in fixed:
                            wh=np.flatnonzero((z[ix[t]]==sy[j])&(fr[:,old]>0)&~protected[ix[t]])
                            if len(wh):z[ix[t],rng.choice(wh)]=old
                            else:use[t]=False
                z[ix[use],p[use]]=sy[j];protected[ix[use],p[use]]=True
    return z

def _assemble(a,va,x,order,pool,local,fr,rng):
    m,l=a.shape;w=rng.choice([1,2,4,8,16,32],(m,1))
    tiles=(np.arange(l)+rng.integers(w))//w;ij=tiles+(l+1)*np.arange(m)[:,None]
    rate=rng.uniform(.12,1.,(m,1))
    if fr>.3:rate*=rng.uniform(.08,.7,(m,1))
    allow=np.take_along_axis(rng.random((m,l+1)),tiles,axis=1)<rate
    scale=rng.uniform(.02,.28,(m,1))*np.sqrt(w)
    best=np.take_along_axis(rng.gumbel(size=(m,l+1)),tiles,axis=1)*scale
    out=a.copy()
    for _ in range(4):
        b=x[order[(rng.random(m)**2.5*len(x)).astype(int)]].copy()
        ext=rng.random(m)<.48;b[ext]=pool[rng.integers(len(pool),size=ext.sum())]
        gain=local(b)-va
        val=np.bincount(ij.ravel(),weights=gain.ravel(),minlength=m*(l+1))[ij]
        val+=np.take_along_axis(rng.gumbel(size=(m,l+1)),tiles,axis=1)*scale
        win=allow&(val>best);out[win]=b[win];best=np.maximum(best,val)
    return out

def _edit(z,pool,c,d,va,gates,freq,rng):
    m,l=z.shape;ar=np.arange(l);zi=z.astype(np.int32)
    def field(b):
        bi=b.astype(np.int32);v=c[ar,b]
        v[:,:-1]+=d[ar[:-1],bi[:,:-1]*20+zi[:,1:]]
        v[:,1:]+=d[ar[:-1],zi[:,:-1]*20+bi[:,1:]]
        return v
    base=field(z);scale=np.exp(rng.uniform(-3.8,-1.,(m,1)))
    best=np.full((m,l),-np.inf);sub=z.copy()
    for k in range(5):
        b=pool[rng.integers(len(pool),size=m)]
        v=field(b)-base+rng.gumbel(size=(m,l))*scale
        v[b==z]=-100;take=v>best;sub[take]=b[take];best=np.maximum(best,v)
    best-=rng.uniform(0.,.9,(m,1))*va
    num=np.exp(rng.uniform(0.,4.,m)).astype(int)
    cut=np.sort(best,axis=1)[np.arange(m),-num]
    out=np.where(best>=cut[:,None],sub,z)
    if not gates or not len(gates[0]):return out
    tab,weight=gates
    pos=np.flatnonzero(weight>.009)
    if not len(pos):return out
    prob=weight[pos]**.85
    ids=rng.choice(pos,size=(2,m),p=prob/prob.sum())
    for rr in ids:
        for u in np.unique(rr):
            ix=np.flatnonzero(rr==u);i,j,g,h,code,thr=tab[u]
            offsets=[0]+([g] if g else [])+([h] if h else [])
            sy=[code//20**k%20 for k in reversed(range(len(offsets)))]
            ar1=np.arange(i,j);same=np.ones((len(ix),j-i),bool);valid=np.ones(j-i,bool)
            cost=rng.random((len(ix),j-i))*.9
            for off,v in zip(offsets,sy):
                a1=ar1+off;eq=out[ix[:,None],a1]==v
                same&=eq;valid&=freq[a1,v]>0
                cost+=(~eq)*(.5+.25*np.maximum(0.,va[ix[:,None],a1]))
                cost-=.08*np.log(.01+freq[a1,v])
            cost[:,~valid]=1000;cost[same]=1000
            need=(thr-same.sum(1)).clip(0,5)
            for k in range(need.max(initial=0)):
                wh=cost.argmin(1);active=(need>k)&(cost[np.arange(len(ix)),wh]<999)
                if not active.any():break
                for off,v in zip(offsets,sy):out[ix[active],wh[active]+i+off]=v
                cost[np.arange(len(ix)),wh]=1000
    return out

def solve(initial,sample,evaluate):
    t0=time.monotonic()
    lib=_load();rng=np.random.default_rng(881697)
    pool=np.ascontiguousarray(sample(2048),np.uint8)
    x=np.ascontiguousarray(initial["x"],np.uint8)
    ys=list(map(float,initial["y"]))
    ar=np.arange(128);pn=len(pool)
    rules=_rules(pool)
    freq=np.array([np.bincount(col,minlength=20) for col in pool.T])/pn
    counts,bags=_counts(pool)
    fixed=np.flatnonzero((counts.max(0)==counts.min(0))&(counts.min(0)>0))
    center=bags.mean(0);bv=bags.var(0);scale=np.empty(len(center))
    for u,v,f in [(0,20,.30),(20,420,.36),(420,820,.21),(820,1220,.13)]:
        scale[u:v]=np.sqrt(f/max(.01,bv[u:v].sum()))
    del bags
    eq=pool[:pn//2]==pool[pn//2:2*(pn//2)]
    pv=max(1.,128-eq.sum(1).mean());qv=max(1.,127-(eq[:,:-1]&eq[:,1:]).sum(1).mean())
    used={z.tobytes() for z in x}
    invalid=[];preset=initial.get("preset","")
    hunter=(_Hunter(lib,np.random.default_rng(91276),preset=="s128_easy")
            if lib and preset in ("s128_easy","s128_med") and all(_factor(t)!=None for t in ys) else None)
    cache=[];srng=np.random.default_rng(38519308)
    last=-1;nextfit=2;md=None;tri=None;nextmine=19
    for turn in range(100):
        elapsed=time.monotonic()-t0
        if elapsed>53.8:break
        n=len(x);yy=np.array(ys)
        offs=0
        if min(yy)<=0:
            pp=yy[yy>0];offs=(.6*min(pp) if len(pp) else 1.)-min(yy)
        y=np.log(yy+offs)
        if hunter and turn>=nextfit and n>hunter.n and elapsed<48:
            before=time.monotonic()
            ok=hunter.fit(x,yy,max(.4,(52-elapsed)/(1+(99-turn)/8)))
            if not ok:hunter=None;md=None
            else:
                tri=hunter.ts
                md=hunter.dist(x,yy)
            duration=time.monotonic()-before
            nextfit=turn+max(5,min(22,int(duration*(100-turn)/max(2,46-elapsed)*1.9)+4))
        elif hunter:
            md=hunter.dist(x,yy)
        elif lib and n>=nextmine and elapsed<43:
            alt=_channels(yy) if not offs else None
            alt=alt[0] if alt is not None else y
            tri=_mine(lib,x,_weights(x),y,alt,srng)
            nextmine=n+(14 if elapsed<26 else 22)
        elapsed=time.monotonic()-t0
        refit=lib and n>=14 and n-last>=(4 if elapsed<30 else 7) and elapsed<50
        comp=_channels(yy) if refit and not offs else None
        c,d,e,gates,yh,s=_model(x,y,comp,center,scale,pv,qv,cache,srng,refit,tri)
        if refit:last=n
        def local(z):return _local(z,c,d,e,gates,lib)
        vx=local(x);resid=yh-vx.sum(1);resid-=np.median(resid)
        fr=np.mean(invalid[-14:]) if invalid else 0.
        m=336 if not len(fixed) else 110
        if elapsed>28 and turn<70:m=max(72,m//2)
        if elapsed>43 and turn<80:m=max(64,m//2)
        order=np.argsort(-yy-rng.random(n)*1e-12,kind="stable")
        sizeA=rng.choice([2,5,10,30,n*2],size=m,p=[.08,.15,.20,.23,.34])
        ai=order[(rng.random(m)*np.maximum(1,n/sizeA)).astype(int)]
        tie=yy[ai]==yy.max()
        if tie.any():ai[tie]=rng.choice(np.flatnonzero(yy==yy.max()),tie.sum())
        bi=order[np.floor(rng.random(m)**2.1*n).astype(int)]
        a=x[ai];b=x[bi].copy()
        ext=rng.random(m)<(.49 if turn<55 else .58)
        b[ext]=pool[rng.integers(pn,size=ext.sum())]
        sizes=rng.choice([1,2,4,8,16,32,64],size=(m,1),p=[.19,.06,.07,.16,.21,.20,.11])
        cuts=(ar+rng.integers(sizes))//sizes
        raw=np.take_along_axis(rng.random((m,129)),cuts,axis=1)
        rate=.07+.86*rng.random((m,1))
        if fr>.28:rate*=np.exp(-rng.random((m,1))*4*fr)
        gap=local(b)-vx[ai];zz=rng.random(m)<.43
        if zz.any():
            ii=cuts[zz]+np.arange(zz.sum())[:,None]*129
            gap[zz]=np.bincount(ii.ravel(),weights=gap[zz].ravel(),minlength=zz.sum()*129)[ii]/(sizes[zz]**.38)
        guide=rng.choice([0.,.25,1.,3.,10.],size=(m,1),p=[.30,.14,.20,.22,.14])
        mask=raw<(rate+np.clip(guide*gap,-1.,1.))
        if len(fixed):_fix(mask,a,b,fixed,rng)
        if rules is not None:_repair(rules,mask,a,b,rng)
        cand=[np.where(mask,b,a)]
        if n>=14:
            h=m//3
            if not len(fixed):
                mos=_assemble(a[:h],vx[ai[:h]],x,order,pool,local,fr,rng)
                if rules is not None:
                    mask=mos!=a[:h];_repair(rules,mask,a[:h],mos,rng);mos=np.where(mask,mos,a[:h])
                cand.append(mos)
            cand.append(_edit(a[-h:],pool,c,d,vx[ai[-h:]],gates,freq,rng))
        pure=pool[rng.choice(pn,int(110+220*fr),replace=False)]
        if md is not None:
            num=min(m,144)
            seeds=a[:num].copy()
            seeds[:num//3]=pool[rng.integers(pn,size=num//3)]
            seeds[num//3:2*num//3]=cand[0][num//3:2*num//3]
            cand.append(_plant(seeds,md,freq,rng,fixed))
        cand=np.concatenate(cand)
        if rules is not None:
            ri,rj,tab=rules
            bad=tab[np.arange(len(ri)),cand[:,ri].astype(np.int32)*20+cand[:,rj]].any(1)
            cand=cand[~bad]
        if len(fixed):
            ok=np.ones(len(cand),bool)
            for v in fixed:ok&=(cand==v).sum(1)==counts[0,v]
            cand=cand[ok]
        z=np.concatenate((cand,pure))
        pred=local(z).sum(1)
        h=(z[:,None,:]!=x[None,:,:]).sum(2,dtype=np.int16)
        near=h.argmin(1);dist=h[np.arange(len(z)),near]
        pred+=.88*np.exp(-dist/(.24*pv))*resid[near]
        unc=np.sqrt(np.minimum(1.4,dist/pv))
        optimism=rng.choice([.1,.45,.95,1.55],p=[.25,.39,.26,.10])
        value=pred+optimism*unc
        if md is not None:
            mots,path,quality=md
            ms=np.log(np.maximum(1,_resp(lib,z,mots))*.25)[path].sum(1)
            tau=rng.uniform(.22,.64) if turn<64 else rng.uniform(.10,.55)
            pe=(1-tau)*ms.mean(0)+tau*ms.max(0)
            mw=np.clip(.24+quality*(.58 if n<25 else .72),.22,.93)
            if rng.random()<.12:mw*=.25
            value=(1-mw)*value+mw*(pe-pe.max())/s
            value+=(.2+.60*quality)*unc*rng.random()
        value+=rng.gumbel(size=len(z))*rng.uniform(.025,.105)
        if fr>.27:
            value[:len(cand)]-=min(2.,fr**2*3)*unc[:len(cand)];value[len(cand):]+=fr**2
        value[dist==0]=-np.inf;row=None
        for j in np.argsort(value)[::-1]:
            if not np.isfinite(value[j]):break
            if z[j].tobytes() not in used:row=z[j];break
        if row is None:
            for j in rng.permutation(pn):
                if pool[j].tobytes() not in used:row=pool[j];break
        if row is None:break
        used.add(row.tobytes())
        score=float(evaluate([row.tolist()])[0])
        invalid.append(not np.isfinite(score))
        if np.isfinite(score):
            x=np.concatenate((x,row[None]),axis=0);ys.append(score)
            if hunter and _factor(score) is None:hunter=None;md=None
            if hunter and score==1:return
