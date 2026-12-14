import os
import time
import ctypes
import tempfile
import subprocess
import itertools
import numpy as np

_src = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef uint64_t U;
typedef unsigned char B;
typedef struct{U x,y;} Bits;
static uint32_t state=23567112;
static inline double urand(void){
 state^=state<<13;state^=state>>17;state^=state<<5;
 return (state+.5)/4294967296.;
}
#define CSA(a,b,c,s,h) do{U w=(a)^(b);(s)=w^(c);(h)=((a)&(b))|(w&(c));}while(0)
static inline int eight(U a,U b,U c,U d,U e,U f,U g,U h,U v){
 U s,t,u,p,q,r;
 CSA(a,b,c,s,p);CSA(d,e,f,t,q);CSA(s,t,g,u,r);
 U lo=u^h,c4=u&h;
 CSA(p,q,r,s,t);
 U b1=s^c4,c6=s&c4,b2=t^c6,b3=t&c6;
 if(b3&v)return 8;
 int n=0;
 if(b2&v){n=4;v&=b2;}
 if(b1&v){n+=2;v&=b1;}
 return n+!!(lo&v);
}
void scan(int n,int r,int k,const B *pat,const B *rows,B *outs){
 #pragma omp parallel for num_threads(5) if(n*r>125000)
 for(int j=0;j<r;j++){
  Bits shift[64][20];const B* row=rows+j*128; B* out=outs+j*n;
  U lo[20]={0},hi[20]={0};
  for(int i=0;i<64;i++){lo[row[i]]|=(U)1<<i;hi[row[i+64]]|=(U)1<<i;}
  for(int i=0;i<64;i++)for(int a=0;a<20;a++){
   shift[i][a].x=(lo[a]>>i)|(i?(hi[a]<<(64-i)):0);
   shift[i][a].y=hi[a]>>i;
  }
  if(k==4)for(int i=0;i<n;i++){
   const B *m=pat+7*i;
   Bits a=shift[0][m[0]],b=shift[m[4]][m[1]],c=shift[m[5]][m[2]],d=shift[m[6]][m[3]];
   U v=~(U)0>>m[6],u=a.x&b.x,w=c.x&d.x,s=a.x|b.x,t=c.x|d.x;
   U A=(a.y&b.y)&v,W=c.y&d.y,S=(a.y|b.y)&v,T=c.y|d.y;
   if((u&w)|(A&W))out[i]=4;
   else if((u&t)|(w&s)|(A&T)|(W&S))out[i]=3;
   else if(u|w|(s&t)|A|(W&v)|(S&T))out[i]=2;
   else out[i]=!!(s|t|S|(T&v));
  }else for(int i=0;i<n;i++){
   const B *m=pat+15*i;
   Bits a=shift[0][m[0]],b=shift[m[8]][m[1]],c=shift[m[9]][m[2]],d=shift[m[10]][m[3]],
    e=shift[m[11]][m[4]],f=shift[m[12]][m[5]],g=shift[m[13]][m[6]],h=shift[m[14]][m[7]];
   int z=eight(a.x,b.x,c.x,d.x,e.x,f.x,g.x,h.x,~(U)0);
   int y=eight(a.y,b.y,c.y,d.y,e.y,f.y,g.y,h.y,~(U)0>>m[14]);out[i]=y>z?y:z;
  }
 }
}
void belief(int n,int r,int D,const B *data,const double *prior,const double *msg,
            double *w,double *hist){
 memcpy(w,prior,n*sizeof(double));
 for(int j=0;j<r;j++)for(int i=0;i<n;i++)w[i]+=msg[D*j+data[j*n+i]];
 double mx=-1e100;
 for(int i=0;i<n;i++)if(w[i]>mx)mx=w[i];
 for(int i=0;i<n;i++)w[i]=exp(w[i]-mx);
 memset(hist,0,D*r*sizeof(double));
 for(int j=0;j<r;j++)for(int i=0;i<n;i++)hist[D*j+data[j*n+i]]+=w[i];
}
void factor(int c,int r,int D,const B *comb,const int *ptr,const double *dist,double *like){
 memset(like,0,c*r*D*sizeof(double));
 for(int j=0;j<r;j++){
  if(ptr[j]==ptr[j+1]){
   for(int i=0;i<c;i++){
    double p=1.;
    for(int t=0;t<c;t++)if(t!=i)p*=1-dist[(t*r+j)*D];
    like[(i*r+j)*D]=1.;
    for(int a=1;a<D;a++)like[(i*r+j)*D+a]=1-p;
   }
   continue;
  }
  for(int h=ptr[j];h<ptr[j+1];h++){
   const B *a=comb+c*h;
   double p=1.,v[8];int z=0;
   for(int i=0;i<c;i++){v[i]=dist[(i*r+j)*D+a[i]];if(v[i])p*=v[i];else z++;}
   if(z<2)for(int i=0;i<c;i++){
    if(!z)like[(i*r+j)*D+a[i]]+=p/v[i];
    else if(v[i]==0)like[(i*r+j)*D+a[i]]+=p;
   }
  }
 }
}
void fill(int n,B *out,const B *fixed,const double *weight,const double *stretch,
          const B *edge){
 for(int i=0;i<n;i++,out+=128,fixed+=128,weight+=20){
  int next[129],last=-200;next[128]=400;
  for(int j=127;j>=0;j--)next[j]=fixed[j]<20?j:next[j+1];
  for(int j=0;j<128;j++){
   if(fixed[j]<20){out[j]=fixed[j];last=j;continue;}
   double s=0.,cs[20];int z=next[j],near=j-last<=z-j?last:z;
   for(int a=0;a<20;a++){
    int ok=(j==0||edge[out[j-1]*20+a])&&(z!=j+1||edge[a*20+fixed[z]]);
    double v=weight[a];
    if(near>=0&&near<128&&fixed[near]==a)v+=stretch[i]/(1.+.13*abs(near-j));
    s+=ok*v;cs[a]=s;
   }
   if(s==0)for(int a=0;a<20;a++){
    s+=(j==0||edge[out[j-1]*20+a])&&(z!=j+1||edge[a*20+fixed[z]]);cs[a]=s;
   }
   double q=urand()*s;int a=0;while(a<19&&q>=cs[a])a++;out[j]=a;
  }
 }
}
void walkdp(int n,const int* masks,const int* index,const double* freq,
            const double* tr,float* d){
 size_t stride=(size_t)n*20;
 for(int j=0;j<20;j++)d[(size_t)20*index[1<<j]+j]=freq[j];
 for(int h=1;h<8;h++){
  float *e=d+stride;
  for(int i=0;i<n;i++){
   int m=masks[i];
   if(__builtin_popcount((unsigned)m)>h)continue;
   double x[20]={0};
   for(int s=m;s;s&=s-1){
    int j=__builtin_ctz((unsigned)s);
    double p=d[20*i+j];
    for(int a=0;a<20;a++)x[a]+=p*tr[20*j+a];
   }
   for(int j=0;j<20;j++)e[20*index[m|(1<<j)]+j]+=x[j];
  }
  d=e;
 }
}
void banksample(int n,int r,const int*sets,const int*index,const double *tr,const float*d,B*w){
 size_t stride=(size_t)n*20;
 for(int i=0;i<r;i++){
  int m=sets[i],nxt=-1;
  for(int h=7;h>=0;h--){
   int sub=nxt<0?0:m&~(1<<nxt),ia=index[m],ib=index[sub];
   double cs[40],s=0.;
   for(int j=0;j<40;j++){
    int idx=j<20?ia:ib;
    if(idx>=0)s+=d[stride*h+20*idx+j%20]*(nxt<0?1.:tr[20*(j%20)+nxt]);
    cs[j]=s;
   }
   double u=urand()*s;int a=0;while(a<39&&cs[a]<=u)a++;
   if(a>=20)m=sub;
   w[8*i+h]=nxt=a%20;
  }
 }
}
void longrows(int n,B *out,const B *picks,const B *base,const B *edge,const double *par){
 for(int i=0;i<n;i++,out+=128,picks+=60,par+=6){
  B f[130];memset(f,255,130); B *fixed=f+1;
  double wt[20]={0};int nplant=(int)par[0];
  for(int t=0;t<4;t++){
   const B*m=picks+t*15;int sh[8]={0};
   for(int a=1;a<8;a++)sh[a]=m[7+a];
   for(int a=0;a<8;a++)wt[m[a]]+=.15+urand()*(nplant?1.:4.);
   if(t>=nplant)continue;
   double sum=0.;int chosen=-1;
   double ew[9];ew[0]=1.;for(int a=1;a<9;a++)ew[a]=ew[a-1]*par[1];
   for(int z=0;z<128-sh[7];z++){
    int hit=0,ok=1;
    for(int a=0;a<8;a++){
     int pos=z+sh[a],v=m[a];
     if((fixed[pos]<20 && fixed[pos]!=v) ||
        (fixed[pos-1]<20 && !edge[20*fixed[pos-1]+v]) ||
        (fixed[pos+1]<20 && !edge[20*v+fixed[pos+1]]) ||
        (a && sh[a-1]+1==sh[a] && !edge[20*m[a-1]+v])){ok=0;break;}
     hit+=base[pos]==v;
    }
    if(ok){
     sum+=ew[hit];
     if(urand()*sum<ew[hit])chosen=z;
    }
   }
   if(chosen>=0)for(int a=0;a<8;a++)fixed[chosen+sh[a]]=m[a];
  }
  if(!nplant && par[5]>.25)
   for(int a=0;a<20;a++)if(urand()<.5)wt[a]*=.018;
  int next[129],last=-400;next[128]=500;
  for(int j=127;j>=0;j--)next[j]=fixed[j]<20?j:next[j+1];
  for(int j=0;j<128;j++){
   if(fixed[j]<20){out[j]=fixed[j];last=j;continue;}
   int z=next[j],near=j-last<=z-j?last:z;
   double cs[20],s=0.;
   int keep=urand()<par[4],stay=urand()<par[3];
   for(int a=0;a<20;a++){
    double v=wt[a]+.001;
    if(near>=0&&near<128&&fixed[near]==a)v+=par[2]/(1.+.3*abs(j-near));
    if(keep&&a==base[j])v+=300000.;
    if(stay&&j&&out[j-1]==a)v+=2000.;
    s+=v*(j==0||edge[out[j-1]*20+a])*(z!=j+1||edge[a*20+fixed[z]]);
    cs[a]=s;
   }
   double q=urand()*s;int a=0;while(a<19&&q>=cs[a])a++;out[j]=a;
  }
 }
}
void nearby(int n,int ns,B*out,const B*pool,const B*base,const B*edge){
 for(int i=0;i<n;i++,out+=128){
  memcpy(out,base,128);B lock[128]={0};int target=4*urand();
  int rounds=1+(int)(16*urand()*urand());
  double ew[9]={1},factor=2+200*urand()*urand();
  for(int h=1;h<9;h++)ew[h]=ew[h-1]*factor;
  for(int t=0;t<rounds+4;t++){
   int g=t<4?t:(urand()<.8?target:(int)(4*urand()));
   if(t<4 && (g==target || urand()<.12))continue;
   const B*m=pool+15*(g*ns+(int)(ns*urand()));
   int sh[8]={0};for(int j=1;j<8;j++)sh[j]=m[7+j];
   int chosen=-1;double s=0.;
   for(int z=0;z+sh[7]<128;z++){
    int hit=0,ok=1;
    for(int j=0;j<8;j++){
     int p=z+sh[j],v=m[j];hit+=out[p]==v;
     if(t<4 || out[p]==v)continue;
     if(lock[p] || (p && (j==0||sh[j-1]!=sh[j]-1) && !edge[out[p-1]*20+v]) ||
       (p<127 && (j==7||sh[j+1]!=sh[j]+1) && !edge[v*20+out[p+1]])){ok=0;break;}
    }
    if(ok){double w=ew[hit];s+=w;if(urand()*s<w)chosen=z;}
   }
   if(chosen<0)continue;
   for(int j=0;j<8;j++){
    int p=chosen+sh[j];if(t>=4)out[p]=m[j];if(out[p]==m[j])lock[p]=1;
   }
  }
 }
}

/* Conditional-spacing proposal. Fix a word and a promising witness interval.
   A forward/backward calculation samples the INTERNAL indices jointly, using
   a random maximum gap and a tilt towards matching the conditioning row. */
void elastic(int n,int nr,B*pat,const B*x,const int*which,const B*allow){
 B* near=malloc((size_t)nr*128*20);
 if(!near)return;
 for(int r=0;r<nr;r++){
  const B*row=x+r*128;B*d=near+r*2560;
  for(int a=0;a<20;a++){
   int last=-100;
   for(int j=0;j<128;j++){if(row[j]==a)last=j;d[20*j+a]=j-last;}
   last=240;
   for(int j=127;j>=0;j--){if(row[j]==a)last=j;if(last-j<d[20*j+a])d[20*j+a]=last-j;}
  }
 }
 for(int i=0;i<n;i++,pat+=15){
  const B*row=x+128*which[i];const B*d=near+2560*which[i];
  int o[8]={0},mask=0;for(int j=0;j<8;j++){
   mask|=1<<pat[j];if(j)o[j]=pat[7+j];
  }
  int span=o[7],G=5+(int)(8*urand()*urand());
  int best=-10000,z=0;
  int step=1+(urand()<.7),jitter=(int)(urand()*step);
  for(int q=jitter;q+span<128;q+=step){
   int val=(int)(urand()*22);
   val+=9*(row[q]==pat[0])+9*(row[q+span]==pat[7]);
   for(int j=1;j<7;j++){
    int u=d[20*(q+o[j])+pat[j]];if(u<5)val+=7-u;
   }
   if(val>best){best=val;z=q;}
  }
  double f[8][32]={{0}};f[0][0]=1.;
  double match=7+240*urand()*urand(),stick=urand()<.5?.26:.91;
  for(int j=1;j<7;j++)for(int p=j;p<=span-(7-j);p++){
   double s=0.;for(int g=1;g<=p&&g<=G;g++)s+=f[j-1][p-g];
   f[j][p]=s*(row[z+p]==pat[j]?match:1.)*(abs(p-o[j])>2?stick:1.);
  }
  int a=span;
  for(int j=6;j>=1;j--){
   int lo=a-G>j?a-G:j;
   double s=0.;for(int p=lo;p<a;p++)s+=f[j][p];
   double v=urand()*s;int p=lo;
   for(;p+1<a;p++){v-=f[j][p];if(v<=0)break;}
   o[j]=pat[7+j]=a=p;
  }
  B word[8];int mask2=0;double rate=urand();
  for(int j=0;j<8;j++){
   int v=row[z+o[j]];
   word[j]=(mask&(1<<v))&&urand()<rate?v:pat[j];mask2|=1<<word[j];
  }
  if(allow[mask2])memcpy(pat,word,8);
 }
 free(near);
}

/* A local experimental design for high scores. Get a library of single
   witness completions and the positions already used by witnesses. Pack
   many alternative completions into the same test, penalising conflicts. */
void packed(int n,int ns,B*out,const B*pool,const B*base,const B*edge,const B*targets){
 int pos[4][1024],len[4][1024];B p[4][1024][8],v[4][1024][8];
 double risk[128]={0};
 for(int g=0;g<4;g++)for(int i=0;i<ns;i++){
  const B*m=pool+15*(g*ns+i);int sh[8]={0};
  for(int j=1;j<8;j++)sh[j]=m[7+j];
  int best=-1,z=0,ties=0;
  for(int a=0;a+sh[7]<128;a++){
   int s=0;for(int j=0;j<8;j++)s+=base[a+sh[j]]==m[j];
   if(s>best){ties=0;best=s;}
   if(s==best && urand()*++ties<1)z=a;
  }
  int h=0;
  pos[g][i]=z;
  for(int j=0;j<8;j++){
   if(base[z+sh[j]]==m[j])risk[z+sh[j]]+=1./ns;
   else{p[g][i][h]=z+sh[j];v[g][i][h++]=m[j];}
  }
  len[g][i]=h;
 }
 for(int i=0;i<n;i++,out+=128){
  int target=targets[i];memcpy(out,base,128);
  B locked[128]={0};
  int lim=2+(int)(34*urand()*urand()),num=0;
  double avoid=.4+4*urand(),side=urand();
  for(int q=0;q<100&&num<lim;q++){
   int g=urand()<.78?target:(int)(urand()*4),s=(int)(urand()*ns);
   int h=len[g][s];if(h==0||h>4)continue;
   double r=0.;int ok=1;
   for(int j=0;j<h;j++){
    int a=p[g][s][j],b=v[g][s][j];
    if(out[a]!=b){if(locked[a])ok=0;r+=risk[a];}
   }
   if(!ok||urand()*(1.+avoid*r*(1.+2*r))>1.)continue;
   B old[8];for(int j=0;j<h;j++){
    int a=p[g][s][j];old[j]=out[a];out[a]=v[g][s][j];
   }
   for(int j=0;j<h;j++){
    int a=p[g][s][j];if(a&&!edge[20*out[a-1]+out[a]])ok=0;
    if(a<127&&!edge[20*out[a]+out[a+1]])ok=0;
   }
   if(!ok){for(int j=0;j<h;j++)out[p[g][s][j]]=old[j];continue;}
   for(int j=0;j<h;j++){locked[p[g][s][j]]=1;num+=old[j]!=v[g][s][j];}
   if(urand()<.18*side)break;
  }
 }
}
"""

def _load():
    p=tempfile.mkdtemp(prefix='seq-',dir='/tmp')
    src=os.path.join(p,'main.c')
    so=os.path.join(p,'main.so')
    with open(src,'w') as f:
        f.write(_src)
    cmd=['cc','-O3','-shared','-fPIC','-std=c99',src,'-o',so,'-lm']
    if subprocess.run(cmd+['-fopenmp'],capture_output=True).returncode:
        subprocess.run(cmd,check=True,capture_output=True)
    lib=ctypes.CDLL(so)
    for name,ni,na in [('scan',3,3),('factor',3,4),('belief',3,5),('fill',1,5),
                       ('longrows',1,5),('nearby',2,4),('elastic',2,4),
                       ('packed',2,5),('walkdp',1,5),('banksample',2,5)]:
        fn=getattr(lib,name)
        fn.argtypes=[ctypes.c_int]*ni+[ctypes.c_void_p]*na
        fn.restype=None
    return lib

def solve(initial,sample,evaluate):
    start=time.monotonic()
    rng=np.random.default_rng(78237)
    rows=list(np.asarray(initial['x'],np.uint8))
    ys=list(np.asarray(initial['y'],float).ravel())
    preset=initial['preset'].split('_')[-1]
    c={'easy':2,'med':4,'hard':4,'xhard':8}[preset]
    k=8 if preset=='hard' else 4
    D=k+1
    pool=np.asarray(sample(1536),np.uint8)
    counts=np.bincount((pool[:,:-1].astype(int)*20+pool[:,1:]).ravel(),minlength=400).reshape(20,20)
    edge=np.ascontiguousarray((counts>0)|np.eye(20,dtype=bool),np.uint8)
    eb=edge.astype(bool)
    P=counts+.07
    P/=P.sum(1,keepdims=True)
    freq=counts.sum(0)+1.
    freq/=freq.sum()
    used=0
    def query(row):
        nonlocal used
        y=float(evaluate([row.tolist()])[0])
        used+=1
        rows.append(row.copy())
        ys.append(y)
        return y
    def fallback():
        base=rows[int(np.argmax(ys))].copy()
        best=max(ys)
        p0=min(.26,c*k*.46/128)
        p=np.full(128,p0)
        stagn=0
        alph=freq.copy()
        while used<100 and best<1 and time.monotonic()-start<56.5:
            u=rng.random(128)
            key=u if used%8==1 else u**(1/(.01+np.maximum(.01,p)**rng.uniform(-1.3,-.6)))
            order=np.argsort(-key)
            target=rng.uniform(.7,2.4)*(1 if stagn<18 else 1.25)
            size=min(105,max(4,np.searchsorted(np.cumsum(p[order]),target)+1))
            row=base.copy()
            donor=pool[rng.integers(len(pool))]
            wt=(alph+.014)**rng.uniform(.25,1.1)*rng.lognormal(0,.68,20)
            weights=rng.random((128,20))**(1/np.maximum(wt,1e-6))
            if rng.random()<.33:
                weights[np.arange(128),donor]+=1
            for j in sorted(order[:size]):
                good=np.ones(20,bool)
                if j:good&=eb[row[j-1]]
                if j<127:good&=eb[:,row[j+1]]
                row[j]=(weights[j]*good).argmax()
            mask0=row!=base
            if not mask0.any():continue
            y=query(row)
            if not np.isfinite(y):continue
            if y<best-1e-12:
                mass=p[mask0].sum()
                severity=min(2.4,np.log((best+1e-10)/(y+1e-10))*(k*.52)+.1)
                p[mask0]=np.minimum(.92,p[mask0]*(1+.85*severity/(mass+.28)))
            elif y>best+1e-12:
                base=row
                best=y
                p[mask0]=np.clip(.55*p[mask0]+1.1/(mask0.sum()+2),.016,.9)
                p[~mask0]=.95*p[~mask0]+.05*p0
                alph+=.025*np.bincount(row[mask0],minlength=20)/mask0.sum()
                alph/=alph.sum()
                stagn=-1
            else:
                p[mask0]=np.maximum(.003,p[mask0]*.48)
                if stagn>20 and rng.random()<.18:
                    base=row
                    p[mask0]=.75*p[mask0]+.25*p0
            stagn+=1
    try:
        lib=_load()
    except Exception:
        fallback()
        return
    def scan(p,x):
        x=np.ascontiguousarray(x,np.uint8).reshape(-1,128)
        h=np.empty((len(x),len(p)),np.uint8)
        lib.scan(len(p),len(x),k,p.ctypes.data,x.ctypes.data,h.ctypes.data)
        return h
    def norm(x):
        return x/x.sum()
    def args(*aaa):
        return [a.ctypes.data for a in aaa]
    bits=(1<<np.arange(20)).astype(np.int32)
    if k==4:
        words=np.indices((20,)*4,dtype=np.uint8).reshape(4,-1).T.copy()
        a,b,d,e=words.T
        wp=freq[a]*P[a,b]*P[b,d]*P[d,e]
        mask,inv=np.unique(np.bitwise_or.reduce(bits[words],axis=1),return_inverse=True)
        wmass=np.bincount(inv,weights=wp)
        wmass=.92*wmass+.08*np.bincount(inv)/len(words)
    else:
        allmask=np.arange(1<<20,dtype=np.int32)
        pop=np.array([i.bit_count() for i in range(1024)])
        mask=allmask[(allmask!=0)&(pop[allmask%1024]+pop[allmask>>10]<=8)]
        index=np.full(1<<20,-1,np.int32)
        index[mask]=np.arange(len(mask))
        dp=np.zeros((8,len(mask),20),np.float32)
        tr=P**.96
        tr/=tr.sum(1,keepdims=True)
        lib.walkdp(len(mask),*args(mask,index,freq,tr,dp))
        wmass=dp[-1].sum(1,dtype=float)
    allbits=(1<<20)-1
    alive=np.ones(len(mask),bool)
    negatives=[]
    groups=[]
    width=128-(128//c-2)
    cap=(41 if c==2 else 67 if c==4 else 71) if k==4 else 41
    def cover(exc):
        ids=np.where((bits&exc)==0)[0]
        if not len(ids):return None
        sub=eb[np.ix_(ids,ids)]
        if len(ids)>1 and not np.all(np.linalg.matrix_power(sub|np.eye(len(ids),dtype=bool),len(ids))):
            return None
        for _ in range(4):
            idx=int(rng.integers(len(ids)))
            age=rng.uniform(0,len(ids),len(ids))
            mat=rng.random((128,len(ids)))
            row=np.empty(128,np.uint8)
            j=0
            while j<128:
                age+=1
                idx=int(np.argmax((mat[j]+.0001)*(age+2)**.79*sub[idx]))
                age[idx]=0
                length=1 if k==4 else rng.integers(1,8)
                row[j:j+length]=ids[idx]
                j+=length
            if all(np.diff(np.r_[-1,np.flatnonzero(row==s),128]).max()<=width for s in ids):
                return row
        return None
    def remaining(gidx):
        opts=[]
        for neg in negatives:
            if len(gidx) and np.any((mask[gidx]&~neg)==0):continue
            idx=np.where(alive&((mask&~neg)==0))[0]
            if len(idx):opts.append((wmass[idx].sum(),neg,idx))
        return opts
    while len(groups)<c and used<cap and time.monotonic()-start<17:
        groups=[g[alive[g]] for g in groups]
        if any(not len(g) for g in groups):break
        gidx=np.concatenate(groups) if groups else np.empty(0,int)
        opts=remaining(gidx)
        if opts:
            _,up,idx=min(opts,key=lambda t:t[0])
            if c==2:lim=2 if not groups else 4
            elif c==4:lim=2 if len(groups)<3 else 7
            else:lim=3 if len(groups)<4 else 6 if len(groups)<7 else 30
            if k==8:lim=13 if len(groups)<2 else 32
            if len(idx)<=lim or (k==8 and wmass[idx].max()>.86*wmass[idx].sum()):
                groups.append(idx)
                continue
            target=.49
        else:
            up=allbits
            idx=np.where(alive)[0]
            if len(idx)==0:break
            target=1-.5**(1./(c-len(groups)))
        ids=np.where((bits&up)!=0)[0]
        mw=wmass[idx]
        uniform=.18 if k==4 else .026
        mw=(1-uniform)*mw/mw.sum()+uniform/len(mw)
        mm=mask[idx]
        if len(idx)>7000:
            take0=rng.choice(len(idx),size=5600,p=mw)
            mm=mm[take0]
            mw=np.ones(len(mm))/len(mm)
        cand=[]
        for _ in range(35 if k==4 else 50):
            perm=rng.permutation(ids)
            pre=np.bitwise_or.accumulate(bits[perm])
            last=len(pre)-1
            if len(gidx):
                bad=np.any((mask[gidx,None]&~pre[None,:])==0,axis=0)
                if bad.any():last=int(bad.argmax())-1
            if last<0:continue
            l,h=0,last
            while l<h:
                m=(l+h)//2
                if mw[(mm&~pre[m])==0].sum()>=target:h=m
                else:l=m+1
            for z in {l,max(0,l-1)}:
                pr=mw[(mm&~pre[z])==0].sum()
                if 0<pr<1-1e-10 and int(pre[z]) not in negatives:
                    cand.append((abs(pr-target)+rng.uniform(0,.055),int(pre[z])))
        row=None
        for _,exc in sorted(set(cand))[:48]:
            row=cover(exc)
            if row is not None:break
        if row is None:break
        y=query(row)
        if y==0:negatives.append(exc)
        elif y>0:alive&=(mask&~exc)!=0

    groups=[g[alive[g]] for g in groups if np.any(alive[g])]
    while len(groups)<c:
        gidx=np.concatenate(groups) if groups else np.empty(0,int)
        opts=remaining(gidx)
        if not opts:break
        groups.append(min(opts,key=lambda t:t[0])[2])
    while len(groups)<c:groups.append(np.flatnonzero(alive))
    if any(not len(g) for g in groups):
        fallback()
        return
    groups.sort(key=len)
    pos=[i for i,y in enumerate(ys) if y>=0 and (y>0 or c==8 or k==8)]
    X=[rows[i] for i in pos]
    obs=[int(round(ys[i]*k**c)) for i in pos]
    combos=np.array(list(itertools.product(range(1,k+1),repeat=c)),np.uint8)
    mult=combos.prod(1)
    cache={int(t):np.ascontiguousarray(combos[mult==t]) for t in np.unique(mult)}
    empty=np.empty((0,c),np.uint8)
    def make_factors():
        cc=[cache.get(t,empty) for t in obs]
        ptr=np.array([0]+[len(h) for h in cc],np.int32).cumsum(dtype=np.int32)
        return np.ascontiguousarray(np.concatenate(cc)),ptr
    def contract(dist):
        dist=np.ascontiguousarray(dist,float)
        lc=np.empty_like(dist)
        lib.factor(c,len(obs),D,*args(cc,ptr,dist,lc))
        return lc
    cc,ptr=make_factors()
    model,pri,tab=[],[],[]
    slack=128//c-k
    def take(i,keep):
        model[i]=np.ascontiguousarray(model[i][keep])
        pri[i]=np.ascontiguousarray(pri[i][keep])
        tab[i]=np.ascontiguousarray(tab[i][:,keep])
    def prune():
        for _ in range(9):
            av=np.stack([np.stack([(h==v).any(1) for v in range(D)],axis=1) for h in tab])
            ok=contract(av/av.sum(2,keepdims=True))>1e-80
            changed=False
            for i in range(c):
                keep=np.ones(len(model[i]),bool)
                for j in np.flatnonzero(~(ok[i]|~av[i]).all(1)):
                    keep&=ok[i,j,tab[i][j]]
                if not keep.any():return False
                if not keep.all():
                    changed=True
                    take(i,keep)
            if not changed:break
        return True
    def offsets(n):
        t=rng.random((n,k-1))
        return np.cumsum(1+(t/t.sum(1,keepdims=True)*slack).astype(int),axis=1).astype(np.uint8)
    banks=[]
    if k==4:
        off=np.array([(a,a+b,s) for s in (slack+1,slack+2)
                      for a in range(1,s-1) for b in range(1,s-a)],np.uint8)
        lp=-3*np.log(np.diff(off.astype(float),axis=1,prepend=0).max(1)-.5)
        r=len(obs)
        av=np.ones((c,r,D),float)
        for i,g in enumerate(groups):
            ok=contract(av/av.sum(2,keepdims=True))[i]>1e-80
            sel=np.where(np.isin(inv,g))[0]
            chunk=max(6,40000//len(off))
            pats=[];logs=[];hs=[]
            caprows=100000 if c<8 else 125000
            saved=0
            if len(sel)*len(off)>2500000:
                prob=wp[sel]+1e-10
                num=min(len(sel),max(1000,2500000//len(off)))
                sel=rng.choice(sel,num,replace=False,p=prob/prob.sum())
            for j in range(0,len(sel),chunk):
                if time.monotonic()-start>48:
                    fallback()
                    return
                ids=sel[j:j+chunk]
                S=words[ids]
                pat=np.empty((len(ids),len(off),7),np.uint8)
                pat[:,:,:4]=S[:,None,:]
                pat[:,:,4:]=off
                pat=pat.reshape(-1,7)
                h=scan(pat,X)
                keep=np.ones(len(pat),bool)
                for z in np.flatnonzero(~ok.all(1)):
                    keep&=ok[z,h[z]]
                if not keep.any():continue
                pats.append(pat[keep]);hs.append(h[:,keep])
                logs.append((.91*np.log(wp[ids,None]+1e-10)+lp).ravel()[keep])
                saved+=keep.sum()
                if saved>3*caprows:
                    pp=np.concatenate(logs)
                    prob=np.exp(.63*(pp-pp.max()))
                    keep=rng.choice(saved,caprows,replace=False,p=prob/prob.sum())
                    pats=[np.concatenate(pats)[keep]]
                    hs=[np.concatenate(hs,axis=1)[:,keep]]
                    logs=[pp[keep]]
                    saved=caprows
            if not pats:
                fallback()
                return
            model.append(np.ascontiguousarray(np.concatenate(pats)))
            tab.append(np.ascontiguousarray(np.concatenate(hs,axis=1)))
            pri.append(np.ascontiguousarray(np.concatenate(logs)))
            av[i]=np.stack([(tab[i]==v).any(1) for v in range(D)],axis=1)
    else:
        logP=np.log(P)
        logf=np.log(freq)
        def lp8(m):
            w=m[:,:8]
            gaps=np.diff(m[:,8:].astype(float),axis=1,prepend=0)
            return (.64*(logf[w[:,0]]+logP[w[:,:-1],w[:,1:]].sum(1))
                    -4.5*np.log(gaps.max(1)-.48)-.78*(m[:,-1].astype(float)-27.5)**2)
        allow=[]
        for g in groups:
            ok=np.zeros(1<<20,bool)
            ok[mask[g]]=True
            allow.append(ok)
            n=60000
            s=mask[rng.choice(g,n,p=norm(wmass[g]**.94))]
            bank=np.empty((n,8),np.uint8)
            lib.banksample(len(mask),n,*args(s,index,tr,dp,bank))
            banks.append(bank)
            m=np.column_stack((bank[:7200],offsets(7200)))
            model.append(m)
            tab.append(scan(m,X))
            pri.append(.55*lp8(m))
        del dp
    def exact2():
        r=len(obs)
        enc=rng.integers(0,2**61,size=(2,r),dtype=np.int64)
        xp=np.array([0,0,1,0,2],np.int64)
        zp=np.array([0,0,0,1,0],np.int64)
        def sig(h):
            a=np.zeros(h.shape[1],np.int64)
            for j in range(r):a+=enc[0,j]*xp[h[j]]+enc[1,j]*zp[h[j]]
            return a
        f=np.array(obs)
        with np.errstate(over='ignore'):
            goal=(np.array([(int(t)&-int(t)).bit_length()-1 for t in f])@enc[0]
                 +((f%3==0).astype(int)+(f%9==0))@enc[1])
            keys=[sig(h) for h in tab]
            pp=[]
            for i in range(2):
                un,ind=np.unique(keys[1-i],return_inverse=True)
                mass=np.bincount(ind,weights=np.exp(pri[1-i]-pri[1-i].max()))
                need=goal-keys[i]
                jj=np.searchsorted(un,need).clip(0,len(un)-1)
                pp.append((un[jj]==need)*mass[jj]*np.exp(pri[i]-pri[i].max()))
        if min(w.sum() for w in pp)<=0:return None
        for i in range(2):
            keep=pp[i]>0
            if not keep.all():
                take(i,keep)
                pp[i]=pp[i][keep]
        return [norm(w) for w in pp]
    lastmsg=None
    def bp():
        nonlocal lastmsg
        r=len(obs)
        soft=k==8
        if soft:
            d=np.abs(np.arange(D)[:,None]-np.arange(D))
            noise=np.exp(-(2.53+.31*min(1.,epoch/25.))*d)
            noise[0,1:]*=.04
            noise[1:,0]*=.04
            noise/=noise.sum(1,keepdims=True)
        msg=np.zeros((c,r,D))
        if soft and lastmsg is not None:msg[:,:lastmsg.shape[1]]=lastmsg*.92
        hist=np.empty_like(msg)
        w=[np.empty(len(p)) for p in pri]
        iterations=11 if k==4 else 7 if lastmsg is None else 4
        if k==4 and sum(map(len,model))*r>4000000:iterations=7
        for it in range(iterations):
            for i in range(c):
                lib.belief(len(pri[i]),r,D,*args(tab[i],pri[i],msg[i],w[i],hist[i]))
            if it==iterations-1:break
            cav=np.log(hist+1e-110)-msg
            cav=np.exp(cav-cav.max(2,keepdims=True))
            cav/=cav.sum(2,keepdims=True)
            if soft:cav=cav@noise
            like=contract(cav)
            if soft:like=like@noise.T
            nm=np.log(np.maximum(like,1e-100))
            nm-=nm.max(2,keepdims=True)
            msg=.52*msg+.48*(.88 if soft else .91)*np.maximum(-18,nm)
        if soft:lastmsg=msg
        return [norm(ww) for ww in w]
    def refine(pp):
        xx=np.ascontiguousarray(X,np.uint8)
        for i,m in enumerate(model):
            n=7400
            w=pp[i]
            parent=rng.choice(len(m),n,p=norm(w**rng.uniform(.44,.73)))
            pa=m[parent].copy()
            pb=m[rng.choice(len(m),n,p=norm(w**.54))]
            bank=banks[i][rng.integers(len(banks[i]),size=n)]
            rr=np.arange(n)
            a,b=rng.integers(8,size=(2,n))
            mode=rng.random(n)
            orig=pa[:,:8].copy()
            z=mode<.105
            pa[z,:8]=bank[z]
            z=(mode>=.105)&(mode<.22)
            pa[z,:8]=pb[z,:8]
            z=(mode>=.22)&(mode<.44)
            pa[rr[z],a[z]]=orig[rr[z],b[z]]
            z&=rng.random(n)<.74
            pa[rr[z],b[z]]=orig[rr[z],a[z]]
            z=(mode>=.44)&(mode<.53)
            pa[rr[z],a[z]]=bank[rr[z],b[z]]
            z=(mode>=.53)&(mode<.63)
            cross=np.arange(8)>=a[:,None]
            pa[:,:8]=np.where(z[:,None]&cross,pb[:,:8],pa[:,:8])
            bad=~allow[i][np.bitwise_or.reduce(bits[pa[:,:8]],axis=1)]
            pa[bad,:8]=orig[bad]
            u=rng.random(n)
            z=u<.16
            pa[z,8:]=offsets(z.sum())
            z=(u>=.16)&(u<.28)
            pa[z,8:]=pb[z,8:]
            z=(u>=.28)&(u<.90)
            for rep in range(3):
                col=rng.integers(8,15,size=n)
                off=rng.choice([-3,-2,-1,1,2,3],n,p=[.05,.12,.33,.33,.12,.05])
                v=pa[rr,col].astype(int)+off
                lo=np.where(col==8,1,pa[rr,col-1].astype(int)+1)
                hi=np.where(col==14,30,pa[rr,np.minimum(14,col+1)].astype(int)-1)
                lo=np.where(col==14,np.maximum(lo,25),lo)
                pa[rr[z],col[z]]=np.clip(v,lo,hi)[z]
                z&=rng.random(n)<.48
            fresh=310
            pa[:fresh,:8]=bank[:fresh]
            pa[:fresh,8:]=offsets(fresh)
            mm=np.exp(lastmsg[i])
            want=(mm*np.arange(9)).sum(1)/mm.sum(1)
            typical=(tab[i][:,rng.choice(len(m),size=90,p=w)]).mean(1)
            prob=norm(.001+(want/6)**6*(.3+np.maximum(0.,want-.4-typical)))
            nproj=2350
            which=rng.choice(len(X),nproj,p=prob).astype(np.int32)
            if best>.32:
                elite=norm(np.asarray(obs,dtype=float)**5)
                which[:600]=rng.choice(len(X),600,p=elite)
            lib.elastic(nproj,len(xx),*args(pa[-nproj:],xx,which,allow[i]))
            retain=rng.choice(len(m),min(2450,len(m)),replace=False,p=norm(w**.38+1e-16))
            pa=np.ascontiguousarray(np.concatenate((pa,m[retain])))
            _,ix=np.unique(pa.view('V15').ravel(),return_index=True)
            model[i]=np.ascontiguousarray(pa[ix])
            pri[i]=lp8(model[i])
            tab[i]=scan(model[i],X)

    def plant(f,m):
        sh=np.r_[np.uint8(0),m[k:]].astype(int)
        at=np.arange(128-sh[-1])[:,None]+sh
        a=m[:k]
        good=((f[at]==255)|(f[at]==a)).all(1)
        l=np.where(at==0,255,f[np.maximum(at-1,0)])
        rr=np.where(at==127,255,f[np.minimum(at+1,127)])
        good&=((l==255)|eb[np.minimum(l,19),a]).all(1)
        good&=((rr==255)|eb[a,np.minimum(rr,19)]).all(1)
        if good.any():f[at[rng.choice(np.flatnonzero(good))]]=a

    best=max(ys)
    epoch=0
    while used<100 and best<1 and time.monotonic()-start<52.1:
        cc,ptr=make_factors()
        if k==4 and not prune():break
        pp=exact2() if c==2 else bp()
        if pp is None:break
        if k==8:
            refine(pp)
            pp=bp()
            if epoch<2:
                refine(pp)
                pp=bp()
        n=(116 if c<8 else 103) if k==4 else 496
        ns=320 if k==4 else 256
        pts=[np.ascontiguousarray(m[rng.choice(len(m),size=ns,p=w)])
             for m,w in zip(model,pp)]
        base=rows[int(np.argmax(ys))]
        if k==8:
            n0=210
            # Condition a fraction of the virtual worlds on the *exact*
            # decomposition of the incumbent, preserving between-motif
            # dependence when a 7 can belong to any of the four factors.
            bi=int(np.argmax(obs))
            bv=cache.get(obs[bi])
            if bv is not None and best>.26:
                bv=bv.astype(int)
                kernels=np.exp(-2.1*np.abs(np.arange(9)[:,None]-np.arange(9)))
                mass=np.ones(len(bv))
                for i in range(c):
                    hist=np.bincount(tab[i][bi],weights=pp[i],minlength=9)
                    mass*=(hist@kernels)[bv[:,i]]
                nco=ns*3//4
                real=bv[rng.choice(len(bv),nco,p=norm(mass))]
                for i in range(c):
                    for val in np.unique(real[:,i]):
                        idx=np.flatnonzero(real[:,i]==val)
                        h=tab[i][bi]
                        wt=pp[i]*kernels[h,val]
                        pts[i][idx]=model[i][rng.choice(len(h),len(idx),p=norm(wt))]
            else:
                nco=0
            picks=np.stack([p[rng.integers(ns,size=n0)] for p in pts],axis=1)
            picks=np.ascontiguousarray(picks[np.arange(n0)[:,None],np.argsort(rng.random((n0,4)),axis=1)])
            par=rng.random((n0,6))
            t=np.arange(n0)/n0
            local=t>.60
            par[:,0]=np.where(t<.18,0,np.where(local,1+np.floor(4*par[:,0]),4))
            par[:,1]=np.where(local,np.exp(rng.uniform(1,5,n0)),np.exp(par[:,1]**3*2.4))
            par[:,2]=10**rng.uniform(-.5,2.9,n0)
            par[:,3]=np.where(local,par[:,3]*.7,.25+.69*par[:,3])
            par[:,4]=np.where(local,.45+.55*par[:,4]**.55,0.)
            batch=np.empty((n,128),np.uint8)
            lib.longrows(n0,*args(batch,picks,base,edge,par))
            ptsarr=np.ascontiguousarray(pts)
            npack=152 if nco else 50
            lib.nearby(n-n0-npack,ns,*args(batch[n0:],ptsarr,base,edge))
            tprob=norm(.07+(8-real).mean(0)) if nco else np.full(4,.25)
            targets=rng.choice(4,npack,p=tprob).astype(np.uint8)
            lib.packed(npack,ns,*args(batch[-npack:],ptsarr,base,edge,targets))
            if epoch<13:
                for j in range(44):
                    num=int(rng.integers(4,11))
                    sym=[pts[g%4][rng.integers(ns),rng.integers(8)] for g in rng.permutation(max(num,4))]
                    lens=np.full(num,128//num)
                    lens[:128%num]+=1
                    if num>4:lens=3+rng.multinomial(128-3*num,np.ones(num)/num)
                    batch[j]=np.repeat(sym,lens)
        else:
            fixed=np.full((n,128),255,np.uint8)
            wts=np.zeros((n,20))
            strength=np.zeros(n)
            for h in range(n):
                pick=[p[rng.integers(ns)] for p in pts]
                alph=[np.unique(m[:k]) for m in pick]
                w=np.full(20,.002 if h%4==0 else 0.)
                focus=rng.choice(c,size=int(rng.integers(1,c+1)),replace=False)
                fract=.46 if c<8 else .22
                if h<n*fract:
                    for i,ids in enumerate(alph):
                        if i in focus:
                            sub=rng.choice(ids,size=rng.integers(min(2,len(ids)),len(ids)+1),replace=False)
                            w[sub]+=rng.uniform(.6,2.7,len(sub))
                        else:w[rng.choice(ids)]+=rng.uniform(.15,1.4)
                else:
                    for ids in alph:w[ids]+=rng.uniform(.5,2.,len(ids))
                    strength[h]=10**rng.uniform(-.9,2.)
                    f=fixed[h]
                    for i in rng.permutation(c):plant(f,pick[i])
                    if c==8 and h>n*.69:
                        for i in rng.permutation(c):plant(f,pts[i][rng.integers(ns)])
                wts[h]=w
            batch=np.empty_like(fixed)
            lib.fill(n,*args(batch,fixed,wts,strength,edge))
        htab=[scan(p,batch) for p in pts]
        sims=np.ones((n,ns),np.int32)
        for h in htab:sims*=h
        if k==8:
            pred=sims/4096.
            bh=[scan(p,[base])[0].astype(float) for p in pts]
            basepred=np.prod(np.array(bh)/8.,axis=0)
            diff=(batch!=base).mean(1)
            corrected=pred+(best-basepred[None,:])*((1-diff)**3)[:,None]
            if nco:
                prod=np.ones((n,nco))
                wt=(1-diff[:,None])**2.5
                for g in range(4):
                    count=htab[g][:,:nco]+wt*(real[:,g]-bh[g][:nco])
                    prod*=np.clip(count,0,8)/8.
                corrected[:,:nco]=prod
            mean=corrected.mean(1)
            gain=np.maximum(0.,corrected-best).mean(1)
            progress=epoch/(epoch+14.)
            spread=pred.std(1)
            info=sum(np.var(h.astype(float)/8.,axis=1) for h in htab)
            dinfo=sum(np.var((h-v)/8.,axis=1) for h,v in zip(htab,bh))
            merit=(2.1+progress*1.7)*mean+(1.6+progress*6.2)*gain+(.86-progress*.73)*spread
            merit+=(1-progress)*1.86*info
            if epoch<9:merit[:44]+=.20*(9-epoch)/9*(pred[:44].mean(1)>0)
            merit[n0:]+=.32*dinfo[n0:]-(1-progress)*.18*best
            if best>=.66:
                merit+=1.7*gain+.18*(corrected>best+.038).mean(1)
                merit+=.21*np.mean(corrected>.98,axis=1)
            merit+=rng.uniform(0,.006,n)
            merit[~eb[batch[:,:-1],batch[:,1:]].all(1)]=-1e9
            for old in rows:merit[(batch==old).all(1)]=-1e9
        else:
            merit=np.empty(n)
            for j in range(n):
                u,iv,ct=np.unique(sims[j],return_inverse=True,return_counts=True)
                prob=ct/ns
                H=-prob@np.log(prob)
                mi=0.
                for h in htab:
                    count=np.bincount(iv*D+h[j],minlength=D*len(ct)).reshape(-1,D)
                    marginal=count.sum(0)
                    a1,a2=np.nonzero(count)
                    mi+=np.sum(count[a1,a2]*np.log(count[a1,a2]*ns/(ct[a1]*marginal[a2])))/ns
                val=u/k**c
                gain=np.maximum(val-best,0)@prob
                mean=val@prob
                exploit=(4.5 if used<90 else 13.)*gain+2.7*np.mean(sims[j]==k**c)
                merit[j]=.65*H+.65*mi+exploit+(.06 if c<8 else .24)*mean
                merit[j]+=rng.uniform(0,.014)
                if not np.all(eb[batch[j,:-1],batch[j,1:]]):merit[j]=-1e9
                if any(np.array_equal(batch[j],x) for x in rows[-5:]):merit[j]-=12
        if merit.max()<-1e8:break
        row=batch[int(merit.argmax())]
        y=query(row)
        best=max(best,y)
        if y>0 or (y==0 and (c==8 or k==8)):
            X.append(row)
            obs.append(round(y*k**c))
            for i in range(c):
                tab[i]=np.concatenate((tab[i],scan(model[i],[row])),axis=0)
        epoch+=1
    if best<1 and used<100:
        fallback()
