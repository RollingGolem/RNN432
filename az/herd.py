"""Train thousands of 432-weight learners at once on one GPU. Same update rule as az/learner.cpp.

One block of 128 threads is one learner. Each has its own data stream and recipe. A batch is a pure function of
(stream, update, row), so any run can fork, join late or replay without storing data.
"""
import cupy as cp
import numpy as np

ROWS = 4  # weights, momentum, squared gradient, running average of the weights
SOURCE = r'''
#define D 1  // rows per thread
#define B (32*D)
#define SYNC __syncthreads();
#define UN _Pragma("unroll")
typedef unsigned int u32;

// Philox 4x32-10 (Salmon et al. 2011), then Box-Muller. Four normals for each (stream, time, row, part, panel).
__device__ __forceinline__ void philox(u32*c,u32 a,u32 b){
  UN for(int i=0;i<10;++i){
    const u32 h0=__umulhi(0xD2511F53u,c[0]),l0=0xD2511F53u*c[0],h1=__umulhi(0xCD9E8D57u,c[2]),l1=0xCD9E8D57u*c[2];
    c[0]=h1^c[1]^a; c[1]=l1; c[2]=h0^c[3]^b; c[3]=l0; a+=0x9E3779B9u; b+=0xBB67AE85u; } }
__device__ __forceinline__ void normals(u32 stream,u32 time,u32 row,u32 part,u32 panel,float*z){
  u32 c[4]={row,part,panel,0}; philox(c,stream,time);
  UN for(int i=0;i<4;i+=2){ float s,k; const float r=sqrtf(-2.f*logf(((float)c[i]+.5f)*2.3283064365386963e-10f));
    sincospif((float)c[i+1]*4.656612873077393e-10f,&s,&k); z[i]=r*k; z[i+1]=r*s; } }

extern "C" __global__ void train(float*S,const u32*stream,const int*group,const float*C,const float*F,const float*L,int t0,int U,int N){
  __shared__ float w[432],h[10][16][B],d[2][16][B],x[10][B],p[10][B]; __shared__ int y[B];
  const int q=threadIdx.x,l=q&31,b=q>>5; float*W=S+(size_t)blockIdx.x*1728; const u32 key=stream[blockIdx.x];
  const float*c=C+(size_t)group[blockIdx.x]*U*10;
  float free[4]; UN for(int i=0;i<4;++i) free[i]= F && q+128*i<432 ? F[(size_t)blockIdx.x*432+q+128*i] : 1.f;
  // Bit t of open[k]: unit 4b+k is linear at step t.
  int open[4]; UN for(int k=0;k<4;++k){ open[k]=0; if(L) for(int t=0;t<10;++t) open[k]|=(L[(size_t)blockIdx.x*160+10*(4*b+k)+t]>0)<<t; }
  for(int i=q;i<432;i+=128) w[i]=W[i];
  SYNC
  for(int u=0;u<U;++u,c+=10){
    float G[4][16]={},Go[4][10]={},Ga[4]={}; const float smooth=c[7];
    for(int row=0;row<N;row+=B){
      if(b<3) UN for(int s=0;s<D;++s){ float z[4]; normals(key,t0+u,row+l+32*s,b,0,z); UN for(int k=0;k<4;++k) if(4*b+k<10) x[4*b+k][l+32*s]=z[k]; }
      SYNC
      if(b<D){ const int r=q; float M=-1e30f,s=-1e30f; int a=0,e=0; UN for(int t=0;t<10;++t){ const float v=x[t][r]; if(v>M){s=M;e=a;M=v;a=t;} else if(v>s){s=v;e=t;} }
        // Extra practice: in the first c[8]*N rows the largest input moves to position c[9].
        const int to=(int)c[9]; if(row+r<c[8]*N && to!=a){ x[a][r]=x[to][r]; x[to][r]=M; if(e==to) e=a; }
        y[r]=e; }
      if(c[8]>0) SYNC
      { float A[4],R[4][16]; UN for(int k=0;k<4;++k){ A[k]=w[4*b+k]; UN for(int j=0;j<16;++j) R[k][j]=w[16+16*(4*b+k)+j]; }
        for(int t=0;t<10;++t){
          UN for(int s=0;s<D;++s){ const int r=l+32*s; float z[4]; const float v=x[t][r]; UN for(int k=0;k<4;++k) z[k]=A[k]*v;
            if(t) UN for(int j=0;j<16;++j){ const float e=h[t-1][j][r]; UN for(int k=0;k<4;++k) z[k]+=R[k][j]*e; }
            UN for(int k=0;k<4;++k) h[t][4*b+k][r]= open[k]>>t&1 ? z[k] : fmaxf(z[k],0.f); }
          SYNC } }
      { float O[3][16]; UN for(int k=0;k<3;++k) UN for(int j=0;j<16;++j) O[k][j]= b+4*k<10 ? w[272+16*(b+4*k)+j] : 0.f;
        UN for(int s=0;s<D;++s){ const int r=l+32*s; float z[3]={0,0,0}; UN for(int j=0;j<16;++j){ const float e=h[9][j][r]; UN for(int k=0;k<3;++k) z[k]+=O[k][j]*e; } UN for(int k=0;k<3;++k) if(b+4*k<10) p[b+4*k][r]=z[k]; } }
      SYNC
      { float z[D][3]; UN for(int s=0;s<D;++s){ const int r=l+32*s; float m=p[0][r],den=0; UN for(int o=1;o<10;++o) m=fmaxf(m,p[o][r]); UN for(int o=0;o<10;++o) den+=expf(p[o][r]-m);
          UN for(int k=0;k<3;++k) z[s][k]= b+4*k<10 ? expf(p[b+4*k][r]-m)/den-(y[r]==b+4*k)*(1.f-smooth)-.1f*smooth : 0.f; }
        SYNC
        UN for(int s=0;s<D;++s) UN for(int k=0;k<3;++k) if(b+4*k<10) p[b+4*k][l+32*s]=z[s][k]; }
      SYNC
      { float P[4][10]; UN for(int k=0;k<4;++k) UN for(int o=0;o<10;++o) P[k][o]=w[272+16*o+4*b+k];
        float a[D][4];
        UN for(int s=0;s<D;++s){ const int r=l+32*s; float g[4]; UN for(int k=0;k<4;++k){ g[k]=h[9][4*b+k][r]; a[s][k]=0; }
          UN for(int o=0;o<10;++o){ const float e=p[o][r]; UN for(int k=0;k<4;++k){ a[s][k]+=P[k][o]*e; Go[k][o]+=g[k]*e; } }
          UN for(int k=0;k<4;++k) a[s][k]= g[k]>0 || open[k]>>9&1 ? a[s][k] : 0.f; }
        float Q[4][16]; UN for(int k=0;k<4;++k) UN for(int j=0;j<16;++j) Q[k][j]=w[16+16*j+4*b+k];
        for(int t=9;;--t){
          UN for(int s=0;s<D;++s){ const int r=l+32*s; const float v=x[t][r]; UN for(int k=0;k<4;++k) Ga[k]+=a[s][k]*v;
            if(t){ UN for(int j=0;j<16;++j){ const float e=h[t-1][j][r]; UN for(int k=0;k<4;++k) G[k][j]+=a[s][k]*e; }
              UN for(int k=0;k<4;++k) d[t&1][4*b+k][r]=a[s][k]; } }
          if(!t) break;
          SYNC
          UN for(int s=0;s<D;++s){ const int r=l+32*s; float z[4]={0,0,0,0}; UN for(int j=0;j<16;++j){ const float e=d[t&1][j][r]; UN for(int k=0;k<4;++k) z[k]+=Q[k][j]*e; }
            UN for(int k=0;k<4;++k) a[s][k]= h[t-1][4*b+k][r]>0 || open[k]>>(t-1)&1 ? z[k] : 0.f; }
        } }
      SYNC
    }
    // Sum each warp's lanes, leave the gradient in shared memory.
    float*g=&h[0][0][0];
    #define LANES(v) UN for(int e=16;e;e>>=1) v+=__shfl_xor_sync(0xffffffffu,v,e);
    UN for(int k=0;k<4;++k){ LANES(Ga[k]) if(!l) g[4*b+k]=Ga[k]; UN for(int j=0;j<16;++j){ LANES(G[k][j]) if(l==j) g[16+16*(4*b+k)+j]=G[k][j]; } UN for(int o=0;o<10;++o){ LANES(Go[k][o]) if(l==o) g[272+16*o+4*b+k]=Go[k][o]; } }
    SYNC
    UN for(int i=0;i<4;++i){ const int I=q+128*i; if(I>=432) break;
      const float e=g[I]/N; float m=W[432+I],v=W[864+I]; m+=c[3]*(e-m); v=c[4]*v+(1.f-c[4])*e*e; W[432+I]=m; W[864+I]=v;
      const float n=c[0]*w[I]-c[1]*m/(sqrtf(v)*c[2]+c[5]); w[I]+=free[i]*(n-w[I]); W[1296+I]+=c[6]*(w[I]-W[1296+I]); }
    SYNC
  }
  for(int i=q;i<432;i+=128) W[i]=w[i];
}

extern "C" __global__ void score(const float*S,const u32*stream,int which,u32 time,int n,int place,int*hits,float*loss){
  __shared__ float w[432]; __shared__ int H[128]; __shared__ float L[128];
  const int q=threadIdx.x; const float*W=S+(size_t)blockIdx.x*1728+432*which; const u32 key=stream[blockIdx.x];
  for(int i=q;i<432;i+=128) w[i]=W[i];
  SYNC
  int c=0; float l=0;
  for(int row=q;row<n;row+=128){
    float x[12],h[16]; UN for(int k=0;k<3;++k) normals(key,time,row,k,1,x+4*k);
    float M=-1e30f,s=-1e30f; int a=0,y=0; UN for(int t=0;t<10;++t){ const float v=x[t]; if(v>M){s=M;y=a;M=v;a=t;} else if(v>s){s=v;y=t;} }
    if(place>=0 && place!=a){ x[a]=x[place]; x[place]=M; if(y==place) y=a; }
    UN for(int i=0;i<16;++i) h[i]=0;
    UN for(int t=0;t<10;++t){ float z[16]; UN for(int i=0;i<16;++i){ z[i]=w[i]*x[t]; UN for(int j=0;j<16;++j) z[i]+=w[16+16*i+j]*h[j]; } UN for(int i=0;i<16;++i) h[i]=fmaxf(z[i],0.f); }
    float z[10],m=-1e30f,den=0; int g=0; UN for(int o=0;o<10;++o){ z[o]=0; UN for(int j=0;j<16;++j) z[o]+=w[272+16*o+j]*h[j]; if(z[o]>m){m=z[o];g=o;} }
    float at=0; UN for(int o=0;o<10;++o){ den+=expf(z[o]-m); if(o==y) at=z[o]; }
    c+=g==y; l+=logf(den)+m-at;
  }
  H[q]=c; L[q]=l; SYNC
  if(!q){ int e=0; float f=0; for(int k=0;k<128;++k){ e+=H[k]; f+=L[k]; } hits[blockIdx.x]=e; loss[blockIdx.x]=f/n; }
}

extern "C" __global__ void draw(u32 stream,u32 time,u32 panel,int n,float*X){
  const int row=blockIdx.x*blockDim.x+threadIdx.x; if(row>=n) return;
  float x[12]; for(int k=0;k<3;++k) normals(stream,time,row,k,panel,x+4*k);
  for(int t=0;t<10;++t) X[10*row+t]=x[t];
}'''
MODULE = cp.RawModule(code=SOURCE, options=("-prec-div=false", "-prec-sqrt=false"))  # CuPy adds -ftz=true
TRAIN, SCORE, DRAW = (MODULE.get_function(k) for k in ("train", "score", "draw"))


def arc_rate(t):
    """ARC's learning rate before update t."""
    t = np.asarray(t, float)
    return 0.01 * np.minimum(t / 16384, 1) * np.maximum(0.01 ** (2 * t / 1048576), 0.01)


def recipe(rate=arc_rate, b1=0.9, b2=0.999, eps=1e-8, decay=1e-3, average=1 / 256, smooth=0.0, born=0, practice=0.0, place=9):
    """Rows of settings by update. rate is a function of the update index, born the update at which moments were zero.

    practice is the share of each batch whose largest input is moved to position place. Every other setting may be a function too."""

    def rows(t):
        t = np.asarray(t, float)
        lr, n = np.broadcast_to(rate(t), t.shape), t - born + 1
        full = lambda v: np.broadcast_to(v(t) if callable(v) else v, t.shape)
        return np.stack([1 - full(decay) * lr, lr / (1 - b1**n), 1 / np.sqrt(1 - b2**n), full(1 - b1), full(b2), full(eps), full(average), full(smooth), full(practice), full(place)], -1)

    return rows


ARC = recipe()


def birth(starts):
    """ARC's initial law, uniform on +-1/4, from one integer per learner."""
    return np.stack([np.random.default_rng(int(s)).uniform(-0.25, 0.25, 432) for s in np.atleast_1d(starts)]).astype("f")


def fresh(W):
    """States with empty moments and the running average at the weights."""
    S = np.zeros((len(W), ROWS, 432), "f")
    S[:, 0] = S[:, 3] = W
    return S


def draw(stream, time, n, panel=0):
    """The inputs of one batch (panel 0) or of one test (panel 1), rows by position."""
    X = cp.empty((n, 10), cp.float32)
    DRAW(((n + 255) // 256,), (256,), (cp.uint32(stream), cp.uint32(time), cp.uint32(panel), cp.int32(n), X))
    return X


def _split(n, part=8192):
    return [slice(k, min(k + part, n)) for k in range(0, n, part)]


def advance(S, stream, t, count, recipes=(ARC,), group=None, rows=1024, free=None, linear=None):
    """Apply updates t..t+count-1 in place. S is a GPU array of (learners, 4, 432). rows is a multiple of 32.

    free scales each weight's step (learners, 432). linear marks gates that skip the ReLU (learners, 16 units, 10 steps)."""
    if rows % 32 or S.shape[1:] != (ROWS, 432):
        raise ValueError("expected states of (learners, 4, 432) and batches in blocks of 32")
    C = cp.asarray(np.stack([r(np.arange(t, t + count)) for r in recipes]), cp.float32)
    group = cp.zeros(len(S), cp.int32) if group is None else cp.asarray(group, cp.int32)
    stream = cp.asarray(stream, cp.uint32)
    some = lambda v, k: cp.uint64(0) if v is None else cp.ascontiguousarray(cp.asarray(v[k]), cp.float32)
    for k in _split(len(S)):
        TRAIN((k.stop - k.start,), (128,), (S[k], stream[k], group[k], C, some(free, k), some(linear, k), cp.int32(t), cp.int32(count), cp.int32(rows)))


def test(S, stream, time, n=16384, which=0, place=-1):
    """Accuracy and loss on a shared or own panel. which picks the weights (0) or their running average (3).

    place moves the largest input of every row to that position."""
    hits, loss = cp.empty(len(S), cp.int32), cp.empty(len(S), cp.float32)
    stream = cp.broadcast_to(cp.asarray(stream, cp.uint32), (len(S),)).copy()
    for k in _split(len(S)):
        SCORE((k.stop - k.start,), (128,), (S[k], stream[k], cp.int32(which), cp.uint32(time), cp.int32(n), cp.int32(place), hits[k], loss[k]))
    return hits.get() / n, loss.get()


def live(S, stream, begin=0, end=16384, checks=512, keep=(), n=16384, average=False, last=False, chunk=64, panel=None, **how):
    """Train and test on the way. Returns accuracy and loss by check, kept states and the end state.

    average adds the same for the averaged weights, last for inputs whose largest comes last."""
    S = cp.asarray(S, cp.float32).copy()
    stream = cp.broadcast_to(cp.asarray(stream, cp.uint32), (len(S),)).copy()
    panel = stream if panel is None else panel
    checks = set(range(begin + checks, end + 1, checks)) if isinstance(checks, int) else set(checks)
    stops = sorted({*checks, *keep, end} | set(range(begin, end, chunk)) - {begin})
    tests = [("", {})] + [("avg_", {"which": 3})] * average + [("last_", {"place": 9})] * last
    out, kept, t = {"at": [], **{k + v: [] for k, _ in tests for v in ("acc", "loss")}}, {}, begin
    if begin in keep:
        kept[begin] = S.get()
    for stop in stops:
        advance(S, stream, t, stop - t, **how)
        t = stop
        if t in checks:
            out["at"].append(t)
            for name, how_ in tests:
                a, l = test(S, panel, t, n, **how_)
                out[name + "acc"].append(a)
                out[name + "loss"].append(l)
        if t in keep:
            kept[t] = S.get()
    return {k: np.array(v, "f").T if k != "at" else np.array(v) for k, v in out.items() if len(v)}, kept, S


def check(seeds=(1, 2, 3), updates=64):
    """The generator against published Philox vectors, then inputs and updates against az/learner.cpp."""
    from az import learner

    def philox(c, a, b):
        low = 0xFFFFFFFF
        for _ in range(10):
            p, q = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
            c = [(q >> 32) ^ c[1] ^ a, q & low, (p >> 32) ^ c[3] ^ b, p & low]
            a, b = (a + 0x9E3779B9) & low, (b + 0xBB67AE85) & low
        return c

    assert philox([0] * 4, 0, 0) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
    X, Y, host = draw(7, 9, 256, 1).get(), learner.draw(7, 9, 1, 256, 1)[0].T, []
    for row in range(256):
        u = np.array([philox([row, part, 1, 0], 7, 9) for part in range(3)], float).reshape(-1, 2)
        r, a = np.sqrt(-2 * np.log((u[:, 0] + 0.5) / 2**32)), 2 * np.pi * u[:, 1] / 2**32
        host.append(np.stack([r * np.cos(a), r * np.sin(a)], 1).ravel()[:10])
    off = [np.abs(v - host).max() for v in (X, Y)]
    print(f"normals from published Philox, largest error on GPU {off[0]:.1e}, on CPU {off[1]:.1e}")
    S = cp.asarray(fresh(birth(seeds)))
    ref = [np.ascontiguousarray(s[:3], "f").copy() for s in S.get()]
    advance(S, seeds, 0, updates)
    for r, s in zip(ref, seeds):
        learner.advance(r, 0, learner.draw(s, 0, updates))
    gap = max(np.linalg.norm(g[:3] - r) / np.linalg.norm(r) for g, r in zip(S.get(), ref))
    print(f"{updates} updates against az/learner.cpp, relative difference {gap:.1e}")
    assert max(off) < 1e-5 and gap < 1e-4


if __name__ == "__main__":
    check()
