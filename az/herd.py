"""Train thousands of networks at once on ARC's recipe, and count how often networks are wrong.

One block of 128 threads is one learner, unless several share its batches. A batch is a pure function of (stream, update, row), so any run can fork, join late or
replay without storing data.
"""
import cupy as cp
import numpy as np

ROWS = 3  # weights, momentum, squared gradient
SOURCE = r'''
#define D 1  // rows per thread
#define B (32*D)
#define SYNC __syncthreads();
#define UN _Pragma("unroll")
typedef unsigned int u32; typedef long long i64; typedef unsigned long long u64;

// Philox 4x32-10 (Salmon et al. 2011), then Box-Muller. Four normals for each (stream, time, row, part, panel).
__device__ __forceinline__ void philox(u32*c,u32 a,u32 b){
  UN for(int i=0;i<10;++i){
    const u32 h0=__umulhi(0xD2511F53u,c[0]),l0=0xD2511F53u*c[0],h1=__umulhi(0xCD9E8D57u,c[2]),l1=0xCD9E8D57u*c[2];
    c[0]=h1^c[1]^a; c[1]=l1; c[2]=h0^c[3]^b; c[3]=l0; a+=0x9E3779B9u; b+=0xBB67AE85u; } }
__device__ __forceinline__ void normals(u32 stream,u32 time,u32 row,u32 part,u32 panel,float*z){
  u32 c[4]={row,part,panel,0}; philox(c,stream,time);
  UN for(int i=0;i<4;i+=2){ float s,k; const float r=sqrtf(-2.f*logf(((float)c[i]+.5f)*2.3283064365386963e-10f));
    sincospif((float)c[i+1]*4.656612873077393e-10f,&s,&k); z[i]=r*k; z[i+1]=r*s; } }

// A processor issues eight times as many multiply-adds as loads, and a pair of floats loads as fast as one. So values go in
// pairs. The order of every sum is part of the result, for a seed must give the same network whatever changes here.
extern "C" __global__ void train(float*S,const u32*stream,const float*C,const int*first,int t0,int count,int U,int N,int K,float*P,volatile int*tick){
  __shared__ float w[432],x[10][B]; __shared__ float2 h[10][8][B],d[2][8][B],p[5][B]; __shared__ int y[B];
  const int q=threadIdx.x,l=q&31,b=q>>5,me=blockIdx.x,net=me/K,part=me%K; float*W=S+(size_t)net*1296; const u32 key=stream[net];
  const int start=first[net]; const float*c=C+(size_t)(start-t0)*6;
#if SHARE  // K blocks take a part of every batch each. All hold the state and add up the parts of the gradient in the same order.
  __shared__ float state[3][432]; for(int i=q;i<1296;i+=128) state[0][i]=W[i];
  #define ROW(k) state[k]
#else
  #define ROW(k) (W+432*(k))
#endif
  const int out[3]={2*b,2*b+1,b<2?8+b:-1};  // the outputs of this warp, as it holds units 4b to 4b+3
  for(int i=q;i<432;i+=128) w[i]=W[i];
  SYNC
  for(int u=0;u<U;++u,c+=6){
    float G[4][16]={},Go[4][10]={},Ga[4]={};
    for(int row=part*(N/K);row<(part+1)*(N/K);row+=B){
      if(b<3) UN for(int s=0;s<D;++s){ float z[4]; normals(key,start+u,row+l+32*s,b,0,z); UN for(int k=0;k<4;++k) if(4*b+k<10) x[4*b+k][l+32*s]=z[k]; }
      SYNC
      if(b<D){ const int r=q; float M=-1e30f,s=-1e30f; int a=0,e=0; UN for(int t=0;t<10;++t){ const float v=x[t][r]; if(v>M){s=M;e=a;M=v;a=t;} else if(v>s){s=v;e=t;} }
        y[r]=e; }
      { float A[4],R[4][16]; UN for(int k=0;k<4;++k){ A[k]=w[4*b+k]; UN for(int j=0;j<16;++j) R[k][j]=w[16+16*(4*b+k)+j]; }
        for(int t=0;t<10;++t){
          UN for(int s=0;s<D;++s){ const int r=l+32*s; float z[4]; const float v=x[t][r]; UN for(int k=0;k<4;++k) z[k]=A[k]*v;
            if(t) UN for(int j=0;j<8;++j){ const float2 e=h[t-1][j][r]; UN for(int k=0;k<4;++k) z[k]+=R[k][2*j]*e.x; UN for(int k=0;k<4;++k) z[k]+=R[k][2*j+1]*e.y; }
            UN for(int k=0;k<4;++k) z[k]=fmaxf(z[k],0.f);
            h[t][2*b][r]=make_float2(z[0],z[1]); h[t][2*b+1][r]=make_float2(z[2],z[3]); }
          SYNC } }
      { float O[3][16]; UN for(int k=0;k<3;++k) UN for(int j=0;j<16;++j) O[k][j]= out[k]>=0 ? w[272+16*out[k]+j] : 0.f;
        UN for(int s=0;s<D;++s){ const int r=l+32*s; float z[3]={0,0,0}; UN for(int j=0;j<8;++j){ const float2 e=h[9][j][r]; UN for(int k=0;k<3;++k) z[k]+=O[k][2*j]*e.x; UN for(int k=0;k<3;++k) z[k]+=O[k][2*j+1]*e.y; }
          p[b][r]=make_float2(z[0],z[1]); if(b<2) ((float*)&p[4][r])[b]=z[2]; } }
      SYNC
      { float z[D][3]; UN for(int s=0;s<D;++s){ const int r=l+32*s; float2 e[5]; UN for(int o=0;o<5;++o) e[o]=p[o][r]; float m=e[0].x,den=0; UN for(int o=0;o<5;++o) m=fmaxf(m,fmaxf(e[o].x,e[o].y)); float mine[3]={0,0,0};
          UN for(int o=0;o<5;++o){ const float f=expf(e[o].x-m),g=expf(e[o].y-m); den+=f; den+=g; if(o==b){ mine[0]=f; mine[1]=g; } if(o==4) mine[2]= b==0?f:g; }
          UN for(int k=0;k<3;++k) z[s][k]=mine[k]/den-(y[r]==out[k]); }
        SYNC
        UN for(int s=0;s<D;++s){ const int r=l+32*s; p[b][r]=make_float2(z[s][0],z[s][1]); if(b<2) ((float*)&p[4][r])[b]=z[s][2]; } }
      SYNC
      { float P[4][10]; UN for(int k=0;k<4;++k) UN for(int o=0;o<10;++o) P[k][o]=w[272+16*o+4*b+k];
        float a[D][4];
        UN for(int s=0;s<D;++s){ const int r=l+32*s; const float2 f=h[9][2*b][r],f2=h[9][2*b+1][r]; const float g[4]={f.x,f.y,f2.x,f2.y}; UN for(int k=0;k<4;++k) a[s][k]=0;
          UN for(int o=0;o<5;++o){ const float2 e=p[o][r]; UN for(int k=0;k<4;++k){ a[s][k]+=P[k][2*o]*e.x; Go[k][2*o]+=g[k]*e.x; a[s][k]+=P[k][2*o+1]*e.y; Go[k][2*o+1]+=g[k]*e.y; } }
          UN for(int k=0;k<4;++k) a[s][k]= g[k]>0 ? a[s][k] : 0.f; }
        float Q[4][16]; UN for(int k=0;k<4;++k) UN for(int j=0;j<16;++j) Q[k][j]=w[16+16*j+4*b+k];
        for(int t=9;;--t){
          UN for(int s=0;s<D;++s){ const int r=l+32*s; const float v=x[t][r]; UN for(int k=0;k<4;++k) Ga[k]+=a[s][k]*v;
            if(t){ UN for(int j=0;j<8;++j){ const float2 e=h[t-1][j][r]; UN for(int k=0;k<4;++k){ G[k][2*j]+=a[s][k]*e.x; G[k][2*j+1]+=a[s][k]*e.y; } }
              d[t&1][2*b][r]=make_float2(a[s][0],a[s][1]); d[t&1][2*b+1][r]=make_float2(a[s][2],a[s][3]); } }
          if(!t) break;
          SYNC
          UN for(int s=0;s<D;++s){ const int r=l+32*s; float z[4]={0,0,0,0}; UN for(int j=0;j<8;++j){ const float2 e=d[t&1][j][r]; UN for(int k=0;k<4;++k) z[k]+=Q[k][2*j]*e.x; UN for(int k=0;k<4;++k) z[k]+=Q[k][2*j+1]*e.y; }
            const float2 f=h[t-1][2*b][r],f2=h[t-1][2*b+1][r]; const float g[4]={f.x,f.y,f2.x,f2.y};
            UN for(int k=0;k<4;++k) a[s][k]= g[k]>0 ? z[k] : 0.f; }
        } }
      SYNC
    }
    // Sum each warp's lanes, leave the gradient in shared memory.
    float*g=(float*)h;
    #define LANES(v) UN for(int e=16;e;e>>=1) v+=__shfl_xor_sync(0xffffffffu,v,e);
    UN for(int k=0;k<4;++k){ LANES(Ga[k]) if(!l) g[4*b+k]=Ga[k]; UN for(int j=0;j<16;++j){ LANES(G[k][j]) if(l==j) g[16+16*(4*b+k)+j]=G[k][j]; } UN for(int o=0;o<10;++o){ LANES(Go[k][o]) if(l==o) g[272+16*o+4*b+k]=Go[k][o]; } }
    SYNC
#if SHARE  // Two buffers take turns, as a block may still be reading the last one.
    float*parts=P+864*(size_t)(net*K)+432*(u&1); for(int i=q;i<432;i+=128) parts[864*part+i]=g[i];
    __threadfence(); SYNC
    if(!q){ tick[me]=u+1; for(int k=0;k<K;++k) while(tick[net*K+k]<=u); __threadfence(); }
    SYNC
    for(int i=q;i<432;i+=128){ float z=0; for(int k=0;k<K;++k) z+=((volatile float*)parts)[864*k+i]; g[i]=z; }
    SYNC
#endif
    UN for(int i=0;i<4;++i){ const int I=q+128*i; if(I>=432) break;
      const float e=g[I]/N; float m=ROW(1)[I],v=ROW(2)[I]; m+=c[3]*(e-m); v=c[4]*v+(1.f-c[4])*e*e; ROW(1)[I]=m; ROW(2)[I]=v;
      const float n=c[0]*w[I]-c[1]*m/(sqrtf(v)*c[2]+c[5]); w[I]=n; }
    SYNC
  }
#if SHARE
  if(!part) for(int i=q;i<1296;i+=128) if(i>=432) W[i]=state[0][i];
  if(!part)
#endif
  for(int i=q;i<432;i+=128) W[i]=w[i];
}

// How often the best other score leads the right one by at least level x |x|, for rising levels. All networks see the same inputs. Several blocks share a network.
extern "C" __global__ void wrong(const float*S,u32 stream,int n,int parts,const float*levels,int many,i64*hits){
  __shared__ float w[432]; const int q=threadIdx.x,net=blockIdx.x/parts; for(int i=q;i<432;i+=128) w[i]=S[(size_t)net*432+i];
  SYNC
  int H[8]={};
  for(int row=128*(blockIdx.x%parts)+q;row<n;row+=128*parts){
    float x[12],h[16]; UN for(int k=0;k<3;++k) normals(stream,0,row,k,1,x+4*k);
    float M=-1e30f,s=-1e30f,size=0; int a=0,y=0; UN for(int t=0;t<10;++t){ const float v=x[t]; size+=v*v; if(v>M){s=M;y=a;M=v;a=t;} else if(v>s){s=v;y=t;} }
    UN for(int i=0;i<16;++i) h[i]=fmaxf(w[i]*x[0],0.f);
    UN for(int t=1;t<10;++t){ float z[16]; UN for(int i=0;i<16;++i){ z[i]=w[i]*x[t]; UN for(int j=0;j<16;++j) z[i]+=w[16+16*i+j]*h[j]; } UN for(int i=0;i<16;++i) h[i]=fmaxf(z[i],0.f); }
    float z[10],own=0,best=-1e30f; UN for(int o=0;o<10;++o){ z[o]=0; UN for(int j=0;j<16;++j) z[o]+=w[272+16*o+j]*h[j]; } UN for(int o=0;o<10;++o) if(o==y) own=z[o]; else best=fmaxf(best,z[o]);
    if(best>=own){ size=sqrtf(size); for(int k=0;k<many;++k) H[k]+=best-own>=levels[k]*size; }
  }
  for(int k=0;k<many;++k) if(H[k]) atomicAdd((u64*)hits+net*many+k,(u64)H[k]);
}'''
MODULE, SHARED = (cp.RawModule(code=SOURCE, options=("-prec-div=false", "-prec-sqrt=false", f"-DSHARE={k}")) for k in (0, 1))  # CuPy adds -ftz=true


def recipe(t):
    """ARC's settings at updates t."""
    t = np.asarray(t, float)
    rate = 0.01 * np.minimum(t / 16384, 1) * np.maximum(0.01 ** (2 * t / 1048576), 0.01)
    return np.stack([1 - 1e-3 * rate, rate / (1 - 0.9 ** (t + 1)), 1 / np.sqrt(1 - 0.999 ** (t + 1)), 0 * t + 0.1, 0 * t + 0.999, 0 * t + 1e-8], -1)


def birth(seeds):
    """Untrained states, a GPU array of (learners, ROWS, 432). ARC's initial law is uniform on +-1/4."""
    S = cp.zeros((len(seeds), ROWS, 432), cp.float32)
    S[:, 0] = cp.asarray(np.stack([np.random.default_rng(int(s)).uniform(-0.25, 0.25, 432) for s in seeds]), cp.float32)
    return S


def advance(S, stream, t, count, recipe=recipe, rows=1024, share=1):
    """Apply updates t..t+count-1 to states S in place.

    share is how many blocks, a power of two, split the batch of each learner. With 8 up to 20 learners train five times as fast. Runs repeat exactly for equal
    share only, as sums round differently, so a seed can end as another network."""
    N, room = len(S), 2 * cp.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]  # learners that the card trains at the same time
    if rows % (32 * share) or share > 1 and N * share > room:
        raise ValueError(f"expected batches in blocks of 32 for each share, and at most {room} shares in all")
    C, stream = cp.asarray(recipe(np.arange(t, t + count)), cp.float32), cp.asarray(stream, cp.uint32)

    def run(S, k, first, updates):
        blocks = len(S) * share
        parts, tick = (cp.zeros((blocks, 864), cp.float32), cp.zeros(blocks, cp.int32)) if share > 1 else (cp.uint64(0), cp.uint64(0))
        (SHARED if share > 1 else MODULE).get_function("train")((blocks,), (128,), (S, stream[k], C, cp.asarray(first, cp.int32), *map(cp.int32, (t, count, updates, rows, share)), parts, tick))

    if N <= room or N >= 8 * room or N % room == 0:
        for i in range(0, N, 8192):
            k = slice(i, min(i + 8192, N))
            run(S[k], k, np.full(k.stop - k.start, t), count)
        return
    # Launches of as many learners as fit take turns through all of them, a part of the updates each time, so that few processors wait for the last ones.

    def cost(part):  # in updates, one more for every launch
        q, r = divmod(count, part)
        return -(-N * q // room) * (part + 1) + bool(r) * -(-N // room) * (r + 1)

    part = min({-(-count // p) for p in range(1, 17)}, key=cost)
    jobs = [(i, a) for a in range(0, count, part) for i in range(N)]
    for size in sorted({min(part, count - a) for _, a in jobs}, reverse=True):
        mine = [j for j in jobs if min(part, count - j[1]) == size]
        for at in range(0, len(mine), room):
            i, a = np.array(mine[at:at + room]).T
            k = cp.asarray(i)
            X = S[k]
            run(X, k, t + a, size)
            S[k] = X


def train(seeds, end=2**17, keep=()):
    """Weights (learners, 432) after end updates on ARC's recipe, or at every update in keep. Up to 20 learners take 3 s for 2^17 updates."""
    S, t, out = birth(seeds), 0, {}
    share = 8 if len(seeds) <= 20 else 1
    for stop in sorted({*range(4096, end, 4096), *keep, end}):  # no launch takes long
        advance(S, seeds, t, stop - t, share=share)
        t = stop
        if t in keep:
            out[t] = S[:, 0].copy()
    return out or S[:, 0]


def wrong(W, n=2**22, seed=0, levels=(0.0,)):
    """Share of n inputs, the same for all networks, on which networks (networks, 432) are wrong, and by at least level x |x| for rising levels (networks, levels).
    Some 5e9 forward passes a second."""
    W, levels = cp.ascontiguousarray(cp.asarray(W, cp.float32).reshape(-1, 432)), cp.asarray(levels, cp.float32)
    hits, done = cp.zeros((len(W), len(levels)), cp.int64), 0
    while done < n:  # every 2^30 inputs have a stream of their own
        m = min(n - done, 2**30)
        parts = max(1, min(-(-m // 128), -(-2048 // len(W))))  # about 24 blocks for each of the card's 84 processors
        for k in range(0, len(W), 8192):
            some = W[k : k + 8192]
            MODULE.get_function("wrong")((len(some) * parts,), (128,), (some, cp.uint32(seed * 4096 + done // 2**30), cp.int32(m), cp.int32(parts), levels, cp.int32(len(levels)), hits[k:]))
        done += m
    return hits / n
