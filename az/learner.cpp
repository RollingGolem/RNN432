// FP32 recurrence, reverse pass and AdamW from feedback-rebound 76a40aa4.
#include <algorithm>
#include <cmath>
#include <immintrin.h>

using V = __m512;
constexpr int B = 8, D = 16, N = 10, P = 432;
using Block = V[B];
using Tape = Block[D][N];
namespace {
struct W { float a[D], r[D][D], o[N][D]; };
struct Learner { W w, m, v; };
static_assert(sizeof(W)==P*sizeof(float) && sizeof(Learner)==3*sizeof(W));

extern "C" V _ZGVeN16v_expf(V);
static inline V scalar(float a) { return _mm512_set1_ps(a); }
static inline V bigger(V a,V b) { return _mm512_max_ps(a,b); }
static inline V smaller(V a,V b) { return _mm512_min_ps(a,b); }
static inline V where(__v16si m,V t,V f) { return m ? t : f; }
static inline float sum(V v) { return _mm512_reduce_add_ps(v); }

struct Batch {
    Tape h, adj;
    Block x[N];
    Block p[N], label;

    void inputs(const float *q,int stride) {
        for(int k=0;k<B;++k) {
            V M=scalar(-INFINITY), S=M, a=scalar(0), b=a;
            for(int t=0;t<N;++t) {
                V v=x[t][k]=_mm512_loadu_ps(q+t*stride+16*k);
                if(t==9) {
                    label[k]=where(v>=M,a,where(v>=S,scalar(9),b));
                } else {
                    b=where(v>=M,a,where(v>=S,scalar(t),b));
                    a=where(v>=M,scalar(t),a);
                    S=bigger(S,smaller(v,M));
                    M=bigger(M,v);
                }
            }
        }
    }

    void logits(const W &w) {
        for(int t=0;t<N;++t) for(int i=0;i<D;++i) {
            Block z;
            for(int k=0;k<B;++k) z[k]=x[t][k]*scalar(w.a[i]);
            if(t) for(int j=0;j<D;++j) {
                V a=scalar(w.r[i][j]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,h[j][t-1][k],z[k]);
            }
            for(int k=0;k<B;++k) h[i][t][k]=bigger(z[k],scalar(0));
        }
        for(int i=0;i<N;++i) {
            Block z={};
            for(int j=0;j<D;++j) {
                V a=scalar(w.o[i][j]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,h[j][9][k],z[k]);
            }
            for(int k=0;k<B;++k) p[i][k]=z[k];
        }
    }

    void forward(const W &w) {
        logits(w);
        for(int k=0;k<B;++k) {
            V m=p[0][k], den=scalar(0);
            for(int i=1;i<N;++i) m=bigger(m,p[i][k]);
            for(int i=0;i<N;++i) den+=(p[i][k]=_ZGVeN16v_expf(p[i][k]-m));
            V scale=scalar(1)/den;
            for(int i=0;i<N;++i) p[i][k]=p[i][k]*scale-where(label[k]==scalar(i),scalar(1),scalar(0));
        }
    }

    void backward(const W &w,W &g) {
        for(int t=9;t>=0;--t) for(int i=0;i<D;++i) {
            Block z={};
            if(t==9) for(int j=0;j<N;++j) {
                V a=scalar(w.o[j][i]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,p[j][k],z[k]);
            } else for(int j=0;j<D;++j) {
                V a=scalar(w.r[j][i]);
                #pragma GCC unroll 8
                for(int k=0;k<B;++k) z[k]=_mm512_fmadd_ps(a,adj[j][t+1][k],z[k]);
            }
            for(int k=0;k<B;++k) adj[i][t][k]=where(h[i][t][k]>scalar(0),z[k],scalar(0));
        }
        for(int i=0;i<D;i+=2) {
            V ax=scalar(0), bx=ax;
            for(int k=0;k<B;++k) {
                ax=_mm512_fmadd_ps(x[0][k],adj[i][0][k],ax);
                bx=_mm512_fmadd_ps(x[0][k],adj[i+1][0][k],bx);
            }
            for(int j=0;j<D;j+=8) {
                V s[8]={}, r[8]={};
                for(int t=1;t<N;++t) for(int k=0;k<B;++k) {
                    V a=adj[i][t][k], b=adj[i+1][t][k];
                    if(!j) {
                        ax=_mm512_fmadd_ps(x[t][k],a,ax);
                        bx=_mm512_fmadd_ps(x[t][k],b,bx);
                    }
                    #pragma GCC unroll 8
                    for(int l=0;l<8;++l) {
                        V prev=h[j+l][t-1][k];
                        s[l]=_mm512_fmadd_ps(prev,a,s[l]);
                        r[l]=_mm512_fmadd_ps(prev,b,r[l]);
                    }
                }
                for(int l=0;l<8;++l) {
                    g.r[i][j+l]+=sum(s[l]); g.r[i+1][j+l]+=sum(r[l]);
                }
            }
            g.a[i]+=sum(ax);
            g.a[i+1]+=sum(bx);
        }
        for(int i=0;i<N;++i) for(int j=0;j<D;++j) {
            V out=scalar(0);
            for(int k=0;k<B;++k) out=_mm512_fmadd_ps(h[j][9][k],p[i][k],out);
            g.o[i][j]+=sum(out);
        }
    }

};

static void adam(int t,Learner &s,const W &grad) {
    auto w=(float*)&s.w, m=(float*)&s.m, v=(float*)&s.v;
    auto g=(const float*)&grad;
    float lr=.01*std::min(t/16384.,1.)*std::max(std::pow(.01,2.*t/1048576.),.01);
    float eta=lr/(1.-std::pow(.9,t+1));
    float scale=1./std::sqrt(1.-std::pow(.999,t+1));
    for(int i=0;i<P;++i) {
        m[i]+=.1f*(g[i]-m[i]);
        v[i]=.999f*v[i]+.001f*g[i]*g[i];
        w[i]=(1-.001f*lr)*w[i]-eta*m[i]/(std::sqrt(v[i])*scale+1.e-8f);
    }
}
}  // namespace

extern "C" void rnn432_advance(Learner *s,int t,int count,int n,const float *x) {
    Batch batch;
    for(int k=0;k<count;++k) {
        W g={};
        for(int b=0;b<n;b+=16*B) {
            batch.inputs(x+b,n);
            batch.forward(s->w);
            batch.backward(s->w,g);
        }
        for(int i=0;i<P;++i) ((float*)&g)[i]/=n;
        adam(t+k,*s,g);
        x+=N*n;
    }
}

// The inputs of az/herd.py on a CPU. Philox 4x32-10 keyed by (stream, update) at (row, part, panel), then Box-Muller.
extern "C" V _ZGVeN16v_logf(V);
extern "C" V _ZGVeN16v_sinf(V);
extern "C" V _ZGVeN16v_cosf(V);
using I = __m512i;
static inline void multiply(I a,unsigned m,I &hi,I &lo) {
    I k=_mm512_set1_epi32(m), even=_mm512_mul_epu32(a,k), odd=_mm512_mul_epu32(_mm512_srli_epi64(a,32),k);
    hi=_mm512_mask_blend_epi32(0xaaaa,_mm512_srli_epi64(even,32),odd);
    lo=_mm512_mask_blend_epi32(0xaaaa,even,_mm512_slli_epi64(odd,32));
}
// Sixteen rows from row on, x[input].
static inline void normals(unsigned stream,unsigned t,int row,unsigned panel,V*x) {
    const I lanes=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    for(int part=0;part<3;++part) {
        I c[4]={_mm512_add_epi32(lanes,_mm512_set1_epi32(row)),_mm512_set1_epi32(part),_mm512_set1_epi32(panel),_mm512_setzero_si512()};
        unsigned a=stream, b=t;
        for(int i=0;i<10;++i) {
            I h0,l0,h1,l1;
            multiply(c[0],0xD2511F53u,h0,l0);
            multiply(c[2],0xCD9E8D57u,h1,l1);
            c[0]=h1^c[1]^_mm512_set1_epi32(a); c[1]=l1; c[2]=h0^c[3]^_mm512_set1_epi32(b); c[3]=l0;
            a+=0x9E3779B9u; b+=0xBB67AE85u;
        }
        for(int i=0;i<4 && 4*part+i<N;i+=2) {
            V r=_mm512_sqrt_ps(scalar(-2)*_ZGVeN16v_logf((_mm512_cvtepu32_ps(c[i])+scalar(.5f))*scalar(0x1p-32f)));
            V angle=_mm512_cvtepu32_ps(c[i+1])*scalar(float(2*M_PI*0x1p-32));
            x[4*part+i]=r*_ZGVeN16v_cosf(angle);
            x[4*part+i+1]=r*_ZGVeN16v_sinf(angle);
        }
    }
}
extern "C" void rnn432_draw(unsigned stream,int t,int count,int n,unsigned panel,float *x) {
    for(int u=0;u<count;++u,x+=N*n) for(int row=0;row<n;row+=16) {
        V z[N];
        normals(stream,t+u,row,panel,z);
        for(int i=0;i<N;++i) _mm512_storeu_ps(x+i*n+row,z[i]);
    }
}

// Right answers of each network on rows 0..n-1 of a test panel, the inputs of az/herd.py's accuracy.
extern "C" void rnn432_score(const float *w,int nets,unsigned stream,int n,int threads,int *hits) {
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:hits[:nets])
    for(int row=0;row<n;row+=16*B) {
        Batch batch;
        alignas(64) float x[N][16*B];
        for(int k=0;k<B;++k) {
            V z[N];
            normals(stream,0,row+16*k,1,z);
            for(int i=0;i<N;++i) _mm512_store_ps(x[i]+16*k,z[i]);
        }
        batch.inputs(x[0],16*B);
        for(int net=0;net<nets;++net) {
            batch.logits(*(const W*)(w+P*net));
            for(int k=0;k<B;++k) {
                V top=batch.p[0][k], at=scalar(0);
                for(int i=1;i<N;++i) { __v16si m=batch.p[i][k]>top; at=where(m,scalar(i),at); top=bigger(top,batch.p[i][k]); }
                hits[net]+=__builtin_popcount(_mm512_cmpeq_ps_mask(at,batch.label[k]));
            }
        }
    }
}
