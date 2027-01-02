// Kernel of az/deduce.py. A thread takes a cell, all inputs x = sum_v e_v V_v with vertices V and independent exponentials e. No input is run. Units are lines through the
// vertices. A switch that is open or shut at all of them is settled, any other gets the line closest to its ReLU over the cell. work counts every product and quotient.
#define UN _Pragma("unroll")
typedef unsigned int u32; typedef long long i64; typedef unsigned long long u64;
constexpr int N=9;  // vertices
struct Net{ float a[16],r[16][16],o[10][16]; };
struct Cell{ float v[N][10]; int right; float weight; };  // vertices by place, the place of the second largest, the cell's share of all inputs

// Numbers with K-1 derivatives along one direction, v[1] the first, v[2] half the second. A product or an inverse takes K (K + 1) / 2 products.
template<int K> struct Num{ float v[K]; };
template<int K> __device__ __forceinline__ Num<K> operator+(Num<K> x,const Num<K>&y){ UN for(int k=0;k<K;++k) x.v[k]+=y.v[k]; return x; }
template<int K> __device__ __forceinline__ Num<K> operator-(Num<K> x,const Num<K>&y){ UN for(int k=0;k<K;++k) x.v[k]-=y.v[k]; return x; }
template<int K> __device__ __forceinline__ Num<K> operator*(const Num<K>&x,const Num<K>&y){ Num<K> z; UN for(int k=0;k<K;++k){ z.v[k]=0; UN for(int i=0;i<=k;++i) z.v[k]+=x.v[i]*y.v[k-i]; } return z; }
template<int K> __device__ __forceinline__ Num<K> inverse(const Num<K>&x){ Num<K> z; z.v[0]=1.f/x.v[0]; UN for(int k=1;k<K;++k){ float s=0; UN for(int i=1;i<=k;++i) s+=x.v[i]*z.v[k-i]; z.v[k]=-z.v[0]*s; } return z; }

// The line l.e closest to ReLU(z.e), least squares. Its numbers are E e_i ReLU(z.e), less their sum over one more than there are. Those come from a race. The positive parts of
// z.e run one after another against the negative ones, each an exponential, so which ends first is a coin, and the slopes of E ReLU(z.e)^2 / 2 follow from the chances to
// meet every pair. On request how often the switch is open and the variance that the line leaves.
template<int K> __device__ __noinline__ void bend(const Num<K>*z,Num<K>*l,i64&c,float*open=0,float*left=0){
  const Num<K> O={}; Num<K> p[N],q[N]; int ip[N],iq[N],m=0,n=0; for(int i=0;i<N;++i){ l[i]=O; if(z[i].v[0]>0){ p[m]=z[i]; ip[m++]=i; } else if(z[i].v[0]<0){ q[n]=O-z[i]; iq[n++]=i; } }
  Num<K> f[N+1][N+1],T=O,S=O,tail[N]; f[m][n]=O; for(int j=0;j<n;++j) f[m][j]=O; for(int i=m-1;i>=0;--i){ T=T+p[i]; S=S+p[i]*p[i]; tail[i]=T; f[i][n]=T*T+S; UN for(int k=0;k<K;++k) f[i][n].v[k]*=.5f; }
  Num<K> inv[N][N],win[N][N]; for(int i=m-1;i>=0;--i) for(int j=n-1;j>=0;--j){ inv[i][j]=inverse(p[i]+q[j]); win[i][j]=q[j]*inv[i][j]; f[i][j]=f[i][j+1]+win[i][j]*(f[i+1][j]-f[i][j+1]); }
  Num<K> meet[N+1][N+1],dp[N],dq[N]; for(int i=0;i<=m;++i) for(int j=0;j<=n;++j) meet[i][j]=O; meet[0][0].v[0]=1; for(int i=0;i<m;++i) dp[i]=O; for(int j=0;j<n;++j) dq[j]=O;
  for(int i=0;i<m;++i) for(int j=0;j<n;++j){ const Num<K> A=meet[i][j],go=A*win[i][j],d=A*(f[i+1][j]-f[i][j+1])*inv[i][j],e=d*win[i][j]; meet[i+1][j]=meet[i+1][j]+go; meet[i][j+1]=meet[i][j+1]+A-go; dq[j]=dq[j]+d-e; dp[i]=dp[i]-e; }
  Num<K> run=O,sum=O,all=O; for(int i=0;i<m;++i){ run=run+meet[i][n]*tail[i]; sum=sum+meet[i][n]; dp[i]=dp[i]+run+sum*p[i]; all=all+dp[i]; } for(int j=0;j<n;++j) all=all-dq[j];
  const float s=1.f/(m+n+1); UN for(int k=0;k<K;++k) all.v[k]*=s; for(int i=0;i<m;++i) l[ip[i]]=dp[i]-all; for(int j=0;j<n;++j) l[iq[j]]=O-dq[j]-all; c+=K*(K+1)/2*(7*m*n+4*m)+K*m+K+1;
  if(left){ *open=sum.v[0]; float v=2*f[0][0].v[0]; for(int i=0;i<m;++i) v-=dp[i].v[0]*l[ip[i]].v[0]; for(int j=0;j<n;++j) v+=dq[j].v[0]*l[iq[j]].v[0]; *left=v; c+=m+n+1; } }

// All units step by step, the last S steps are kept. With K = 3 the weights move along d. Z are the arguments, H the units, on and open the switches that are not shut and
// those that are not settled.
template<int K,int S> __device__ __forceinline__ void lines(const Net&w,const Net*d,const Cell&C,float tol,Num<K>(*Z)[16][N],Num<K>(*H)[16][N],u32*on,u32*open,i64&c){
  for(int t=0;t<10;++t){ auto&Zt=Z[t%S]; auto&Ht=H[t%S]; UN for(int i=0;i<16;++i) for(int v=0;v<N;++v){ Num<K>&z=Zt[i][v]; z={}; z.v[0]=w.a[i]*C.v[v][t]; if(K>1) z.v[1]=d->a[i]*C.v[v][t]; } c+=(K>1?2:1)*16*N;
    if(t) for(u32 s=on[t-1];s;s&=s-1){ const int j=__ffs(s)-1; for(int i=0;i<16;++i){ const float r=w.r[i][j],g= K>1?d->r[i][j]:0; UN for(int v=0;v<N;++v){ Num<K>&z=Zt[i][v]; const Num<K>&h=H[(t+S-1)%S][j][v]; UN for(int k=0;k<K;++k){ z.v[k]+=r*h.v[k]; if(k) z.v[k]+=g*h.v[k-1]; } } } c+=(2*K-1)*16*N; }
    on[t]=open[t]=0; for(int i=0;i<16;++i){ float up=0,dn=0; UN for(int v=0;v<N;++v){ up+=fmaxf(Zt[i][v].v[0],0.f); dn+=fmaxf(-Zt[i][v].v[0],0.f); }
      if(fminf(up,dn)>tol*fmaxf(up,dn)){ on[t]|=1u<<i; open[t]|=1u<<i; bend(Zt[i],Ht[i],c); } else{ const bool o=up>dn; if(o) on[t]|=1u<<i; for(int v=0;v<N;++v) Ht[i][v]= o?Zt[i][v]:Num<K>{}; } } c+=16; } }

// The chance of a wrong answer, a sum over cells for every network, from Q points e a cell where the ten lines are compared. Their weights and the cells are the same for all networks.
// A network is wrong at a level if a rival leads by that much of |x|.
// With lead the answer's lead over its best rival at every point instead, one network.
extern "C" __global__ void chance(const Net*nets,const Cell*cells,int n,const float*points,int sets,int Q,float tol,const float*levels,int many,u64*wrong,float*lead,u64*work){
  const int id=blockIdx.x*128+threadIdx.x,me=blockIdx.y; const Net&w=nets[me]; i64 c=0,sum[8]={};
  if(id<n){ const Cell C=cells[id]; Num<1> Z[2][16][N],H[2][16][N]; u32 on[10],open[10]; lines<1,2>(w,0,C,tol,Z,H,on,open,c);
    float Y[10][N]; UN for(int k=0;k<10;++k) UN for(int v=0;v<N;++v) Y[k][v]=0; for(u32 s=on[9];s;s&=s-1){ const int j=__ffs(s)-1; UN for(int k=0;k<10;++k) UN for(int v=0;v<N;++v) Y[k][v]+=w.o[k][j]*H[1][j][v].v[0]; c+=10*N; }
    const int q=C.right; u32 rivals=0; for(int k=0;k<10;++k){ bool ahead=k!=q; UN for(int v=0;v<N;++v){ Y[k][v]= k==q?Y[k][v]:Y[q][v]-Y[k][v]; } UN for(int v=0;v<N;++v) ahead&=Y[k][v]>0; if(k!=q&&!ahead) rivals|=1u<<k; }
    float all=0,bad[8]={}; const float*e=points+(size_t)(id%sets)*Q*N; for(int p=0;p<Q;++p,e+=N){ float x2=0; UN for(int t=0;t<10;++t){ float x=0; UN for(int v=0;v<N;++v) x+=e[v]*C.v[v][t]; x2+=x*x; } const float i2=1.f/x2,m=i2*i2*i2*i2*i2; all+=m;
      float low=1e30f; for(u32 s=lead?0x3ffu&~(1u<<q):rivals;s;s&=s-1){ const int k=__ffs(s)-1; float y=0; UN for(int v=0;v<N;++v) y+=e[v]*Y[k][v]; low=fminf(low,y); c+=N; } if(low<=0){ const float size= many>1?sqrtf(x2):0.f; for(int l=0;l<many;++l) if(low<=-levels[l]*size) bad[l]+=m; c+= many>1?many:0; } if(lead) lead[(size_t)id*Q+p]=low; }
    for(int l=0;l<many;++l) sum[l]=(i64)((double)(C.weight*bad[l]/all)*(1ll<<52)); ++c; }
  auto add=[&](i64 x,u64*to){ UN for(int i=16;i;i>>=1) x+=__shfl_xor_sync(~0u,x,i); if(!(threadIdx.x&31)) atomicAdd(to,(u64)x); }; for(int l=0;l<many;++l) add(sum[l],wrong+me*many+l); add(c,work); }

// At a cell's point the leads over the R strongest rivals, their slopes in all weights, and half their second derivative along the cell's own direction d.
extern "C" __global__ void slopes(const Net*net,const Cell*cells,int n,const float*points,const Net*dirs,int R,float tol,float*lead,float*slope,float*second,u64*work){
  const int id=blockIdx.x*128+threadIdx.x; i64 c=0; const Net&w=*net;
  if(id<n){ const Cell C=cells[id]; const float*e=points+(size_t)id*N; u32 on[10],open[10]; int who[10]; float h[16]={},y[10]={};
    { Num<1> Z[10][16][N],H[10][16][N]; lines<1,10>(w,0,C,tol,Z,H,on,open,c); for(u32 s=on[9];s;s&=s-1){ const int j=__ffs(s)-1; UN for(int v=0;v<N;++v) h[j]+=e[v]*H[9][j][v].v[0]; UN for(int k=0;k<10;++k) y[k]+=w.o[k][j]*h[j]; c+=N+10; }
      who[0]=C.right; u32 used=1u<<C.right; for(int r=1;r<=R;++r){ int b=-1; for(int k=0;k<10;++k) if(!(used>>k&1)&&(b<0||y[k]>y[b])) b=k; who[r]=b; used|=1u<<b; lead[id*R+r-1]=y[C.right]-y[b]; }
      for(int r=0;r<=R;++r){ // back from one score to all weights, e for the vertices. Then the right answer's slopes less the rival's
        const int k=who[r]; float G[432]={},b[16][N]; for(u32 s=on[9];s;s&=s-1){ const int j=__ffs(s)-1; G[272+16*k+j]=h[j]; UN for(int v=0;v<N;++v) b[j][v]=w.o[k][j]*e[v]; c+=N; }
        for(int t=9;;--t){
          for(u32 s=open[t];s;s&=s-1){ const int i=__ffs(s)-1; int live=0; float mean=0; for(int v=0;v<N;++v) if(Z[t][i][v].v[0]!=0){ ++live; mean+=b[i][v]; } mean/=live+1; Num<2> z[N],l[N]; for(int v=0;v<N;++v) z[v]={Z[t][i][v].v[0],b[i][v]-mean};
            bend(z,l,c); ++c; float back=0; UN for(int v=0;v<N;++v) back+=l[v].v[1]; for(int v=0;v<N;++v) b[i][v]= z[v].v[0]!=0?l[v].v[1]+back:0.f; }  // the line's numbers have a symmetric matrix of slopes, so forward is back
          for(u32 s=on[t];s;s&=s-1){ const int i=__ffs(s)-1; UN for(int v=0;v<N;++v) G[i]+=b[i][v]*C.v[v][t]; c+=N; } if(!t) break;
          float d[16][N]={}; for(u32 s=on[t];s;s&=s-1){ const int i=__ffs(s)-1; for(u32 q=on[t-1];q;q&=q-1){ const int j=__ffs(q)-1; UN for(int v=0;v<N;++v){ G[16+16*i+j]+=b[i][v]*H[t-1][j][v].v[0]; d[j][v]+=w.r[i][j]*b[i][v]; } c+=2*N; } }
          for(int j=0;j<16;++j) UN for(int v=0;v<N;++v) b[j][v]=d[j][v]; }
        for(int q=r?r:1;q<=(r?r:R);++q){ float*g=slope+((size_t)id*R+q-1)*432; if(r) for(int i=0;i<432;++i) g[i]-=G[i]; else for(int i=0;i<432;++i) g[i]=G[i]; } } }
    { Num<3> Z[2][16][N],H[2][16][N]; const Net&d=dirs[id]; lines<3,2>(w,&d,C,tol,Z,H,on,open,c); float two[10]; for(int r=0;r<=R;++r){ const int k=who[r]; float y2=0; for(u32 s=on[9];s;s&=s-1){ const int j=__ffs(s)-1; float h1=0,h2=0; UN for(int v=0;v<N;++v){ h1+=e[v]*H[1][j][v].v[1]; h2+=e[v]*H[1][j][v].v[2]; } y2+=w.o[k][j]*h2+d.o[k][j]*h1; c+=2*N+2; } two[r]=y2; } for(int r=1;r<=R;++r) second[id*R+r-1]=two[0]-two[r]; } }
  UN for(int i=16;i;i>>=1) c+=__shfl_xor_sync(~0u,c,i); if(!(threadIdx.x&31)) atomicAdd(work,(u64)c); }

// What the units hold when the later leader of a tie comes, for all inputs whose values before it have the tie's order and signs. A unit is a line in these values with one column for each: the state if all values from the far end up to it were one
// and the others zero. An open switch gets its closest line, and keeps its bend as a column of its own if that tells the next step more than tau. No weight meets a value of the tie, only finished columns do.
struct Line{ float x[10],reach[2],mass,weight; int place,right; };  // as in reading.cu
constexpr int KEPT=48;
extern "C" __global__ void held(const Net*net,const float*tells,const Line*lines,const float*means,int n,float tau,int most,float*out,u64*kept,u64*work){
  const int id=blockIdx.x*128+threadIdx.x; const Net&w=*net; i64 c=0; int M=0;
  if(id<n){ const float*x=lines[id].x,*mean=means+10*(size_t)id; const int B=lines[id].place; out+=16*(size_t)id; Num<1> Z[16][N],H[16][N]; float chance[N][16],arg[KEPT],line[KEPT]; int T[KEPT],I[KEPT]; u32 on=0,act[N];  // of a kept bend its step, its unit, its argument and its line at the tie
    auto same=[&](int u,int v){ return (x[u]>0)==(x[v]>0); }; auto farther=[&](int u,int v){ return x[v]>0?x[u]>x[v]:x[u]<x[v]; };
    for(int t=0;t<B;++t){ for(int i=0;i<16;++i) for(int v=0;v<N;++v) Z[i][v]={}; for(u32 s=on;s;s&=s-1){ const int j=__ffs(s)-1; UN for(int i=0;i<16;++i) UN for(int v=0;v<N;++v) Z[i][v].v[0]+=w.r[i][j]*H[j][v].v[0]; c+=16*t; }
      int outer[N]; float gap[N]; for(int v=0;v<=t;++v){ outer[v]=-1; gap[v]=mean[v]; for(int u=0;u<=t;++u) if(u!=v&&same(u,v)){ if(!farther(u,v)) gap[v]=fminf(gap[v],mean[v]-mean[u]); else if(outer[v]<0||farther(outer[v],u)) outer[v]=u; } gap[v]=fmaxf(gap[v],1e-3f); }  // the next value farther out, and how far the next one farther in is on average
      for(int i=0;i<16;++i){ if(outer[t]>=0) Z[i][t]=Z[i][outer[t]]; for(int v=0;v<=t;++v) if(same(v,t)&&!farther(v,t)) Z[i][v].v[0]+= x[t]>0?w.a[i]:-w.a[i]; }
      auto tie=[&](const Num<1>*q){ float y=0; for(int v=0;v<=t;++v) y+=(q[v].v[0]-(outer[v]<0?0.f:q[outer[v]].v[0]))*fabsf(x[v]); c+=t+1; return y; };
      on=0; for(int i=0;i<16;++i){ Num<1> z[N]={},l[N]; float up=0,dn=0,open,left; for(int v=0;v<=t;++v){ z[v].v[0]=Z[i][v].v[0]*gap[v]; up+=fmaxf(z[v].v[0],0.f); dn+=fmaxf(-z[v].v[0],0.f); } const bool o=up>dn; const float few=fminf(up,dn),worst=few*tells[i]*10/tau; bool bent=false;
        if(few>0){ c+=t+4; if(worst*few>up+dn){ float last=1; for(int v=0;v<=t;++v){ const float y= o?z[v].v[0]:-z[v].v[0]; if(y>0){ last*=few/(few+y); c+=2; } } bent=worst*last>1; ++c; } }  // what the smaller side tells if it ends last in the race, at least a tenth of tau
        if(!bent){ chance[t][i]=o; if(o) on|=1u<<i; for(int v=0;v<N;++v) H[i][v]= o?Z[i][v]:Num<1>{}; continue; }
        bend(z,l,c,&open,&left); chance[t][i]=open; on|=1u<<i; for(int v=0;v<N;++v) H[i][v].v[0]= v<=t?l[v].v[0]/gap[v]:0.f; c+=t+4; if(left*tells[i]*tells[i]>tau*tau&&M<most){ T[M]=t; I[M]=i; arg[M]=tie(Z[i]); line[M++]=tie(H[i]); } }
      act[t]=on; if(t==B-1) for(int i=0;i<16;++i) out[i]= on>>i&1?tie(H[i]):0.f; }
    for(int k=0;k<M;++k){ const float d=fmaxf(arg[k],0.f)-line[k]; float h[16]={}; h[I[k]]=1; u32 live=1u<<I[k]; for(int t=T[k]+1;t<B;++t){ float y[16]={}; for(u32 s=live;s;s&=s-1){ const int j=__ffs(s)-1; UN for(int i=0;i<16;++i) y[i]+=w.r[i][j]*h[j]; } if(t>T[k]+1) c+=__popc(live)*__popc(act[t]); live=act[t];
          for(int q=k+1;q<M;++q) if(T[q]==t){ const float e=y[I[q]]*d; arg[q]+=e; line[q]+=chance[t][I[q]]*e; c+=2; } UN for(int i=0;i<16;++i) h[i]=y[i]*chance[t][i]; c+=__popc(live); }
      UN for(int i=0;i<16;++i) out[i]+=h[i]*d; c+=__popc(live); } }
  auto add=[&](i64 x,u64*to){ UN for(int i=16;i;i>>=1) x+=__shfl_xor_sync(~0u,x,i); if(!(threadIdx.x&31)) atomicAdd(to,(u64)x); }; add(M,kept); add(c,work); }
