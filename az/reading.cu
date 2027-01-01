// Kernels of az/reading.py. A column of the grid is one network, a row one group of inputs: an arrival order of the first M, and how many of them are above zero.
// In a group most switches of the network are settled. Its formula holds the undecided ones, bends t = W v + G [t] with [t] = max(t, 0), for the sorted inputs v,
// and the drive, which is the recurrent weights times the units, A v + B [t]. A bend contains only bends born before it. Every kernel adds the products it does to work.
#define UN _Pragma("unroll")
#define SYNC __syncthreads();
#define UP(n) (((n)+3)&~3)
typedef unsigned int u32; typedef unsigned char u8; typedef unsigned long long u64;
constexpr u32 ALL=0xffffffffu;
struct Net{ float a[16],r[16][16],o[10][16]; };
template<int K> struct Form{ float A[16][12],B[16][K],W[K][12],G[K][K]; int n,pad[3]; };  // n bends, K at most
template<int K> struct __align__(16) Choice{ u8 old[K],fresh[16]; int n; };  // of every bend and every unit after the newest input: 0 off, 1 on, 2+k stays as bend k, 64+d goes
template<int K> struct Spare{ float x[16][12+K],on[16]; };  // a bend that goes becomes on x its argument, which is how often it is on, and x in the values and the bends that stay
template<class T> __device__ __forceinline__ void copy(T&to,const T&from){ for(int i=threadIdx.x;i<(int)(sizeof(T)/16);i+=blockDim.x) ((float4*)&to)[i]=((const float4*)&from)[i]; }
__device__ __forceinline__ float dot(const float*a,const float*b,int n){ float s=0; for(int i=0;i<n;i+=4){ const float4 x=*(const float4*)(a+i),y=*(const float4*)(b+i); s+=x.x*y.x+x.y*y.y+x.z*y.z+x.w*y.w; } return s; }
__device__ __forceinline__ void add(float*s,float c,const float*b,int n){ for(int i=0;i<n;i+=4){ const float4 y=*(const float4*)(b+i); float4*x=(float4*)(s+i); x->x+=c*y.x; x->y+=c*y.y; x->z+=c*y.z; x->w+=c*y.w; } }
template<class T> __device__ __forceinline__ T sum(T x){ for(int i=blockDim.x/2;i;i>>=1) x+=__shfl_xor_sync(ALL>>(32-blockDim.x),x,i); return x; }
__device__ __forceinline__ void count(u64*work,int n){ n=sum(n); if(!threadIdx.x) atomicAdd(work,(u64)n); }
__device__ __forceinline__ int triangle(int n){ const int m=n-1,q=m/4; return n<1?0:8*q*(q+1)+(m%4)*4*(q+1); }  // products in all rows below the diagonal, done four at a time

// Bends h and drive z at the parent's m values u.
template<int K> __device__ __forceinline__ int drive(const Form<K>&f,int m,const float*u,float*h,float*z){
  for(int k=0;k<f.n;++k){ const float t=dot(f.W[k],u,m)+dot(f.G[k],h,k); h[k]=fmaxf(t,0.f); } UN for(int i=0;i<16;++i) z[i]=dot(f.A[i],u,m)+dot(f.B[i],h,f.n);
  return (f.n+16)*UP(m)+16*UP(f.n)+triangle(f.n); }

// The formula after one more input, number r by falling value, from that before it. A thread takes one value or bend of the new formula at a time and follows its share through the old one.
// x keeps the share in every bend and unit. In the network that chose, what bends that go become is known, and their argument is taken off it.
template<int K> __device__ __forceinline__ int compose(const Form<K>&f,const float(*R)[16],const float*a,const Choice<K>&c,Spare<K>&s,bool chose,int r,int m,int at,float*x,float*A,float*W){
  const int N=f.n+16,up= at>=m||at==r?-1:at-(at>r); int ops=0,have=0; u8 on[K]; UN for(int i=0;i<16;++i) A[i]=0; UN for(int i=0;i<K;++i) W[i]=0; if(at>=m && at<12 || at>=12+c.n){ for(int j=0;j<N;++j) x[j]=0; return 0; }
  for(int j=0;j<N;++j){ const int g= j<f.n?c.old[j]:c.fresh[j-f.n]; x[j]=0; if(!g) continue; const float*L= j<f.n?f.W[j]:f.A[j-f.n],*H= j<f.n?f.G[j]:f.B[j-f.n]; float t= up>=0?L[up]:at==r&&j>=f.n?a[j-f.n]:0.f;
    for(int i=0;i<have;++i) t+=H[on[i]]*x[on[i]]; ops+=have; if(g==1) x[j]=t; else if(g<64){ W[g-2]=t; x[j]= at==12+g-2; } else if(chose){ x[j]=s.x[g-64][at]; s.x[g-64][at]-=s.on[g-64]*t; ++ops; } else{ x[j]=s.x[g-64][at]+s.on[g-64]*t; ++ops; }
    if(j<f.n && x[j]!=0) on[have++]=j; }
  for(int u=0;u<16;++u) if(x[f.n+u]!=0){ UN for(int i=0;i<16;++i) A[i]+=R[i][u]*x[f.n+u]; ops+=16; }
  return ops; }
template<int K> __device__ __forceinline__ void store(Form<K>&to,int at,const float*A,const float*W){ if(at<12){ UN for(int i=0;i<16;++i) to.A[i][at]=A[i]; UN for(int i=0;i<K;++i) to.W[i][at]=W[i]; } else if(at<12+K){ UN for(int i=0;i<16;++i) to.B[i][at-12]=A[i]; UN for(int i=0;i<K;++i) to.G[i][at-12]=W[i]; } }

// One more input for all groups of networks. tree: for every order after it the order before it, and the newest input's number by falling value. Tables of a class k: first point,
// rounds of 32 points, sorted values V, lines Q that are orthonormal there and the map T from these to values. metric: what a miss in two units is worth later on. tiny: news that counts as none.
// noise: square of that on the weights of copies. A bend that goes moves with its average on-share in them and not by its switch, and the bends in its place move too.
template<int K,int M>
__global__ void grow(const Net*nets,const float*metric,const Form<K>*from,int before,Form<K>*to,int after,const int2*tree,const int*first,const int*rounds,const float*V,const float*Q,const float*T,float tiny,float noise,Choice<K>*choice,Spare<K>*spare,u64*work){
  constexpr int J=K+16,JB=J/4,MB=(M+3)/4,TILES=JB*(JB+1)/2+MB*JB,OWN=(TILES+31)/32;
  __shared__ __align__(16) Form<K> f; __shared__ __align__(16) float RR[16][16],aa[16],S[J][J],Sv[J][4*MB],size[J],score[J]; __shared__ __align__(16) Choice<K> c; __shared__ __align__(16) Spare<K> s; __shared__ u8 who[J],gone[16],state[J]; __shared__ bool fit[J]; __shared__ int on[J]; __shared__ float blur;
  __shared__ __align__(16) union{ struct{ float h[32][J],q[32][4*MB]; } p; float E[J][J]; float L[J][K]; } w;
  const int q=threadIdx.x,g=blockIdx.x,o=g/(M+1),k=g%(M+1),r=tree[o].y,R=rounds[k]; const Net&net=nets[blockIdx.y]; const float per=1.f/(32*R); int ops=0;
  copy(f,from[(size_t)blockIdx.y*before+tree[o].x*M+k-(r<k)]); for(int i=q;i<256;i+=32) ((float*)RR)[i]=((const float*)net.r)[i]; if(q<16) aa[q]=net.a[q]; V+=(size_t)first[k]*4*MB; Q+=(size_t)first[k]*4*MB; metric+=(size_t)blockIdx.y*256; SYNC
  const int N=f.n+16;
  auto at=[&](int t,float*h,float*z){ __align__(16) float v[4*MB],u[12]; UN for(int i=0;i<MB;++i) ((float4*)v)[i]=((const float4*)V)[(32*t+q)*MB+i]; UN for(int i=0;i<12;++i) u[i]= i<M-1?v[i+(i>=r)]:0.f; UN for(int i=0;i<J;++i) h[i]=0; ops+=16+drive(f,M-1,u,h,z); UN for(int i=0;i<16;++i) z[i]+=aa[i]*v[r]; };
  // How often is every bend and every unit on?
  int mine[2]={0,0}; for(int t=0;t<R;++t){ __align__(16) float h[J]; float z[16]; at(t,h,z); for(int j=0;j<N;++j){ const u32 b=__ballot_sync(ALL,(j<f.n?h[j]:z[j-f.n])>0); if((j&31)==q) mine[j>>5]+=__popc(b); } }
  UN for(int i=0;i<2;++i) if(q+32*i<N){ const int x=mine[i]; on[q+32*i]=x; state[q+32*i]= x==0?0:x==32*R?1:2; }
  SYNC
  int all=0; for(int j=0;j<N;++j) all+=state[j]==2; const int n=all<K?all:K,D=all-n;
  if(D){ // More are undecided than fit. Products of all pairs of bends, and of bends and lines.
    int ta[OWN],tb[OWN]; { int t=0,i=0; UN for(int x=0;x<OWN;++x) ta[x]=-1; for(int a=0;a<JB;++a) for(int b=a;b<JB;++b,++t) if((t&31)==q){ ta[i]=a; tb[i++]=b; } for(int a=0;a<MB;++a) for(int b=0;b<JB;++b,++t) if((t&31)==q){ ta[i]=JB+a; tb[i++]=b; } }
    float e[OWN][16]; UN for(int i=0;i<OWN;++i) UN for(int j=0;j<16;++j) e[i][j]=0; int both[16]; UN for(int i=0;i<16;++i) both[i]=0;
    for(int t=0;t<R;++t){ __align__(16) float h[J]; float z[16]; at(t,h,z); for(int i=0;i<J;++i) w.p.h[q][i]= i<f.n?h[i]:i<N?fmaxf(z[i-f.n],0.f):0.f; UN for(int i=0;i<4*MB;++i) w.p.q[q][i]=Q[(32*t+q)*4*MB+i];
      SYNC
      if(q<16) for(int p=0;p<32;++p) if(w.p.h[p][f.n+q]>0) UN for(int i=0;i<16;++i) both[i]+=w.p.h[p][f.n+i]>0;
      UN for(int x=0;x<OWN;++x) if(ta[x]>=0){ ops+=32*16; for(int p=0;p<32;++p){ const float4 a= ta[x]<JB?((float4*)w.p.h[p])[ta[x]]:((float4*)w.p.q[p])[ta[x]-JB],b=((float4*)w.p.h[p])[tb[x]]; const float y[4]={a.x,a.y,a.z,a.w}; UN for(int i=0;i<4;++i){ e[x][4*i]+=y[i]*b.x; e[x][4*i+1]+=y[i]*b.y; e[x][4*i+2]+=y[i]*b.z; e[x][4*i+3]+=y[i]*b.w; } } }
      SYNC }
    UN for(int x=0;x<OWN;++x) if(ta[x]>=0){ ops+=16; UN for(int a=0;a<4;++a) UN for(int b=0;b<4;++b){ const float y=e[x][4*a+b]*per; if(ta[x]<JB){ S[4*ta[x]+a][4*tb[x]+b]=y; S[4*tb[x]+b][4*ta[x]+a]=y; } else Sv[4*tb[x]+b][4*(ta[x]-JB)+a]=y; } }
    SYNC
    // What a miss in every bend is worth: through the units it drives, and through later bends.
    for(int j=q;j<J;j+=32) size[j]=S[j][j];
    if(q<16) UN for(int i=0;i<16;++i) w.E[q][i]=metric[16*q+i]*(both[i]*per);
    SYNC
    if(!q){ float y=0; UN for(int u=0;u<16;++u) y+=size[f.n+u]; blur=noise*y; }  // what noise on the weights adds to the square of an argument
    SYNC
    { float worth=0; if(q<f.n){ __align__(16) float b[16]; UN for(int i=0;i<16;++i) b[i]=f.B[i][q]; UN for(int i=0;i<16;++i) worth+=b[i]*dot(w.E[i],b,16); ops+=272; }
      for(int j=f.n-1;j>0;--j){ const float y=__shfl_sync(ALL,worth,j); if(q<j){ worth+=f.G[j][q]*f.G[j][q]*y*(on[j]*per); ops+=4; } }
      if(q<f.n) score[q]=worth; SYNC if(q<16){ score[f.n+q]=metric[17*q]; ops+=32; } }
    // Lines taken out of the products, then elimination in order of birth: what is left of each bend is its news.
    for(int i=q;i<N;i+=32) for(int j=i&~3;j<J;j+=4){ float4 y=*(float4*)&S[i][j]; UN for(int x=0;x<4;++x) ((float*)&y)[x]-=dot(Sv[i],Sv[j+x],4*MB); *(float4*)&w.E[i][j]=y; ops+=16*MB; }
    SYNC
    for(int i=q;i<N;i+=32) for(int j=0;j<N;++j) S[i][j]= j>=i?w.E[i][j]:w.E[j][i];
    SYNC
    for(int x=0;x<N;++x){ const float p=w.E[x][x]; const bool ok=p>tiny*size[x]; const float inv=ok?1/p:0.f; if(q==(x&31)){ const float e=on[x]*per; score[x]= state[x]<2?-1.f:score[x]*((ok?p:0.f)+blur*e*(1-e)); ops+=4; } if(ok) for(int i=q;i<N;i+=32) if(i>x){ const int j=i&~3; add(&w.E[i][j],-w.E[x][i]*inv,&w.E[x][j],N-j); ops+=1+UP(N-j); } SYNC }
    // The K whose news is worth most stay. Of these no more serve to replace the others than half the points allow.
    for(int j=q;j<N;j+=32){ int above=0; for(int i=0;i<N;++i) above+=score[i]>score[j] || (score[i]==score[j] && i<j); fit[j]=above<16*R-M; if(state[j]==2 && above>=K) state[j]=3; }
    SYNC }
  for(int j=q;j<K+16;j+=32) ((u8*)&c)[j]=0;
  SYNC
  for(int j=q;j<N;j+=32){ int a=0,b=0; for(int i=0;i<j;++i){ a+=state[i]==2; b+=state[i]==3; } const u8 x= state[j]<2?state[j]:state[j]==2?2+a:64+b; if(x>=64) gone[b]=j; else if(x>1) who[a]=j; if(j<f.n) c.old[j]=x; else c.fresh[j-f.n]=x; } if(!q) c.n=n;
  SYNC
  if(D){ // Every bend that goes, by lines and by the bends that stay and were born before it. One triangular system, the rows of those that stay first.
    for(int i=q;i<K+D;i+=32){ const int a= i<K?who[i]:gone[i-K]; for(int j=0;j<K;++j) w.L[i][j]= i<K || who[j]<a ? S[a][who[j]] : 0.f; }
    SYNC
    for(int j=0;j<K;++j){ __align__(16) float y[K]; const float d=tiny*size[who[j]]; float p=w.L[j][j]+d+blur*(on[who[j]]*per); UN for(int x=0;x<K;++x) y[x]= x<j?w.L[j][x]:0.f; for(int x=0;x<j;++x) p-=y[x]*y[x]; const float inv= p>d && fit[who[j]]?rsqrtf(p):0.f; if(!q) ops+=j+3;
      for(int i=q;i<K+D;i+=32) if(i>j && (i<K || who[j]<gone[i-K])){ w.L[i][j]=(w.L[i][j]-dot(w.L[i],y,j))*inv; ops+=1+UP(j); }
      SYNC
      if(q==(j&31)) w.L[j][j]=inv;
      SYNC }
    if(q<D){ __align__(16) float y[K],b[12]; for(int j=0;j<K;++j) y[j]=w.L[K+q][j]; for(int j=K-1;j>=0;--j){ y[j]*=w.L[j][j]; for(int x=0;x<j;++x) y[x]-=y[j]*w.L[j][x]; ops+=1+j; }
      UN for(int i=0;i<12;++i) b[i]= i<4*MB?Sv[gone[q]][i]:0.f; for(int j=0;j<K;++j) add(b,-y[j],Sv[who[j]],4*MB); ops+=K*4*MB+M*M; s.on[q]=on[gone[q]]*per;
      UN for(int i=0;i<12;++i){ float e=0; if(i<M) UN for(int j=0;j<M;++j) e+=T[k*144+12*i+j]*b[j]; s.x[q][i]=e; } for(int j=0;j<K;++j) s.x[q][12+j]=y[j]; }
    SYNC }
  Form<K>&out=to[(size_t)blockIdx.y*after+g]; if(!q) out.n=n;
  for(int i=q;i<12+K;i+=32){ float x[J],A[16],W[K]; ops+=compose(f,RR,aa,c,s,true,r,M,i,x,A,W); store(out,i,A,W); }
  if(choice){ SYNC copy(choice[g],c); if(D) copy(spare[g],s); }
  count(work,ops);
}

// Weight of a right answer by a step .02 x the scores' spread wide that leaves straight and curved functions alone, and its slope in the gap.
__device__ __forceinline__ float width(float sum,float sq){ return .02f*sqrtf(fmaxf(sq-.1f*sum*sum,0.f)/9)+1e-9f; }
__device__ __forceinline__ float rise(float g){ return normcdff(g)+g*expf(-.5f*g*g)*.1994711f; }
__device__ __forceinline__ float slope(float g){ return expf(-.5f*g*g)*(.3989423f+.1994711f*(1-g*g)); }

// The last input. A block takes a path: an order and a class of nine inputs, a thread a point of nine values and X last inputs. ends: for every path of a list the places of its two largest, its set of points and its weight.
// out: for every path the share of right answers, by sign and by the step. With back also the slopes of the second in the formulas, and in the input and output weights, for all paths by weight.
struct End{ int one,two,set; float weight; };
template<int K,int X>
__global__ void finish(const Net*nets,const int*which,const End*ends,int paths,const Form<K>*from,const int*first,const int*rounds,const float4*V,const float*xs,const float*weight,float2*out,Form<K>*back,Net*slopes,u64*work){
  __shared__ __align__(16) Form<K> f; __shared__ __align__(16) float O[10][16],aa[16],Oo[10][16],ao[16],u[32][12],h[32][K],Z[32][16],H[32][K],W[K][12],G[K][K]; __shared__ bool any[32];
  const int q=threadIdx.x,T=blockDim.x,y=blockIdx.y; const size_t g=(size_t)y*paths+blockIdx.x; const End me=ends[(size_t)(which?which[y]:0)*paths+blockIdx.x]; const Net&net=nets[y];
  copy(f,from[g]); for(int i=q;i<160;i+=T){ ((float*)O)[i]=((const float*)net.o)[i]; ((float*)Oo)[i]=0; } if(q<16){ aa[q]=net.a[q]; ao[q]=0; } for(int i=q;i<K*3;i+=T) ((float4*)W)[i]=make_float4(0,0,0,0); for(int i=q;i<K*K/4;i+=T) ((float4*)G)[i]=make_float4(0,0,0,0);
  SYNC
  const int R=rounds[me.set]; float hard=0,soft=0; int ops=0; __align__(16) float A[12],B[K]; UN for(int i=0;i<12;++i) A[i]=0; UN for(int i=0;i<K;++i) B[i]=0;
  for(int b=0;b<R;++b){ const int p=first[me.set]+T*b+q; float z0[16],d[16]; bool some=false; UN for(int i=0;i<3;++i) ((float4*)u[q])[i]=V[3*p+i]; UN for(int i=0;i<K;++i) h[q][i]=0; UN for(int i=0;i<16;++i) d[i]=0;
    ops+=drive(f,9,u[q],h[q],z0)+X*220;
    for(int j=0;j<X;++j){ const float x=xs[p*X+j]; __align__(16) float z[16]; UN for(int i=0;i<16;++i) z[i]=fmaxf(z0[i]+aa[i]*x,0.f);
      const int a= x>u[q][0]?me.one:x>u[q][1]?9:me.two; int c=0; float own=0,top=-1e30f,all=0,sq=0; UN for(int i=0;i<10;++i){ const float e=dot(O[i],z,16); if(i==a) own=e; else if(e>top){ top=e; c=i; } all+=e; sq+=e*e; }
      const float s=1/width(all,sq),gap=(own-top)*s; if(gap>0) hard+=weight[p]; soft+=weight[p]*rise(gap);
      if(back && fabsf(gap)<4.5f){ const float e=me.weight*weight[p]*slope(gap)*s; some=true; ops+=85; UN for(int i=0;i<16;++i) if(z[i]>0){ const float y=e*(O[a][i]-O[c][i]); d[i]+=y; atomicAdd(&Oo[a][i],e*z[i]); atomicAdd(&Oo[c][i],-e*z[i]); atomicAdd(&ao[i],y*x); } } }
    if(back){ any[q]=some; if(some){ UN for(int i=0;i<16;++i) Z[q][i]=d[i]; __align__(16) float e[K]; UN for(int i=0;i<K;++i) e[i]=0; UN for(int i=0;i<16;++i) add(e,d[i],f.B[i],f.n); ops+=16*UP(f.n); for(int j=f.n-1;j>=0;--j) if(h[q][j]>0){ add(e,e[j],f.G[j],j); ops+=UP(j); } else e[j]=0; UN for(int i=0;i<K;++i) H[q][i]=e[i]; }
      SYNC
      for(int p=0;p<T;++p) if(any[p]){ if(q<16){ add(A,Z[p][q],u[p],12); add(B,Z[p][q],h[p],f.n); ops+=12+UP(f.n); } for(int j=q;j<f.n;j+=T) if(H[p][j]!=0){ add(W[j],H[p][j],u[p],12); add(G[j],H[p][j],h[p],j); ops+=12+UP(j); } }
      SYNC } }
  hard=sum(hard); soft=sum(soft); if(!q) out[g]=make_float2(hard,soft);
  if(back){ Form<K>&to=back[g]; if(q<16){ UN for(int i=0;i<12;++i) to.A[q][i]=A[i]; UN for(int i=0;i<K;++i) to.B[q][i]= i<f.n?B[i]:0.f; } for(int i=q;i<K*3;i+=T) ((float4*)to.W)[i]=((float4*)W)[i]; for(int i=q;i<K*K/4;i+=T) ((float4*)to.G)[i]=((float4*)G)[i];
    Net&s=slopes[y]; for(int i=q;i<160;i+=T) atomicAdd((float*)s.o+i,((float*)Oo)[i]); if(q<16) atomicAdd(s.a+q,ao[q]); }
  count(work,ops);
}

// Copies of a network take one more input. The network chose, a copy follows by algebra alone. tree: for every group of a list its number among the network's, and the group before it in the list.
// rank: of the newest input in every order of the network. share: what every value and bend after the input adds to every bend and unit, for the way back.
template<int K,int M>
__global__ void follow(const Net*nets,const int*which,const int2*tree,int groups,const int*rank,const Form<K>*from,int before,Form<K>*to,const Choice<K>*choice,const Spare<K>*spare,float*share,u64*work){
  __shared__ __align__(16) Form<K> f; __shared__ __align__(16) float RR[16][16],aa[16]; __shared__ __align__(16) Choice<K> c; __shared__ __align__(16) Spare<K> s;
  const int q=threadIdx.x,g=blockIdx.x,y=blockIdx.y; const int2 me=tree[(size_t)which[y]*groups+g]; if(me.x<0) return; const int r=rank[me.x/(M+1)]; const size_t at=(size_t)y*groups+g;
  copy(f,from[(size_t)y*before+me.y]); copy(c,choice[me.x]); copy(s,spare[me.x]); for(int i=q;i<256;i+=32) ((float*)RR)[i]=((const float*)nets[y].r)[i]; if(q<16) aa[q]=nets[y].a[q]; SYNC
  Form<K>&out=to[at]; if(!q) out.n=c.n; int ops=0;
  for(int i=q;i<12+K;i+=32){ float x[K+16],A[16],W[K]; ops+=compose(f,RR,aa,c,s,false,r,M,i,x,A,W); store(out,i,A,W); if(share) for(int j=0;j<f.n+16;++j) share[(at*(K+16)+j)*(12+K)+i]=x[j]; }
  count(work,ops);
}

// The same backwards: from slopes in the formulas after the input to slopes in those before it and in the weights.
template<int K,int M>
__global__ void back(const Net*nets,const int*which,const int2*tree,int groups,const int*rank,const Form<K>*from,int before,const Form<K>*done,Form<K>*to,Net*slopes,const Choice<K>*choice,const Spare<K>*spare,const float*share,u64*work){
  constexpr int J=K+16,C=12+K; __shared__ __align__(16) Form<K> f,b; __shared__ __align__(16) float RR[16][16]; __shared__ __align__(16) Choice<K> c; __shared__ float on[16]; __shared__ __align__(16) float X[J][C],Y[J][C];
  const int q=threadIdx.x,g=blockIdx.x,y=blockIdx.y; const int2 me=tree[(size_t)which[y]*groups+g]; if(me.x<0) return; const int r=rank[me.x/(M+1)]; const size_t at=(size_t)y*groups+g,up=(size_t)y*before+me.y;
  copy(f,from[up]); copy(b,done[at]); copy(c,choice[me.x]); for(int i=q;i<256;i+=32) ((float*)RR)[i]=((const float*)nets[y].r)[i]; if(q<16) on[q]=spare[me.x].on[q]; for(int i=q;i<J*C/4;i+=32) ((float4*)X)[i]=((const float4*)(share+at*J*C))[i]; SYNC
  const int N=f.n+16; int ops=0;
  // A share in the slopes of every argument, from the units down to the oldest bend.
  for(int i=q;i<C;i+=32){ const bool none= i>=M && i<12 || i>=12+c.n;
    for(int j=N-1;j>=0;--j){ const int e= j<f.n?c.old[j]:c.fresh[j-f.n]; float t=0; if(!none && e){ if(e>1 && e<64) t= i<12?b.W[e-2][i]:b.G[e-2][i-12]; else{ if(j>=f.n){ UN for(int l=0;l<16;++l) t+=RR[l][j-f.n]*(i<12?b.A[l][i]:b.B[l][i-12]); ops+=16; } for(int l= j<f.n?j+1:N;l<N;++l) if(Y[l][i]!=0){ t+=(l<f.n?f.G[l][j]:f.B[l-f.n][j])*Y[l][i]; ++ops; } if(e>=64){ t*=on[e-64]; ++ops; } } } Y[j][i]=t; } }
  SYNC
  Form<K>&d=to[up]; Net&w=slopes[y]; const int E=12+UP(c.n);
  for(int j=q;j<N;j+=32){ const int e= j<f.n?c.old[j]:c.fresh[j-f.n]; if(!e) continue; float*L= j<f.n?d.W[j]:d.A[j-f.n],*H= j<f.n?d.G[j]:d.B[j-f.n]; UN for(int i=0;i<12;++i) if(i<M && i!=r && Y[j][i]!=0) atomicAdd(L+i-(i>r),Y[j][i]); if(j>=f.n) atomicAdd(w.a+j-f.n,Y[j][r]);
    for(int l=0;l<f.n && l<j;++l) if(const int k=c.old[l]){ const bool keeps= k>1 && k<64; const float t= keeps?Y[j][12+k-2]:dot(Y[j],X[l],E); if(!keeps) ops+=E; if(t!=0) atomicAdd(H+l,t); } }
  if(q<16) for(int u=0;u<16;++u) if(const int k=c.fresh[u]){ const bool keeps= k>1 && k<64; const float t= keeps?b.B[q][k-2]:dot(b.A[q],X[f.n+u],12)+dot(b.B[q],X[f.n+u]+12,c.n); if(!keeps) ops+=E; atomicAdd(&w.r[q][u],t); }
  count(work,ops);
}
