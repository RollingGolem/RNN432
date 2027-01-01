// Kernels of az/reading.py and az/note.py. A column of the grid is one network, a row one piece of work.
// A group's curves are stored as [term][unit], multiplied by the recurrent weights. A1 and B1 are the floats one network takes in A and B.
#define UN _Pragma("unroll")
#define SYNC __syncthreads();
struct Net{ float a[16],r[16][16],o[10][16]; };
__device__ __forceinline__ int whole(float v){ return __float_as_int(v); }
template<int L> __device__ __forceinline__ void take(const float4*P,float*v){ UN for(int i=0;i<L;++i){ const float4 q=P[i]; v[4*i]=q.x; v[4*i+1]=q.y; v[4*i+2]=q.z; v[4*i+3]=q.w; } }

// Curves after one more input. A point holds E0 terms before, the input, E1 weights of the terms after, and how far its groups before and after lie
// from those of a way. Points of one group after stand together, and so do those of one group before. A lane is one unit of G ways, a block 2 G ways.
template<int E0,int E1,int G,bool ADD>
__global__ void push(const Net*W,const float*A,size_t A1,float*B,size_t B1,const int2*way,const int3*item,const float4*P){
  __shared__ float S[2*G][E1][16];
  constexpr int L=(E0+E1+6)/4; const int u=threadIdx.x&15,half=(threadIdx.x>>4)*G; const int3 it=item[blockIdx.x]; W+=blockIdx.y; A+=blockIdx.y*A1; B+=blockIdx.y*B1;
  int2 w[G]; UN for(int g=0;g<G;++g) w[g]=way[it.x+half+g];
  const float a=W->a[u]; float r[16],C[G][E0],M[G][E1]; UN for(int j=0;j<16;++j) r[j]=W->r[u][j];
  UN for(int g=0;g<G;++g) UN for(int e=0;e<E1;++e) M[g][e]=0;
  int s=-1,d=-1; P+=(size_t)it.y*L;
  for(int p=0;;++p,P+=L){
    float v[4*L]; int s1=-1,d1=-1;
    if(p<it.z){ take<L>(P,v); s1=whole(v[E0+E1+1]); d1=whole(v[E0+E1+2]); }
    if(d1!=d){
      if(d>=0){
        UN for(int g=0;g<G;++g) UN for(int e=0;e<E1;++e){ S[half+g][e][u]=M[g][e]; M[g][e]=0; }
        SYNC
        UN for(int g=0;g<G;++g) if(w[g].x>=0){ float*o=B+(size_t)(w[g].x+d)*(16*E1)+u;
          UN for(int e=0;e<E1;++e){ float z=0; UN for(int j=0;j<16;++j) z+=r[j]*S[half+g][e][j]; if(ADD) atomicAdd(o+16*e,z); else o[16*e]=z; } }
        SYNC }
      if(d1<0) break;
      d=d1; }
    if(s1!=s){ s=s1; UN for(int g=0;g<G;++g){ const float*c=A+(size_t)(w[g].y+s)*(16*E0)+u; UN for(int e=0;e<E0;++e) C[g][e]=c[16*e]; } }
    UN for(int g=0;g<G;++g){ float z=a*v[E0]; UN for(int e=0;e<E0;++e) z+=C[g][e]*v[e]; z=fmaxf(z,0.f); UN for(int e=0;e<E1;++e) M[g][e]+=z*v[E0+1+e]; }
  }
}

// The reverse of push. D holds slopes in the curves after, before the recurrent weights. Adds slopes in the curves before to B and in the input weights to F.
template<int E0,int E1>
__global__ void pull(const Net*W,const float*A,size_t A1,const float*D,size_t D1,float*B,Net*F,const int2*way,const int3*item,const float4*P){
  constexpr int L=(E0+E1+6)/4; const int u=threadIdx.x&15; const int3 it=item[blockIdx.x]; W+=blockIdx.y; A+=blockIdx.y*A1; D+=blockIdx.y*D1; B+=blockIdx.y*A1; F+=blockIdx.y;
  const int2 w=way[it.x+(threadIdx.x>>4)]; if(w.x<0) return;
  const float a=W->a[u]; float f=0,C[E0],M[E0],T[E1]; UN for(int e=0;e<E0;++e) M[e]=0;
  int s=-1,d=-1; P+=(size_t)it.y*L;
  for(int p=0;;++p,P+=L){
    float v[4*L]; int s1=-1;
    if(p<it.z){ take<L>(P,v); s1=whole(v[E0+E1+1]); }
    if(s1!=s){
      if(s>=0){ float*o=B+(size_t)(w.y+s)*(16*E0)+u; UN for(int e=0;e<E0;++e){ atomicAdd(o+16*e,M[e]); M[e]=0; } }
      if(s1<0) break;
      s=s1; const float*c=A+(size_t)(w.y+s)*(16*E0)+u; UN for(int e=0;e<E0;++e) C[e]=c[16*e]; }
    const int d1=whole(v[E0+E1+2]); if(d1!=d){ d=d1; const float*c=D+(size_t)(w.x+d)*(16*E1)+u; UN for(int e=0;e<E1;++e) T[e]=c[16*e]; }
    float z=a*v[E0],b=0; UN for(int e=0;e<E0;++e) z+=C[e]*v[e];
    if(z>0){ UN for(int e=0;e<E1;++e) b+=T[e]*v[E0+1+e]; f+=b*v[E0]; UN for(int e=0;e<E0;++e) M[e]+=b*v[e]; }
  }
  atomicAdd(&F->a[u],f);
}

// Weight of a right answer by a step SOFT x the scores' spread wide that leaves straight and curved functions alone, and its slope in the gap.
constexpr float SOFT=.02f;
__device__ __forceinline__ float width(float sum,float sq){ return SOFT*sqrtf(fmaxf(sq-.1f*sum*sum,0.f)/9)+1e-9f; }
__device__ __forceinline__ float rise(float g){ return normcdff(g)+g*expf(-.5f*g*g)*.1994711f; }
__device__ __forceinline__ float slope(float g){ return expf(-.5f*g*g)*(.3989423f+.1994711f*(1-g*g)); }

// The last input. A point holds the terms before, the input, a weight, its group before, and whether the input ranks first (0), second (1) or lower (2).
// A way holds its group before and the right answer in each case. out gets the weight of right answers by sign and by the step.
template<int E,bool STEP>
__global__ void last(const Net*W,const float*A,size_t A1,const int4*way,const int3*item,const float4*P,float2*out,int ways){
  __shared__ float O[10][16],a[16];
  constexpr int L=(E+7)/4; const int3 it=item[blockIdx.x]; const int4 w=way[it.x]; W+=blockIdx.y; A+=blockIdx.y*A1; out+=(size_t)blockIdx.y*ways+it.x; float hard=0,soft=0; P+=(size_t)it.y*L;
  for(int i=threadIdx.x;i<160;i+=blockDim.x) O[i/16][i%16]=W->o[i/16][i%16];
  if(threadIdx.x<16) a[threadIdx.x]=W->a[threadIdx.x];
  SYNC
  for(int p=threadIdx.x;p<it.z;p+=blockDim.x){
    float v[4*L]; take<L>(P+(size_t)p*L,v); const float4*c=(const float4*)(A+(size_t)(w.x+whole(v[E+2]))*(16*E));
    float z[16]; UN for(int u=0;u<16;++u) z[u]=a[u]*v[E];
    UN for(int e=0;e<E;++e) UN for(int u=0;u<16;u+=4){ const float4 q=c[4*e+u/4]; z[u]+=q.x*v[e]; z[u+1]+=q.y*v[e]; z[u+2]+=q.z*v[e]; z[u+3]+=q.w*v[e]; }
    UN for(int u=0;u<16;++u) z[u]=fmaxf(z[u],0.f);
    const int t=whole(v[E+3]),y=t==0?w.y:t==1?w.z:w.w; float own=0,top=-1e30f,sum=0,sq=0;
    UN for(int o=0;o<10;++o){ float q=0; UN for(int u=0;u<16;++u) q+=O[o][u]*z[u]; if(o==y) own=q; else top=fmaxf(top,q); if(STEP){ sum+=q; sq+=q*q; } }
    if(own>top) hard+=v[E+1];
    if(STEP) soft+=v[E+1]*rise((own-top)/width(sum,sq));
  }
  UN for(int e=16;e;e>>=1){ hard+=__shfl_xor_sync(0xffffffffu,hard,e); if(STEP) soft+=__shfl_xor_sync(0xffffffffu,soft,e); }
  if(!(threadIdx.x&31)){ atomicAdd(&out->x,hard); if(STEP) atomicAdd(&out->y,soft); }
}

// The same by the step, with its slopes in the curves before (added to B) and in the input and output weights (added to F). A lane is one unit of every second point.
template<int E>
__global__ void tail(const Net*W,const float*A,size_t A1,float*B,Net*F,const int4*way,const int3*item,const float4*P,float*out){
  __shared__ float O[10][16],H[2][16],S[2][10];
  constexpr int L=(E+7)/4; const int u=threadIdx.x&15,half=threadIdx.x>>4; const int3 it=item[blockIdx.x]; const int4 w=way[it.x]; W+=blockIdx.y; A+=blockIdx.y*A1; B+=blockIdx.y*A1; F+=blockIdx.y;
  for(int o=half;o<10;o+=2) O[o][u]=W->o[o][u];
  const float a=W->a[u]; float soft=0,f=0,C[E],M[E],Q[10]; UN for(int e=0;e<E;++e) M[e]=C[e]=0; UN for(int o=0;o<10;++o) Q[o]=0;
  int s=-1; P+=(size_t)it.y*L;
  for(int p=half;p-half<it.z;p+=2){
    float v[4*L]; const bool on=p<it.z; if(on) take<L>(P+(size_t)p*L,v); else UN for(int i=0;i<4*L;++i) v[i]=0;
    if(on && whole(v[E+2])!=s){
      if(s>=0){ float*o=B+(size_t)(w.x+s)*(16*E)+u; UN for(int e=0;e<E;++e){ atomicAdd(o+16*e,M[e]); M[e]=0; } }
      s=whole(v[E+2]); const float*c=A+(size_t)(w.x+s)*(16*E)+u; UN for(int e=0;e<E;++e) C[e]=c[16*e]; }
    float z=a*v[E]; UN for(int e=0;e<E;++e) z+=C[e]*v[e];
    z=fmaxf(z,0.f); H[half][u]=z; SYNC
    if(u<10){ float q=0; UN for(int j=0;j<16;++j) q+=O[u][j]*H[half][j]; S[half][u]=q; } SYNC
    const int t=whole(v[E+3]),y=t==0?w.y:t==1?w.z:w.w; float own=0,top=-1e30f,sum=0,sq=0; int k=0;
    UN for(int o=0;o<10;++o){ const float q=S[half][o]; if(o==y) own=q; else if(q>top){ top=q; k=o; } sum+=q; sq+=q*q; }
    const float b=width(sum,sq),g=(own-top)/b,c=v[E+1]*slope(g)/b; if(!u) soft+=v[E+1]*rise(g);
    UN for(int o=0;o<10;++o) Q[o]+=(o==y?c:o==k?-c:0.f)*z;
    const float h=z>0?c*(O[y][u]-O[k][u]):0.f; f+=h*v[E]; UN for(int e=0;e<E;++e) M[e]+=h*v[e];
    SYNC
  }
  if(s>=0){ float*o=B+(size_t)(w.x+s)*(16*E)+u; UN for(int e=0;e<E;++e) atomicAdd(o+16*e,M[e]); }
  atomicAdd(&F->a[u],f); UN for(int o=0;o<10;++o) atomicAdd(&F->o[o][u],Q[o]);
  if(!u) atomicAdd(out+blockIdx.y,soft);
}

// Many curves of the same groups at chosen points, S[curve][point][unit]. at holds the group of each point and its place in P. A column of the grid is one curve.
template<int E>
__global__ void blend(const float*C,size_t C1,const int2*at,int n,const float4*P,float*S){
  constexpr int L=(E+7)/4; const int u=threadIdx.x&15; C+=blockIdx.y*C1; S+=(size_t)blockIdx.y*n*16; float c[E]; int g=-1;
  for(int i=64*blockIdx.x+(threadIdx.x>>4),end=min(n,64*(int)blockIdx.x+64);i<end;i+=2){
    const int2 q=at[i]; float v[4*L]; take<L>(P+(size_t)q.y*L,v);
    if(q.x!=g){ g=q.x; UN for(int e=0;e<E;++e) c[e]=C[(size_t)g*(16*E)+16*e+u]; }
    float z=0; UN for(int e=0;e<E;++e) z+=c[e]*v[e];
    S[(size_t)i*16+u]=z; }
}

// Right answers by the step for units Z[setting][point][unit] and output weights O[setting]. Leaves the slopes in Z, and adds those in O to G.
__global__ void answer(float*Z,int n,const float*Os,const int*right,const float*w,float*G,float*out){
  __shared__ float O[10][16],H[2][16],S[2][10]; const int u=threadIdx.x&15,half=threadIdx.x>>4,y0=blockIdx.y;
  Z+=(size_t)y0*n*16; Os+=160*y0; for(int o=half;o<10;o+=2) O[o][u]=Os[16*o+u];
  float soft=0,Q[10]; UN for(int o=0;o<10;++o) Q[o]=0;
  for(int i=64*blockIdx.x+half;i-half<min(n,64*(int)blockIdx.x+64);i+=2){
    const bool on=i<n; float z=on?fmaxf(Z[(size_t)i*16+u],0.f):0.f; H[half][u]=z; SYNC
    if(u<10){ float q=0; UN for(int j=0;j<16;++j) q+=O[u][j]*H[half][j]; S[half][u]=q; } SYNC
    const int y=on?right[i]:0; float own=0,top=-1e30f,sum=0,sq=0; int k=0;
    UN for(int o=0;o<10;++o){ const float q=S[half][o]; if(o==y) own=q; else if(q>top){ top=q; k=o; } sum+=q; sq+=q*q; }
    const float b=width(sum,sq),g=(own-top)/b,a=on?w[i]:0.f,c=a*slope(g)/b; if(!u) soft+=a*rise(g);
    UN for(int o=0;o<10;++o) Q[o]+=(o==y?c:o==k?-c:0.f)*z;
    if(on) Z[(size_t)i*16+u]=z>0?c*(O[y][u]-O[k][u]):0.f;
    SYNC }
  UN for(int o=0;o<10;++o) atomicAdd(G+160*y0+16*o+u,Q[o]);
  if(!u) atomicAdd(out+y0,soft);
}
