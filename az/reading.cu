// Kernel of az/reading.py. A thread follows lines. On a line nine inputs stay, and the later of two that tie, at place B, moves away from the other, down and up.
// Between two flips of a switch every argument, score and lead is straight. Given what the units hold when it comes, 16 numbers a line, the network is not run before. work counts products, quotients and roots as one, exponentials and normal integrals as ten.
#define UN _Pragma("unroll")
typedef unsigned int u32; typedef long long i64; typedef unsigned long long u64;
struct Net{ float a[16],r[16][16],o[10][16]; };
struct Line{ float x[10],reach[2],mass,weight; int place,right; };  // how far the window reaches down and up, its mass, and the right answers there, one byte each
template<bool SLOPES>
__global__ void follow(const Net*nets,const int*which,const Line*lines,const float*given,int n,float step,u64*wrong,u64*slopes,u64*work){
  __shared__ Net w; const int q=threadIdx.x,me=blockIdx.y; for(int i=q;i<432;i+=128) ((float*)&w)[i]=((const float*)(nets+me))[i]; __syncthreads();
  lines+= which?(size_t)which[me]*n:0; float G[SLOPES?432:1]={}; i64 c=0,sum=0;
  for(int p=blockIdx.x*128+q;p<n;p+=gridDim.x*128){ const Line L=lines[p]; const int B=L.place; float z0[10][16],v0[10][16],s0[10],e0[10],wide=0,good=0; u32 on0[10];
    // The tie. z are the arguments of the units after every input, s the scores, v and e their slopes in the input that moves.
    for(int t=given?B:0;t<10;++t){ UN for(int i=0;i<16;++i) z0[t][i]=w.a[i]*L.x[t]; if(t){ float h[16]; UN for(int j=0;j<16;++j) h[j]= given&&t==B?given[16*(size_t)p+j]:fmaxf(z0[t-1][j],0.f); UN for(int i=0;i<16;++i){ float y=z0[t][i]; UN for(int j=0;j<16;++j) y+=w.r[i][j]*h[j]; z0[t][i]=y; } } u32 m=0; UN for(int i=0;i<16;++i) m|=(u32)(z0[t][i]>0)<<i; on0[t]=m; }
    auto scores=[&](const float*z,u32 on,float*s){ float h[16]; UN for(int j=0;j<16;++j) h[j]= on>>j&1?z[j]:0.f; UN for(int k=0;k<10;++k){ float y=0; UN for(int j=0;j<16;++j) y+=w.o[k][j]*h[j]; s[k]=y; } c+=160; };
    auto lean=[&](int t,float(*v)[16],const u32*on,float*e){ for(;t<9;++t){ float h[16]; UN for(int j=0;j<16;++j) h[j]= on[t]>>j&1?v[t][j]:0.f; UN for(int i=0;i<16;++i){ float y=0; UN for(int j=0;j<16;++j) y+=w.r[i][j]*h[j]; v[t+1][i]=y; } c+=256; } scores(v[9],on[9],e); };
    c+= given?272*(10-B):2464; scores(z0[9],on0[9],s0); UN for(int i=0;i<16;++i) v0[B][i]=w.a[i]; lean(B,v0,on0,e0);
    if(SLOPES){ float a=0,b=0; UN for(int k=0;k<10;++k){ a+=s0[k]; b+=s0[k]*s0[k]; } wide=step*sqrtf(fmaxf(b-.1f*a*a,0.f))+1e-9f; c+=14; }
    for(int side=0;side<2;++side){ const int r=L.right>>8*side&255; const float end=L.reach[side],y=L.x[B]; float z[10][16],v[10][16],s[10],e[10],at=0,open=-1; u32 on[10]; auto spot=[&](float x){ return side?y+x:y-x; };
      for(int t=B;t<10;++t){ on[t]=on0[t]; UN for(int i=0;i<16;++i){ z[t][i]=z0[t][i]; v[t][i]= side?v0[t][i]:-v0[t][i]; } } UN for(int k=0;k<10;++k){ s[k]=s0[k]; e[k]= side?e0[k]:-e0[k]; }
      auto close=[&](float x){ if(open>=0){ good+=fabsf(normcdff(spot(x))-normcdff(spot(open))); c+=20; } open=-1; };  // the network is right from open on
      // Slopes of a smooth step in the lead over the strongest rival k, straight from x0 to x1 of a piece. The step is a polynomial that leaves cubics alone, three Gauss points are exact.
      auto turn=[&](float x0,float x1,int k){ const float m=s[r]-s[k],g=e[r]-e[k]; if(g!=0){ const float i=1/g,a=(-wide-m)*i,b=(wide-m)*i; c+=3; x0=fmaxf(x0,fminf(a,b)); x1=fminf(x1,fmaxf(a,b)); } else if(fabsf(m)>=wide) return; if(x1<=x0) return;
        const float half=.5f*(x1-x0),mid=.5f*(x1+x0),f=L.weight*half/wide*.0207796f; float a=0,b=0; UN for(int j=-1;j<2;++j){ const float x=mid+j*.7745967f*half,t=(m+g*x)/wide,u=t*t,d=spot(at+x),y=(3+u*(7*u-10))*(j?5.f:8.f)*expf(-.5f*d*d); a+=y; b+=y*x; } a*=f; b*=f; c+=5+3*22+2;
        float l[16],h[16]; UN for(int i=0;i<16;++i){ const bool o=on[9]>>i&1; h[i]= o?a*z[9][i]+b*v[9][i]:0.f; l[i]= o?w.o[r][i]-w.o[k][i]:0.f; G[272+16*r+i]+=h[i]; G[272+16*k+i]-=h[i]; } c+=32;
        for(int t=9;;--t){ const float x= t==B?(side?a*spot(at)+b:a*spot(at)-b):a*L.x[t]; UN for(int i=0;i<16;++i) G[i]+=l[i]*x; c+=17; if(!t) break; const bool moves=t>B; const u32 m= moves?on[t-1]:on0[t-1];
          UN for(int j=0;j<16;++j) h[j]= m>>j&1?(moves?a*z[t-1][j]+b*v[t-1][j]:a*z0[t-1][j]):0.f; float y[16]; UN for(int j=0;j<16;++j) y[j]=0; UN for(int i=0;i<16;++i) UN for(int j=0;j<16;++j){ G[16+16*i+j]+=l[i]*h[j]; y[j]+=w.r[i][j]*l[i]; } UN for(int j=0;j<16;++j) l[j]= m>>j&1?y[j]:0.f; c+= moves?544:528; } };
      for(;;){ float d=end-at; int ft=-1,fi=0; for(int t=B;t<10;++t) UN for(int i=0;i<16;++i) if(on[t]>>i&1?v[t][i]<0:v[t][i]>0){ const float x=fmaxf(-z[t][i]/v[t][i],0.f); ++c; if(x<d){ d=x; ft=t; fi=i; } }  // the piece from at to the next flip
        float from=0,to=d; bool lost=false,near=true,all=true; UN for(int k=0;k<10;++k) if(k!=r){ const float m=s[r]-s[k],g=e[r]-e[k],m1=m+g*d; if(m<=0&&m1<=0) lost|= m<0||m1<0||k<r; else if(m<0||m1<0){ const float x=-m/g; ++c; if(g>0) from=fmaxf(from,x); else to=fminf(to,x); } near&= !(m<-wide&&m1<-wide); all&= m>wide&&m1>wide; } c+=9;
        if(lost||to<=from) close(at); else{ if(from>0){ close(at); open=at+from; } else if(open<0) open=at; if(to<d) close(at+to); }
        if(SLOPES && near && !all){ int k=-1; UN for(int j=0;j<10;++j) if(j!=r && (k<0||s[j]>s[k]||s[j]==s[k]&&e[j]>e[k])) k=j;
          for(float x=0;;){ float next=d; int j1=-1; UN for(int j=0;j<10;++j) if(j!=r && e[j]>e[k]){ const float a=(s[k]-s[j])/(e[j]-e[k]); ++c; if(a>x&&a<next){ next=a; j1=j; } } turn(x,next,k); if(j1<0) break; x=next; k=j1; } }
        if(ft<0){ close(end); break; }
        at+=d; for(int t=B;t<10;++t) UN for(int i=0;i<16;++i) z[t][i]+=d*v[t][i]; UN for(int k=0;k<10;++k) s[k]+=d*e[k]; c+=16*(10-B)+10; z[ft][fi]=0; on[ft]^=1u<<fi; lean(ft,v,on,e); } }
    sum+=(i64)((double)(L.weight*(L.mass-good))*(1ll<<52)); ++c; }
  auto add=[&](i64 x,u64*to){ UN for(int i=16;i;i>>=1) x+=__shfl_xor_sync(~0u,x,i); if(!(q&31)) atomicAdd(to,(u64)x); }; add(sum,wrong+me); add(c,work);
  if(SLOPES) for(int k=0;k<432;++k) add((i64)((double)G[k]*(1ll<<40)),slopes+432*(size_t)me+k); }
