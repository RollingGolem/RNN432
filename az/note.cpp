// The costly loops of az/note.py: the fit's normal equations, and the coder.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
constexpr int WIDE=46, FAR=1<<15, SHIFT=31, PAD=2*SHIFT;
static inline int fit(int w){ return std::clamp(w,0,WIDE-1); }

// Widths of the laws for numbers z[n0][n1][n2] of known size. A width is base plus one part for each place along the axes in use.
// cost[width][size] is in bits. Parts of the axes follow each other in part.
static void widths(const int*z,const int*n,const int*use,const double*cost,int*base,int*part){
  const int N=n[0]*n[1]*n[2]; double all[WIDE]={}; int top=0;
  for(int i=0;i<N;++i) top=std::max(top,z[i]);
  constexpr int ROW=WIDE+2*PAD; static thread_local std::vector<double> row; row.resize((top+1)*(size_t)ROW); std::vector<char> seen(top+1);
  for(int i=0;i<N;++i){ double*r=&row[z[i]*(size_t)ROW]; if(!seen[z[i]]){ seen[z[i]]=1; for(int w=0;w<ROW;++w) r[w]=cost[fit(w-PAD)*(size_t)FAR+z[i]]; } for(int w=0;w<WIDE;++w) all[w]+=r[w+PAD]; }
  *base=std::min_element(all,all+WIDE)-all;
  int*p[3]={part,part+n[0],part+n[0]+n[1]}; std::fill(part,part+n[0]+n[1]+n[2],0);
  const int axes=use[0]+use[1]+use[2];
  for(int round=0;round<(axes>1?3:axes);++round) for(int a=0;a<3;++a) if(use[a]){
    std::vector<double> sum(n[a]*(2*SHIFT+1)); const int*q=z;
    for(int i=0;i<n[0];++i) for(int j=0;j<n[1];++j) for(int k=0;k<n[2];++k){
      const int at[3]={i,j,k}; int w=*base; for(int b=0;b<3;++b) if(b!=a) w+=p[b][at[b]];
      const double*r=&row[*q++*(size_t)ROW]+PAD-SHIFT+std::clamp(w,-SHIFT,WIDE-1+SHIFT); double*s=&sum[at[a]*(2*SHIFT+1)];
      for(int t=0;t<2*SHIFT+1;++t) s[t]+=r[t]; }
    for(int i=0;i<n[a];++i){ const double*s=&sum[i*(2*SHIFT+1)]; p[a][i]=std::min_element(s,s+2*SHIFT+1)-s-SHIFT; } }
}
extern "C" void note_widths(const int*z,const int*n,const int*use,const double*cost,int*base,int*part){ widths(z,n,use,cost,base,part); }

// Whole numbers near x, a cheaper one where it is nearly as near.
extern "C" void note_near(const double*x,const int*n,const int*use,const double*cost,double worth,int*out){
  const int N=n[0]*n[1]*n[2]; std::vector<int> z(N),part(n[0]+n[1]+n[2]); int base;
  for(int i=0;i<N;++i) out[i]=(int)std::nearbyint(x[i]);
  for(int round=0;round<2;++round){
    for(int i=0;i<N;++i) z[i]=std::min(std::abs(out[i]),FAR-1);
    widths(z.data(),n,use,cost,&base,part.data());
    for(int i=0,e=0;i<n[0];++i) for(int j=0;j<n[1];++j) for(int k=0;k<n[2];++k,++e){
      const double*c=cost+fit(base+part[i]+part[n[0]+j]+part[n[0]+n[1]+k])*(size_t)FAR; const int low=(int)std::trunc(x[e]),way[3]={0,low,low+(x[e]>0)-(x[e]<0)}; double best=INFINITY;
      for(int w:way){ const double d=x[e]-w,v=d*d+worth*c[std::min(std::abs(w),FAR-1)]; if(v<best){ best=v; out[e]=w; } } } }
}

// ---- Normal equations of the fit, sums over the slopes' components in closed form

typedef double V __attribute__((vector_size(64)));
constexpr int ROWS=8, COLS=24;  // a tile of the products
// Columns in panels of Z, samples in order within a panel: column c of sample t is at [c/Z][t][c%Z]. Kept between calls, for fresh memory is slow.
template<int Z> struct Panels{
  int n=0,width=0; std::vector<V> x;
  void fit(int m,int columns){ const int k=(columns+Z-1)/Z; if(m!=n||k!=width){ n=m; width=k; x.assign((size_t)n*width*Z/8,V{}); } }
  double&at(int t,int c){ return ((double*)x.data())[((size_t)(c/Z)*n+t)*Z+c%Z]; }
  const double*panel(int p) const{ return (const double*)x.data()+(size_t)p*n*Z; }
};
struct Table{ int stride=0; std::vector<double> x; double operator()(int i,int c) const{ return x[(size_t)i*stride+c]; } };
// out(i,j) = sum over samples of P_i Q_j
static void product(const Panels<ROWS>&P,const Panels<COLS>&Q,Table&out){
  const int n=P.n; out.stride=Q.width*COLS; out.x.resize((size_t)P.width*ROWS*out.stride);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<P.width;++i) for(int j=0;j<Q.width;++j){
    const double*p=P.panel(i); const V*q=(const V*)Q.panel(j); V s[ROWS][COLS/8]={};
    for(int t=0;t<n;++t,p+=ROWS,q+=COLS/8){
      #pragma GCC unroll 8
      for(int a=0;a<ROWS;++a){ const V b=p[a]-(V){};
        #pragma GCC unroll 3
        for(int c=0;c<COLS/8;++c) s[a][c]+=b*q[c]; } }
    for(int a=0;a<ROWS;++a) std::memcpy(&out.x[((size_t)i*ROWS+a)*out.stride+j*COLS],s[a],COLS*8); }
}

// Parameters z: folds w[F][q], places b, heights a, slope s[q], curvature h[q], rest[R] for the size, level. Samples y[n][q] of size[n][R], values v of weight one, slopes g[n][q] of weight two.
// Returns the squared miss, half its gradient d and its Gauss-Newton matrix H, means over samples.
extern "C" double note_normal(int F,int q,int R0,int n,const double*z,const double*y,const double*size,const double*v,const double*g,const double*one,const double*two,double*d,double*H){
  const double*w=z,*b=z+F*q,*a=b+F,*s=a+F,*h=s+q,*rest=h+q,level=rest[R0]; const int Fq=F*q,N=Fq+2*F+2*q+R0+1,pf=F*(F+1)/2,pq=q*(q+1)/2,ob=Fq,oa=ob+F,os=oa+F,oh=os+q,oe=oh+q,oc=oe+R0;
  std::vector<double> W(F*F),r0(F); for(int i=0;i<F;++i){ r0[i]=std::sqrt(1+b[i]*b[i]); for(int j=0;j<F;++j){ double x=0; for(int k=0;k<q;++k) x+=w[i*q+k]*w[j*q+k]; W[i*F+j]=x; } }
  // Every other sum is a product of these columns with themselves. Of values: C R (F each) y y2 (q each) size one. Of slopes: A B G (F each) y one.
  const int C=0,R=F,y1=2*F,y2=y1+q,e1=y2+q,c1=e1+R0,A=0,B=F,G=2*F,x1=3*F,i1=x1+q; static Panels<ROWS> P,Ay,By,U,S; static Panels<COLS> Y,Uc,Sc; static Table M,AU,BS,UU,SS;
  P.fit(n,pf); Y.fit(n,pq); Ay.fit(n,Fq); U.fit(n,c1+1); Uc.fit(n,c1+1); By.fit(n,Fq); S.fit(n,i1+1); Sc.fit(n,i1+1); double miss=0; std::fill(d,d+N,0);
  #pragma omp parallel for schedule(static) reduction(+:miss,d[:N])
  for(int t=0;t<n;++t){
    const double*yt=y+t*q,p=std::sqrt(one[t]),r=std::sqrt(two[t]); std::vector<double> u(c1+1),x(i1+1),E(q),Ew(F); double e=level-v[t]; for(int k=0;k<R0;++k) e-=rest[k]*size[t*R0+k]/2;
    for(int j=0;j<F;++j){ double k=b[j]; for(int i=0;i<q;++i) k+=w[j*q+i]*yt[i]; const double l=std::sqrt(1+k*k),m=k/l; x[A+j]=a[j]*m; x[B+j]=a[j]/(l*l*l); x[G+j]=m; u[C+j]=a[j]*(m-b[j]/r0[j]); u[R+j]=l-r0[j]; e-=u[R+j]*a[j]; }
    for(int k=0;k<q;++k){ u[y1+k]=x[x1+k]=yt[k]; u[y2+k]=yt[k]*yt[k]/2; e+=yt[k]*s[k]-u[y2+k]*h[k]; E[k]=s[k]-yt[k]*h[k]-g[t*q+k]; } for(int k=0;k<R0;++k) u[e1+k]=size[t*R0+k]/2; u[c1]=x[i1]=1;
    for(int j=0;j<F;++j) for(int k=0;k<q;++k) E[k]-=x[A+j]*w[j*q+k];
    for(int j=0;j<F;++j){ double k=0; for(int i=0;i<q;++i) k+=E[i]*w[j*q+i]; Ew[j]=k*two[t]; }
    miss+=one[t]*e*e; for(int k=0;k<q;++k){ miss+=two[t]*E[k]*E[k]; E[k]*=two[t]; } e*=one[t];
    for(int j=0;j<F;++j){ const double k=x[A+j]*e+x[B+j]*Ew[j]; for(int i=0;i<q;++i) d[j*q+i]-=k*yt[i]+x[A+j]*E[i]; d[ob+j]-=u[C+j]*e+x[B+j]*Ew[j]; d[oa+j]-=u[R+j]*e+x[G+j]*Ew[j]; }
    for(int k=0;k<q;++k){ d[os+k]+=yt[k]*e+E[k]; d[oh+k]-=u[y2+k]*e+E[k]*yt[k]; } for(int k=0;k<R0;++k) d[oe+k]-=u[e1+k]*e; d[oc]+=e;
    for(int i=0,c=0;i<F;++i) for(int j=i;j<F;++j,++c) P.at(t,c)=one[t]*x[A+i]*x[A+j]+two[t]*x[B+i]*x[B+j]*W[i*F+j];
    for(int i=0,c=0;i<q;++i) for(int j=i;j<q;++j,++c) Y.at(t,c)=yt[i]*yt[j];
    for(int j=0,c=0;j<F;++j) for(int k=0;k<q;++k,++c){ Ay.at(t,c)=p*x[A+j]*yt[k]; By.at(t,c)=r*x[B+j]*yt[k]; }
    for(int c=0;c<=c1;++c) U.at(t,c)=Uc.at(t,c)=p*u[c]; for(int c=0;c<=i1;++c) S.at(t,c)=Sc.at(t,c)=r*x[c]; }
  for(int i=0;i<N;++i) d[i]/=n;
  product(P,Y,M); product(Ay,Uc,AU); product(By,Sc,BS); product(U,Uc,UU); product(S,Sc,SS);
  auto pair=[](int i,int j,int m){ if(i>j) std::swap(i,j); return i*m-i*(i-1)/2+j-i; }; const double f=1./n;
  std::vector<int> py(q*q); for(int i=0;i<q;++i) for(int j=0;j<q;++j) py[i*q+j]=pair(i,j,q);
  #pragma omp parallel for schedule(static)
  for(int j=0;j<F;++j) for(int l=0;l<q;++l){ const int i=j*q+l; double*o=H+(size_t)i*N;
    for(int J=0;J<F;++J){ const double*m=&M.x[(size_t)pair(j,J,F)*M.stride],x=BS(i,A+J); for(int L=0;L<q;++L) o[J*q+L]=m[py[l*q+L]]+x*w[j*q+L]+BS(J*q+L,A+j)*w[J*q+l]; o[J*q+l]+=SS(A+j,A+J); }
    for(int k=0;k<F;++k){ o[ob+k]=AU(i,C+k)+BS(i,B+k)*W[j*F+k]+SS(A+j,B+k)*w[k*q+l]; o[oa+k]=AU(i,R+k)+BS(i,G+k)*W[j*F+k]+SS(A+j,G+k)*w[k*q+l]; }
    for(int k=0;k<q;++k){ o[os+k]=-AU(i,y1+k)-SS(B+j,x1+l)*w[j*q+k]; o[oh+k]=AU(i,y2+k)+BS(i,x1+k)*w[j*q+k]; } o[os+l]-=SS(A+j,i1); o[oh+l]+=SS(A+j,x1+l); for(int k=0;k<R0;++k) o[oe+k]=AU(i,e1+k); o[oc]=-AU(i,c1);
    for(int c=0;c<N;++c) o[c]*=f; }
  auto put=[&](int i,int j,double x){ H[(size_t)i*N+j]=x*f; };
  for(int j=0;j<F;++j){
    for(int k=0;k<F;++k){ put(ob+j,ob+k,UU(C+j,C+k)+SS(B+j,B+k)*W[j*F+k]); put(ob+j,oa+k,UU(C+j,R+k)+SS(B+j,G+k)*W[j*F+k]); put(oa+j,oa+k,UU(R+j,R+k)+SS(G+j,G+k)*W[j*F+k]); }
    for(int k=0;k<q;++k){ put(ob+j,os+k,-UU(C+j,y1+k)-SS(B+j,i1)*w[j*q+k]); put(oa+j,os+k,-UU(R+j,y1+k)-SS(G+j,i1)*w[j*q+k]); put(ob+j,oh+k,UU(C+j,y2+k)+SS(B+j,x1+k)*w[j*q+k]); put(oa+j,oh+k,UU(R+j,y2+k)+SS(G+j,x1+k)*w[j*q+k]); }
    for(int k=0;k<R0;++k){ put(ob+j,oe+k,UU(C+j,e1+k)); put(oa+j,oe+k,UU(R+j,e1+k)); } put(ob+j,oc,-UU(C+j,c1)); put(oa+j,oc,-UU(R+j,c1)); }
  for(int j=0;j<q;++j){ for(int k=0;k<q;++k){ put(os+j,os+k,UU(y1+j,y1+k)+(j==k)*SS(i1,i1)); put(os+j,oh+k,-UU(y1+j,y2+k)-(j==k)*SS(x1+j,i1)); put(oh+j,oh+k,UU(y2+j,y2+k)+(j==k)*SS(x1+j,x1+j)); } for(int k=0;k<R0;++k){ put(os+j,oe+k,-UU(y1+j,e1+k)); put(oh+j,oe+k,UU(y2+j,e1+k)); } put(os+j,oc,UU(y1+j,c1)); put(oh+j,oc,-UU(y2+j,c1)); }
  for(int j=0;j<R0;++j){ for(int k=0;k<R0;++k) put(oe+j,oe+k,UU(e1+j,e1+k)); put(oe+j,oc,-UU(e1+j,c1)); } put(oc,oc,UU(c1,c1)); for(int i=0;i<N;++i) for(int j=std::max(i+1,ob);j<N;++j) H[(size_t)j*N+i]=H[(size_t)i*N+j];
  return miss/n;
}
