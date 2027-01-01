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
// out[i][j] = sum over samples of P_i Q_j
static void product(const Panels<ROWS>&P,const Panels<COLS>&Q,std::vector<double>&out){
  const int n=P.n,stride=Q.width*COLS; out.resize((size_t)P.width*ROWS*stride);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<P.width;++i) for(int j=0;j<Q.width;++j){
    const double*p=P.panel(i); const V*q=(const V*)Q.panel(j); V s[ROWS][COLS/8]={};
    for(int t=0;t<n;++t,p+=ROWS,q+=COLS/8){
      #pragma GCC unroll 8
      for(int a=0;a<ROWS;++a){ const V b=p[a]-(V){}; 
        #pragma GCC unroll 3
        for(int c=0;c<COLS/8;++c) s[a][c]+=b*q[c]; } }
    for(int a=0;a<ROWS;++a) std::memcpy(&out[((size_t)i*ROWS+a)*stride+j*COLS],s[a],COLS*8); }
}

// Parameters z: folds w[F][q], places b, heights a, slope s[q], curvature h[q], level. Samples y[n][q], values v, slopes g[n][q].
// Returns half the squared miss, its gradient d and its Gauss-Newton matrix H, means over samples.
extern "C" double note_normal(int F,int q,int n,const double*z,const double*y,const double*v,const double*g,double*d,double*H){
  const double*w=z,*b=z+F*q,*a=b+F,*s=a+F,*h=s+q,level=h[q]; const int Fq=F*q,N=Fq+2*F+2*q+1,pf=F*(F+1)/2,pq=q*(q+1)/2; const int ob=Fq,oa=ob+F,os=oa+F,oh=os+q,oc=oh+q;
  std::vector<double> W(F*F),r0(F); for(int i=0;i<F;++i){ r0[i]=std::sqrt(1+b[i]*b[i]); for(int j=0;j<F;++j){ double x=0; for(int k=0;k<q;++k) x+=w[i*q+k]*w[j*q+k]; W[i*F+j]=x; } }
  // Every other sum is a product of these columns with themselves: A B C R G (F each), y y2 (q each), one.
  const int cA=0,cB=F,cC=2*F,cR=3*F,cG=4*F,cy=5*F,c2=cy+q,c1=c2+q; static Panels<ROWS> P,AY,BY,X; static Panels<COLS> Y,K; static std::vector<double> M,AK,BK,XK;
  P.fit(n,pf); AY.fit(n,Fq); BY.fit(n,Fq); X.fit(n,c1+1); Y.fit(n,pq); K.fit(n,c1+1); double miss=0; std::fill(d,d+N,0);
  #pragma omp parallel for schedule(static) reduction(+:miss,d[:N])
  for(int t=0;t<n;++t){
    const double*yt=y+t*q; std::vector<double> u(c1+1),E(q),Ew(F); double e=level-v[t];
    for(int j=0;j<F;++j){ double x=b[j]; for(int k=0;k<q;++k) x+=w[j*q+k]*yt[k]; const double r=std::sqrt(1+x*x),G=x/r; u[cG+j]=G; u[cA+j]=a[j]*G; u[cB+j]=a[j]/(r*r*r); u[cC+j]=a[j]*(G-b[j]/r0[j]); u[cR+j]=r-r0[j]; e-=u[cR+j]*a[j]; }
    for(int k=0;k<q;++k){ u[cy+k]=yt[k]; u[c2+k]=yt[k]*yt[k]/2; e+=yt[k]*s[k]-u[c2+k]*h[k]; E[k]=s[k]-yt[k]*h[k]-g[t*q+k]; } u[c1]=1;
    for(int j=0;j<F;++j) for(int k=0;k<q;++k) E[k]-=u[cA+j]*w[j*q+k];
    for(int j=0;j<F;++j){ double x=0; for(int k=0;k<q;++k) x+=E[k]*w[j*q+k]; Ew[j]=x; }
    miss+=e*e; for(int k=0;k<q;++k) miss+=E[k]*E[k];
    for(int j=0;j<F;++j){ const double x=u[cA+j]*e+u[cB+j]*Ew[j]; for(int k=0;k<q;++k) d[j*q+k]-=x*yt[k]+u[cA+j]*E[k]; d[ob+j]-=u[cC+j]*e+u[cB+j]*Ew[j]; d[oa+j]-=u[cR+j]*e+u[cG+j]*Ew[j]; }
    for(int k=0;k<q;++k){ d[os+k]+=yt[k]*e+E[k]; d[oh+k]-=u[c2+k]*e+E[k]*yt[k]; } d[oc]+=e;
    for(int i=0,c=0;i<F;++i) for(int j=i;j<F;++j,++c) P.at(t,c)=u[cA+i]*u[cA+j]+u[cB+i]*u[cB+j]*W[i*F+j];
    for(int i=0,c=0;i<q;++i) for(int j=i;j<q;++j,++c) Y.at(t,c)=yt[i]*yt[j];
    for(int j=0,c=0;j<F;++j) for(int k=0;k<q;++k,++c){ AY.at(t,c)=u[cA+j]*yt[k]; BY.at(t,c)=u[cB+j]*yt[k]; }
    for(int c=0;c<=c1;++c) X.at(t,c)=K.at(t,c)=u[c]; }
  for(int i=0;i<N;++i) d[i]/=n;
  product(P,Y,M); product(AY,K,AK); product(BY,K,BK); product(X,K,XK); const int sM=Y.width*COLS,sK=K.width*COLS;
  auto ak=[&](int i,int c){ return AK[(size_t)i*sK+c]; }; auto bk=[&](int i,int c){ return BK[(size_t)i*sK+c]; }; auto xk=[&](int i,int c){ return XK[(size_t)i*sK+c]; };
  auto pair=[](int i,int j,int m){ if(i>j) std::swap(i,j); return i*m-i*(i-1)/2+j-i; }; const double f=1./n;
  std::vector<int> py(q*q); for(int i=0;i<q;++i) for(int j=0;j<q;++j) py[i*q+j]=pair(i,j,q);
  #pragma omp parallel for schedule(static)
  for(int j=0;j<F;++j) for(int l=0;l<q;++l){ const int i=j*q+l; double*o=H+(size_t)i*N;
    for(int J=0;J<F;++J){ const double*m=&M[(size_t)pair(j,J,F)*sM],x=bk(i,cA+J); for(int L=0;L<q;++L) o[J*q+L]=m[py[l*q+L]]+x*w[j*q+L]+bk(J*q+L,cA+j)*w[J*q+l]; o[J*q+l]+=xk(cA+j,cA+J); }
    for(int k=0;k<F;++k){ o[ob+k]=ak(i,cC+k)+bk(i,cB+k)*W[j*F+k]+xk(cA+j,cB+k)*w[k*q+l]; o[oa+k]=ak(i,cR+k)+bk(i,cG+k)*W[j*F+k]+xk(cA+j,cG+k)*w[k*q+l]; }
    for(int k=0;k<q;++k){ o[os+k]=-ak(i,cy+k)-xk(cB+j,cy+l)*w[j*q+k]; o[oh+k]=ak(i,c2+k)+bk(i,cy+k)*w[j*q+k]; } o[os+l]-=xk(cA+j,c1); o[oh+l]+=xk(cA+j,cy+l); o[oc]=-xk(cA+j,cy+l);
    for(int c=0;c<N;++c) o[c]*=f; }
  auto put=[&](int i,int j,double x){ H[(size_t)i*N+j]=x*f; };
  for(int j=0;j<F;++j){
    for(int k=0;k<F;++k){ put(ob+j,ob+k,xk(cC+j,cC+k)+xk(cB+j,cB+k)*W[j*F+k]); put(ob+j,oa+k,xk(cC+j,cR+k)+xk(cB+j,cG+k)*W[j*F+k]); put(oa+j,oa+k,xk(cR+j,cR+k)+xk(cG+j,cG+k)*W[j*F+k]); }
    for(int k=0;k<q;++k){ put(ob+j,os+k,-xk(cC+j,cy+k)-xk(cB+j,c1)*w[j*q+k]); put(oa+j,os+k,-xk(cR+j,cy+k)-xk(cG+j,c1)*w[j*q+k]); put(ob+j,oh+k,xk(cC+j,c2+k)+xk(cB+j,cy+k)*w[j*q+k]); put(oa+j,oh+k,xk(cR+j,c2+k)+xk(cG+j,cy+k)*w[j*q+k]); }
    put(ob+j,oc,-xk(cC+j,c1)); put(oa+j,oc,-xk(cR+j,c1)); }
  for(int j=0;j<q;++j){ for(int k=0;k<q;++k){ put(os+j,os+k,xk(cy+j,cy+k)+(j==k)*n); put(os+j,oh+k,-xk(cy+j,c2+k)-(j==k)*xk(cy+j,c1)); put(oh+j,oh+k,xk(c2+j,c2+k)+(j==k)*2*xk(c2+j,c1)); } put(os+j,oc,xk(cy+j,c1)); put(oh+j,oc,-xk(c2+j,c1)); }
  put(oc,oc,n); for(int i=0;i<N;++i) for(int j=std::max(i+1,ob);j<N;++j) H[(size_t)j*N+i]=H[(size_t)i*N+j];
  return miss/n;
}
