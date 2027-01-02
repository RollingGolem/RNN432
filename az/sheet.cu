// Each unit and score is a + b h + c y throughout a polygon. One group of 16 lanes takes a band, one unit, score or vertex per lane.
// c counts products, quotients and roots. An edge costs at most 60 including 20 for atan2.
#define UN _Pragma("unroll")
using u32=unsigned int; using u64=unsigned long long;
struct Net { float a[16],R[16][16],O[10][16]; };
struct Start { double drive[2][16]; };  // R times the negative or positive part of a
struct Sheet { double v[10],lo,width,down,up,weight; int b,pair; };
struct Pt { double x,y; };
struct Form { double a,b,c; };
__device__ inline Form operator-(Form x,Form y){return {x.a-y.a,x.b-y.b,x.c-y.c};}
__device__ inline void add(Form&x,double f,Form y){x.a+=f*y.a;x.b+=f*y.b;x.c+=f*y.c;}

// The field (x,y) sum_{j=1}^4 (1+x²+y²)^-j has divergence 8 (1+x²+y²)^-5. The edge averages I_j follow by parts from I_1, an angle.
__device__ double flux(Pt v,Pt w){
    v.x*=3; w.x*=3;
    double dx=w.x-v.x,dy=w.y-v.y,d=v.x*w.y-v.y*w.x,L=dx*dx+dy*dy;
    if(d==0||L==0)return 0;
    double D=L+d*d,g=sqrt(D),I=atan2(g,1+v.x*w.x+v.y*w.y)/g;
    double iv=1/(1+v.x*v.x+v.y*v.y),iw=1/(1+w.x*w.x+w.y*w.y);
    double a=v.x*dx+v.y*dy,b=w.x*dx+w.y*dy;
    double S=I;
    UN for(int k=1;k<4;k++){
        a*=iv;b*=iw;
        I=(b-a+(2*k-1)*L*I)/(2*k*D);
        S+=I;
    }
    return d*S;
}

#define ID (threadIdx.x&15)
#define GROUP (0xffffu<<(threadIdx.x&16))
#define GET(x,j) __shfl_sync(GROUP,(x),(j),16)
#define VOTE(p) (__ballot_sync(GROUP,(p))>>(threadIdx.x&16)&65535u)

__device__ inline double low(double x){
    UN for(int d=8;d;d>>=1)x=fmin(x,__shfl_xor_sync(GROUP,x,d,16));
    return x;
}
__device__ inline Form pick(Form z,int i){return {GET(z.a,i),GET(z.b,i),GET(z.c,i)};}
struct Polygon{
    Pt v;int n;
    __device__ Pt at(int i)const{return {GET(v.x,i),GET(v.y,i)};}
    __device__ double mass(int&c)const{
        Pt w=at(ID+1==n?0:ID+1);
        c+=n*60;
        return ID<n?flux(v,w):0.;
    }
    // Consecutive vertices on one side, between the two intersections.
    __device__ Polygon piece(double e,u32 mask,double next,Pt w)const{
        u32 all=(1u<<n)-1;
        u32 prior=(mask<<1|(mask>>(n-1)))&all;
        int start=__ffs(mask&~prior)-1;
        int m=__popc(mask),i=start+ID-1-(ID==m+1);
        i=i<0?n-1:i>=n?i-n:i;
        double a=GET(e,i),b=GET(next,i);
        Pt u=at(i),t={GET(w.x,i),GET(w.y,i)};
        if(ID==0||ID==m+1){
            double f=a/(a-b);u.x+=f*(t.x-u.x);u.y+=f*(t.y-u.y);
        }
        return {u,m+2};
    }
    __device__ int cut(Form f,Polygon&pos,Polygon&neg,int&c)const{
        double e=ID<n?f.a+f.b*v.x+f.c*v.y:0.;
        u32 in=VOTE(ID<n&&e>0);
        c+=2*n;
        if(!in)return -1;
        if(!VOTE(ID<n&&e<0))return 1;
        int j=ID+1==n?0:ID+1;
        Pt w=at(j);
        double next=GET(e,j);
        pos=piece(e,in,next,w);
        neg=piece(e,((1u<<n)-1)^in,next,w);
        c+=12;return 0;
    }
    // Cut off the part beaten by each rival. These parts are disjoint.
    __device__ void lost(Form y,const Sheet&s,double&sum,int&c)const{
        int a=(s.pair&255)==s.b?s.pair>>8:s.pair&255;
        Polygon above,below;
        int k=cut({-s.v[a],-1.,1.},above,below,c);
        for(int side=0;side<2;side++){
            if(k==(side?-1:1))continue;
            int r=(s.pair>>(8*side))&255;
            Polygon p=k?*this:side?above:below;
            Form f=pick(y,r)-y;
            double high=-1e300,lo=1e300;
            for(int j=0;j<p.n;j++){
                Pt a=p.at(j);
                double e=ID<10?f.a+f.b*a.x+f.c*a.y:0.;
                high=fmax(high,e);lo=fmin(lo,e);
            }
            c+=2*p.n*10;
            if(VOTE(ID<10&&ID!=r&&high<=0)){sum+=p.mass(c);continue;}
            for(u32 mixed=VOTE(ID<10&&ID!=r&&lo<0);mixed;mixed&=mixed-1){
                Polygon keep,wrong;
                int hit=p.cut(pick(f,__ffs(mixed)-1),keep,wrong,c);
                if(hit<0){sum+=p.mass(c);break;}
                if(!hit){sum+=wrong.mass(c);p=keep;}
            }
        }
    }
};
__device__ Polygon box(double l,double h,double p,double q,double u,double v){
    return {{ID<2?l:h,ID==0?p:ID==1?u:ID==2?v:q},4};
}
__device__ Form first(const Net&w,const Start&d,const Sheet&s,double L,double&H,int&c){
    bool plus=L>=-s.v[0];
    if(!plus)H=fmin(H,-s.v[0]);
    double r=d.drive[plus][ID];
    Form z={r*s.v[0],r,0};
    c+=16;
    if(s.b==1)z.c=w.a[ID];
    else{z.a+=w.a[ID]*s.v[1];z.b+=w.a[ID];c+=16;}
    return z;
}

__device__ Form drive(const Net&w,int t,Form h,u32 mask,const Sheet&s,int&c){
    int k=ID;
    Form z={};
    if(t==s.b)z.c=w.a[k];
    else if(t<10){z.a=w.a[k]*s.v[t];z.b=w.a[k];c+=16;}
    int K=t==10?10:16;
    for(u32 q=mask;q;q&=q-1){
        int j=__ffs(q)-1;
        double r=t==10?w.O[k%10][j]:w.R[k][j];
        Form v=pick(h,j);
        if(k<K){
            z.a+=r*v.a;z.b+=r*v.b;
            if(t>s.b)z.c+=r*v.c;
        }
        c+=K*(2+(t>s.b));
    }
    return z;
}
// Intersect all switches with the lower edge to find a common height interval. Sweep up to the next switch on that interval.
__device__ bool bands(const Net&w,const Start&start,const Sheet&s,int&c,double&sum){
    const double end=s.lo+s.width;
    int turns=0;  // Hand long sweeps to the general clipper. Nothing is truncated.
    for(double L=s.lo;L<end;){
        double H=end;
        Form z[11]={};
        u32 on[11]={};
        UN for(int t=1;t<=10;t++){
            Form v=t==1?first(w,start,s,L,H,c):drive(w,t,z[t-1],on[t-1],s,c);
            z[t]=v;
            if(t<10){
                double p=t>=s.b?v.a+s.down*v.c:v.a,q=v.b+v.c;
                bool o=p>0||(p==0&&v.c>0);
                double root=-p/q;
                if(q!=0){
                    if(root>L)H=fmin(H,root);
                    o=(q>0)==(root<=L);
                }
                if(t>=s.b)c+=16;
                c+=16;
                on[t]=VOTE(o);
            }
        }
        H=low(H);
        double u=s.down+L,v=s.down+H;
        for(;;){
            if(++turns>48)return false;
            int T=10;
            double x=L+s.up,y=H+s.up,right=y;
            int costs=0;
            UN for(int t=1;t<10;t++){
                Form f=z[t];
                if((on[t]>>ID&1)?f.c<0:f.c>0){
                    double p=-(f.a+L*f.b)/f.c,q=-(f.a+H*f.b)/f.c;
                    if(p<x){x=p;right=q;T=t;}
                    y=fmin(y,q);costs+=4;
                }
            }
            UN for(int k=8;k;k>>=1)costs+=__shfl_xor_sync(GROUP,costs,k,16);
            c+=costs;
            double a=low(x),b=low(y);
            int I=__ffs(VOTE(x==a))-1;
            // The same line must come first at both ends, hence over the entire band.
            if(GET(right,I)!=b||a<u||b<v)return false;
            T=GET(T,I);
            Form d={};u32 m=0;
            UN for(int j=1;j<10;j++)if(j==T){d=z[j];m=on[j];}
            Form f=pick(d,I);
            Polygon p=box(L,H,a,b,u,v);
            p.lost(z[10],s,sum,c);
            if(T==10)break;
            u=a;v=b;
            // All later forms agree across the switch line. Their changes are multiples of its one defining form f.
            double coeff=0;
            UN for(int t=1;t<=10;t++){
                if(t==T)on[t]^=1u<<I;
                if(t>T){
                    int K=t==10?10:16;
                    double e=0;
                    if(t==T+1){
                        double r=t==10?w.O[ID%10][I]:w.R[ID][I];
                        e=(m>>I&1)?-r:r;
                    }else for(u32 q=on[t-1];q;q&=q-1){
                        int j=__ffs(q)-1;
                        double g=GET(coeff,j);
                        if(ID<K)e+=(t==10?w.O[ID%10][j]:w.R[ID][j])*g;
                        c+=K;
                    }
                    coeff=e;
                    if(ID<K)add(z[t],e,f);
                    c+=3*K;
                }
            }
        }
        L=H;
    }
    return true;
}
__device__ void finish(int c,double sum,double*dest,double weight,bool ok,u64*work){
    if(ok){
        UN for(int d=8;d;d>>=1)sum+=__shfl_xor_sync(GROUP,sum,d,16);
        if(!ID)*dest=sum*weight;
        c++;
    }
    if(!ID)atomicAdd(work,(u64)c);
}
extern "C" __global__ void fast(const Net*W,const Start*D,const Sheet*S,int n,double*out,int*count,int*queue,u64*work){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/16,j=blockIdx.y,c=0;
    if(i>=n)return;
    double sum=0;
    const Sheet&s=S[i];
    bool ok=bands(W[j],D[j],s,c,sum);
    if(!ok&&!ID)queue[atomicAdd(count,1)]=j*n+i;
    finish(c,sum,out+(size_t)j*n+i,s.weight,ok,work);
}
// General cuts in time order. Reuse all earlier layers when taking the other child. At most 144 switches and one diagonal per seven new vertices.
struct Frame { Polygon p;u32 up,mixed;int t; };
template<int K> __device__ bool divideOne(const Net&w,const Start&start,const Sheet&s,int&c,double&sum){
    Frame todo[K];
    int top=0;
    double L=s.lo,H=L+s.width;
    Polygon p;
    Form z[11];
    u32 on=0;
    int t=1;
    for(;;){
        u32 mixed;
        if(t==1){
            z[1]=first(w,start,s,L,H,c);
            p=box(L,H,L+s.up,H+s.up,L+s.down,H+s.down);
        }else z[t]=drive(w,t,z[t-1],on,s,c);
        if(t==10){
            // Leave room for the diagonal and nine rivals. A fan has exactly the same integral.
            if(p.n<=6)p.lost(z[t],s,sum,c);
            else for(int i=1;i+1<p.n;i++)Polygon{p.at(ID?i+ID-1:0),3}.lost(z[t],s,sum,c);
            if(!top){
                if(H>=s.lo+s.width)return true;
                L=H;H=s.lo+s.width;t=1;continue;
            }
            Frame f=todo[--top];
            p=f.p;t=f.t;on=f.up;mixed=f.mixed;
        }else{
            double hi=-1e300,lo=1e300;
            Form v=z[t];
            for(int j=0;j<p.n;j++){
                Pt a=p.at(j);
                double e=v.a+v.b*a.x+v.c*a.y;
                lo=fmin(lo,e);hi=fmax(hi,e);
            }
            c+=32*p.n;
            on=VOTE(lo>=0&&hi>0);
            mixed=VOTE(lo<0&&hi>0);
        }
        while(mixed){
            if(p.n==16){
                if(K<=24&&top==K)return false;
                todo[top++]={{p.at(ID?ID+7:0),9},on,mixed,t};
                p.n=9;
            }
            int i=__ffs(mixed)-1;mixed&=mixed-1;
            Polygon l,r;
            int side=p.cut(pick(z[t],i),l,r,c);
            if(!side){
                if(K<=24&&top==K)return false;
                todo[top++]={r,on,mixed,t};
                p=l;
            }
            if(side>=0)on|=1u<<i;
        }
        t++;
    }
}
template<int K> __global__ void divide(const Net*W,const Start*D,const Sheet*S,int n,double*out,int*count,int*queue,u64*work){
    constexpr int retry=K>24;
    for(int q=(blockIdx.x*blockDim.x+threadIdx.x)/16;q<count[retry];q+=blockDim.x*gridDim.x/16){
        int id=queue[q+(retry?count[0]:0)],i=id%n,j=id/n,c=0;
        double sum=0;
        const Sheet&s=S[i];
        bool ok=divideOne<K>(W[j],D[j],s,c,sum);
        if(!ok&&!ID)queue[count[0]+atomicAdd(count+1,1)]=id;
        finish(c,sum,out+id,s.weight,ok,work);
    }
}
