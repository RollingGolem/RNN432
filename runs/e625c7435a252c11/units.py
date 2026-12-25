import numpy as np; from margin import drives
X=np.random.default_rng(12).standard_normal((3000,10)).astype('f'); o=np.sort(X,1); mx=X.max(1); prev=X[:,:9].max(1)
def facts(w):
    a,R,O=w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16); Z=drives(w,X); z=Z[-1]; h=np.maximum(z,0); sd=z.std(0)+1e-9; c=h.std(0)+1e-9; O=O-O.mean(0)
    f={}; f['depth']=z.mean(0)/sd; f['on share']=(z>0).mean(0); f['input sign']=np.sign(a); f['|input| over drive']=np.abs(a)/sd; v=c*np.linalg.norm(O,axis=0); f['voice']=v/v.sum()
    f['self loop']=np.diag(R); cr=lambda u,y:((u-u.mean(0))*(y-y.mean())[:,None]).mean(0)/(u.std(0)+1e-9)/y.std()
    f['r with the earlier maximum']=cr(z,prev); f['r with the last input']=cr(z,X[:,9]); f['r with mean of inputs']=cr(z,X.mean(1)); f['r with |x|']=cr(z,np.linalg.norm(X,axis=1))
    H=(z-z.mean(0))/sd; K=np.abs(H.T@H/len(X)); np.fill_diagonal(K,0); f['most similar other unit']=K.max(0); f['skew']=(H**3).mean(0); f['heard by others']=np.linalg.norm(R*c[None]/c[:,None],axis=0); f['hears others']=np.linalg.norm(R*c[None]/c[:,None],axis=1)
    f['readout step']=np.linalg.norm(O,axis=0)*c; f['drive sd over states']=sd/np.median(sd)
    return f
