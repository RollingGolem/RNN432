import numpy as np
g=np.random.default_rng(12); X=g.standard_normal((2500,10)).astype('f'); o=X.argsort(1); P,Q=o[:,-1],o[:,-2]
Y=X.copy(); Y[:,9]=X[:,:9].max(1)+.7; LO=X.copy(); LO[:,9]=np.sort(X[:,:9],1)[:,-2]-.7
def run(w,x,keep=False):
    a,R,O=w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16); h=np.zeros((len(x),16),'f'); H=[]
    for t in range(10):
        z=h@R.T+x[:,t,None]*a; h=np.maximum(z,0); H.append(z)
    return np.array(H) if keep else h, h@O.T
def eff(C):
    e=np.clip(np.linalg.eigvalsh(C),0,None); return e.sum()**2/(e**2).sum()
def traits(w):
    a,R,O=w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16); Z,s=run(w,X,True); h=np.maximum(Z[-1],0); c=h.std(0)+1e-6
    O=O-O.mean(0); s=s-s.mean(1,keepdims=True); on=(Z[-1]>0).mean(0); hi,lo=run(w,Y,True)[0][-1],run(w,LO,True)[0][-1]
    v=c*np.linalg.norm(O,axis=0); v=v/v.sum(); al=on>=.95; sw=(on>.05)&~al; H=(h-h.mean(0))/c; K=H.T@H/len(X); np.fill_diagonal(K,0)
    A=np.c_[X,np.ones(len(X))]; fit=A@np.linalg.lstsq(A,s,rcond=None)[0]; N=X.T@s/len(X)/s.std(); C=(H*v).T@(H*v)
    e=np.linalg.eigvals(R); U=O*c; sv=np.linalg.svd(U,compute_uv=False); lin=X.T@H/len(X); ls=np.linalg.svd(lin,compute_uv=False)
    ok=s.argmax(1)==Q; p=np.exp(s-s.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); R2=1-((H-A@np.linalg.lstsq(A,H,rcond=None)[0])**2).mean(0)
    kx=((Z[-1]-Z[-1].mean(0))**2).mean(0)**.5; m=Z[-1].mean(0)/kx
    return {'loss':-np.log(p[np.arange(len(X)),Q]+1e-9).mean(),'accuracy':ok.mean(),'accuracy, max late (8-9)':ok[P>7].mean(),'accuracy, max early (0-2)':ok[P<3].mean(),'accuracy, runner-up late':ok[Q>7].mean(),
      'weight length':np.linalg.norm(w),'input length':np.linalg.norm(a),'recurrent length':np.linalg.norm(R),'readout length':np.linalg.norm(O),'score spread':s.std(),
      'always-on units':al.sum(),'switching units':sw.sum(),'switching, negative input':(sw&(a<0)).sum(),'switching, positive input':(sw&(a>0)).sum(),'silent units':(on<=.05).sum(),'soft count of switches':(4*on*(1-on)).sum(),
      'shut off by a last new maximum':((hi<=0)&(lo>0)).mean(0).sum(),'turned on by it':((hi>0)&(lo<=0)).mean(0).sum(),'voice that shuts off':(v*((hi<=0)&(lo>0)).mean(0)).sum(),
      'negative-input units':(a<0).sum(),'voice of negative-input units':v[a<0].sum(),'units that matter (effective)':1/(v**2).sum(),'largest unit voice':v.max(),'independent signals (effective)':eff(C),'independent states (effective)':eff(H.T@H/len(X)),
      'closest pair of units (|r|)':np.abs(K).max(),'mean |r| between units':np.abs(K).sum()/240,'nonlinear share of scores':((s-fit)**2).sum()/(s**2).sum(),'nonlinear share of states':(1-R2).mean(),
      'readout dimensions (effective)':(sv**2).sum()**2/(sv**4).sum(),'linear memory (sum of R2)':R2.sum(),'weakest remembered direction':ls[-1]/ls[0],'linear memory dimensions':(ls**2).sum()**2/(ls**4).sum(),
      'largest eigenvalue':np.abs(e).max(),'eigenvalues over .8':(np.abs(e)>.8).sum(),'sum of self loops':np.trace(R),'earlier inputs on later scores':N[np.triu_indices(10,1)].mean(),'later inputs on earlier scores':N.T[np.triu_indices(10,1)].mean(),'own input on own score':np.diag(N).mean(),
      'margin to threshold, closest always-on':m[al].min() if al.any() else 0,'margin to threshold, median always-on':np.median(m[al]) if al.any() else 0,'confidence':p.max(1).mean()}
