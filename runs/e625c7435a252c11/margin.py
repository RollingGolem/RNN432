import numpy as np
X=np.random.default_rng(12).standard_normal((4000,10)).astype('f')
def drives(w,x=X):
    a,R=w[:16],w[16:272].reshape(16,16); h=np.zeros((len(x),16),'f'); Z=[]
    for t in range(10): z=h@R.T+x[:,t,None]*a; h=np.maximum(z,0); Z.append(z)
    return np.array(Z)
def per_unit(w):
    """Last-step drive of each unit: mean over sd (depth), its lowest thousandth, share on, readout voice, input sign."""
    Z=drives(w)[-1]; O=w[272:].reshape(10,16); O=O-O.mean(0); sd=Z.std(0)+1e-9
    return np.stack([Z.mean(0)/sd,np.quantile(Z,.001,0)/sd,(Z>0).mean(0),np.maximum(Z,0).std(0)*np.linalg.norm(O,axis=0),np.sign(w[:16]),np.abs(w[:16])/sd],1)
