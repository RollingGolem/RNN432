import numpy as np
X=np.random.default_rng(11).standard_normal((3000,10)).astype('f')
def states(w,x=X):
    a,R=w[:16],w[16:272].reshape(16,16); h=np.zeros((len(x),16),'f')
    for t in range(10): h=np.maximum(h@R.T+x[:,t,None]*a,0)
    return h
def position_code(W):
    """Fourier power (frequencies 0..5 cycles over the ten positions) of how each input position shows in the final units, and of the readout."""
    P,Q,E=[],[],[]
    for w in W:
        h=states(w); c=h.std(0)+1e-6; C=(X.T@((h-h.mean(0))/c))/len(X)            # position by unit
        O=w[272:].reshape(10,16)*c; O=O-O.mean(0)
        f=(np.abs(np.fft.rfft(C,axis=0))**2).sum(1); g=(np.abs(np.fft.rfft(O,axis=0))**2).sum(1)
        for v in (f,g): v[1:5]*=2
        P.append(f/f.sum()); Q.append(g/g.sum())
        e=np.linalg.eigvals(w[16:272].reshape(16,16)); k=np.argsort(-np.abs(e)); z=e[k][np.abs(e[k].imag)>1e-6]
        E.append((np.abs(e[k[0]]), np.degrees(np.abs(np.angle(z[0]))) if len(z) else np.nan, np.abs(z[0]) if len(z) else np.nan, (np.abs(e)>.9).sum()))
    return np.array(P),np.array(Q),np.array(E)
