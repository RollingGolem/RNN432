import numpy as np
x=np.random.default_rng(2).standard_normal((60000,10)).astype('f'); o=x.argsort(1); p,q=o[:,-1],o[:,-2]
last=np.random.default_rng(3).standard_normal((60000,10)).astype('f'); i=last.argmax(1); r=np.arange(len(last)); last[r,i],last[r,9]=last[r,9].copy(),last[r,i].copy()  # the max moved to the end
ql=last.argsort(1)[:,-2]
def answers(w,x):
    w=np.asarray(w,'f'); a,R,O=w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16); h=np.zeros((len(x),16),'f')
    for t in range(10): h=np.maximum(h@R.T+x[:,t,None]*a,0)
    return (h@O.T).argmax(1)
def skill(W):
    """Accuracy overall, on inputs whose max comes last, and on all others."""
    m=p<9; out=[]
    for w in W:
        g=answers(w,x)==q; out.append((g.mean(),(answers(w,last)==ql).mean(),g[m].mean()))
    return np.array(out)
def veto(W):
    """Largest slope with which a positive-input unit pushes the last position below the mean of the others."""
    a,O=W[:,:16],W[:,272:].reshape(-1,10,16); return (np.maximum(a,0)*np.maximum(O[:,:9].mean(1)-O[:,9],0)).max(1)
