"""usage: errors.py PANEL.npz OUT.npz AGE_INDEX LOG2_INPUTS SEED   Errors of every network by the places of the four largest inputs in order."""
import sys,time
import numpy as np, torch as th
th.set_grad_enabled(False); D='cuda'; src,out,k,LOG,SEED=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); z=np.load(src); W=z['W'][:,k]; n=2**19; R=2**LOG//n; t0=time.time()
B=48; err=th.zeros(len(W),10000,device=D); cnt=th.zeros(10000,device=D); F=th.as_tensor(W,device=D)
for b in range(R):
    X=th.randn(n,10,generator=th.Generator(device=D).manual_seed(SEED+b),device=D); o=X.topk(4,1).indices; g=((o[:,0]*10+o[:,1])*10+o[:,2])*10+o[:,3]; cnt+=th.bincount(g,minlength=10000).float()
    for i in range(0,len(W),B):
        w=F[i:i+B]; a,Rm,O=w[:,:16],w[:,16:272].reshape(-1,16,16),w[:,272:].reshape(-1,10,16); h=th.zeros(len(w),n,16,device=D)
        for t in range(10): h=th.relu(h@Rm.mT+X[None,:,t,None]*a[:,None])
        bad=((h@O.mT).argmax(2)!=o[None,:,1]).float(); err[i:i+B]+=th.stack([th.bincount(g,weights=q,minlength=10000) for q in bad])
np.savez(out,err=err.cpu().numpy(),cnt=cnt.cpu().numpy(),n=n*R); print(src.split('/')[-1],'age index',k,f'{time.time()-t0:.0f}s',flush=True)
