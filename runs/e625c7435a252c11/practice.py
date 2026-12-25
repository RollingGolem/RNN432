"""Can targeted practice change a network's destiny? Move the largest input of some training rows to the last position, or to an easy one."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 128); FIRST = globals().get("FIRST", 5970000); END = 2**17; T0 = time.time()
box = lambda v, a, b: (lambda t: v * ((np.asarray(t) >= a) & (np.asarray(t) < b)))
ARMS = {"ordinary": {}, "max last, 25% of rows, whole life": dict(practice=.25), "max last, 50%": dict(practice=.5), "max last, 25% until 16,384": dict(practice=box(.25, 0, 16384)),
        "max last, 25% from 4,096": dict(practice=box(.25, 4096, 9e9)), "max last, 25% from 16,384": dict(practice=box(.25, 16384, 9e9)), "max last, 25% from 65,536": dict(practice=box(.25, 65536, 9e9)),
        "sham: max first, 25%": dict(practice=.25, place=0), "sham: max in the middle, 25%": dict(practice=.25, place=5)}
seeds = FIRST + np.arange(N); n = len(ARMS); CHECK = [16384, 32768, 65536, 131072 - 2048, 131072 - 1024, 131072]
o, _, S = H.live(np.tile(H.fresh(H.birth(seeds)), (n, 1, 1)), np.tile(seeds, n), end=END, checks=CHECK, last=True, recipes=[H.recipe(**k) for k in ARMS.values()], group=np.repeat(np.arange(n), N), panel=np.tile(seeds, n), chunk=256)
A, L = o["acc"].reshape(n, N, -1), o["last_acc"].reshape(n, N, -1); np.savez(OUT + "/practice.npz", names=list(ARMS), at=CHECK, acc=A, last=L, seeds=seeds, W=S[:, 0].get().reshape(n, N, 432))
D, DL = A[:, :, 3:].mean(2), L[:, :, 3:].mean(2); g = np.random.default_rng(0); I = g.integers(0, N, (4000, N))
print(f"{N} starts to 131,072. ordinary accuracy everywhere is measured on ordinary inputs\narm                                   16,384  32,768  65,536  131,072   change at the end            spread   worst tenth   max last   identity")
for k, a in enumerate(ARMS):
    d = D[k] - D[0]; q = np.quantile(d[I].mean(1), [.025, .975])
    print(f"{a:36s}  {A[k, :, 0].mean():.3f}   {A[k, :, 1].mean():.3f}   {A[k, :, 2].mean():.3f}   {D[k].mean():.3f}    {d.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]   {D[k].std():.3f}    {np.sort(D[k])[: N // 10].mean():.3f}        {DL[k].mean():.3f}      {np.corrcoef(D[k], D[0])[0, 1]:+.2f}")
print(f"total {time.time() - T0:.0f}s")
