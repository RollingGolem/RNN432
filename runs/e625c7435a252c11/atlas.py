"""The atlas of levers in one population: every lever on the same starts and data. Judged early (16,384 updates) and late (END)."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
from levers import births, recipes, summary
N = globals().get("N", 256); END = globals().get("END", 65536); FIRST = 5910000
seeds = FIRST + np.arange(N); W = H.birth(seeds); g = np.random.default_rng(5910); B, R = births(W, g), recipes()
R = {k: v for k, v in R.items() if "16,384" not in k}  # schedules made for one budget belong to x_sched
arms = [("untouched", W, 0, 0), ("untouched, other data", W, 0, 10**6)] + [(k, v, 0, 0) for k, v in B.items()] + [(k, W, 1 + i, 0) for i, k in enumerate(R)]
S = H.fresh(np.concatenate([np.asarray(a[1], "f") for a in arms])); group = np.repeat([a[2] for a in arms], N); stream = np.concatenate([seeds + a[3] for a in arms]); n = len(arms)
T0 = time.time(); early, late = list(range(12288, 16385, 1024)), [END - 2048, END - 1024, END]
o, _, E = H.live(S, stream, end=END, checks=[c for c in (1024, 2048, 4096, 8192, *early, 32768, *late) if c <= END], average=True, last=True, n=8192, recipes=(H.ARC, *R.values()), group=group, panel=np.tile(seeds, n), chunk=128)
at = list(o["at"]); A = {k: v.reshape(n, N, -1) for k, v in o.items() if k != "at"}; pick = lambda k, T: A[k][:, :, [at.index(t) for t in T]].mean(2)
np.savez(OUT + "/atlas.npz", names=[a[0] for a in arms], at=at, seeds=seeds, W=E[:, 0].get().reshape(n, N, 432), **A)
print(f"{n} arms of {N} lives to {END:,} in {time.time() - T0:.0f}s")
for title, L in (("EARLY: accuracy over 12,288-16,384, raw weights", pick("acc", early)), (f"LATE: accuracy near {END:,}, averaged weights", pick("avg_acc", late))):
    print("\n" + title + "\nlever                                         mean   change against the untouched twin       spread        identity (r with twin)")
    for i, a in enumerate(arms): print(summary(a[0], L[i], L[0]))
print(f"\ntotal {time.time() - T0:.0f}s")
