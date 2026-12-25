"""When does luck get in? Replace the data in one window of training only, and see how much of each network's fate survives."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 512); END, COOL = 16384, 1024
EDGES = [0, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384]
seeds = 5930000 + np.arange(N); W = H.birth(seeds); T0 = time.time()
arms = [()] + [(k,) for k in range(len(EDGES) - 1)] + [tuple(range(len(EDGES) - 1))]
S = cp.asarray(np.tile(H.fresh(W), (len(arms), 1, 1))); A = []
for k in range(len(EDGES) - 1):
    st = np.concatenate([seeds + (10**6 if k in a else 0) for a in arms])
    o, _, S = H.live(S, st, begin=EDGES[k], end=EDGES[k + 1], checks=[t for t in range(1024, END + 1, 1024) if EDGES[k] < t <= EDGES[k + 1]], n=8192, panel=np.tile(seeds, len(arms)))
    if len(o.get("acc", ())): A.append(o["acc"])
A = np.concatenate(A, 1); S[:, 3] = S[:, 0]
r = H.recipe(lambda t: H.arc_rate(END) * np.maximum(0, 1 - (t - END) / COOL))
C = H.live(S, np.tile(seeds, len(arms)), begin=END, end=END + COOL, checks=[END + COOL], recipes=(r,), n=16384)[0]["acc"][:, 0].reshape(len(arms), N)
A = A.reshape(len(arms), N, -1); F = A[:, :, 11:].mean(2)
np.savez(OUT + "/window.npz", acc=A, cooled=C, edges=EDGES, seeds=seeds)
print(f"{N} starts. other data in one window only. identity kept: r of later accuracy with the untouched twin, then after cooling")
for a, f, c in zip(arms, F, C):
    name = "nowhere" if not a else "everywhere" if len(a) > 1 else f"{EDGES[a[0]]:,}-{EDGES[a[0] + 1]:,}"
    print(f"  {name:16s} {np.corrcoef(f, F[0])[0, 1]:+.2f}   {np.corrcoef(c, C[0])[0, 1]:+.2f}   mean {f.mean():.3f}, cooled {c.mean():.3f}")
print(f"total {time.time() - T0:.0f}s")
