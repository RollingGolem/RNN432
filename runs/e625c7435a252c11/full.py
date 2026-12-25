"""Whole lives, ARC's full 2^20 updates. At every power of two: raw accuracy, averaged weights, and accuracy after a short cooling."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 64); TOP = globals().get("TOP", 20); COOL = 1024
seeds = globals().get("FIRST", 5920000) + np.arange(N)
ages = [2**k for k in range(10, TOP + 1)]
grid = sorted({int(round(2 ** (k / 4) / 256)) * 256 for k in range(40, 4 * TOP + 1)} | set(ages))
T0 = time.time()
o, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=ages[-1], checks=grid, keep=ages, average=True, n=16384, chunk=256)
print(f"{N} whole lives in {time.time() - T0:.0f}s", flush=True)
cool = {}
for a in ages:
    r = H.recipe(lambda t: H.arc_rate(a) * np.maximum(0, 1 - (t - a) / COOL))
    cool[a] = H.live(kept[a], seeds, begin=a, end=a + COOL, checks=[a + COOL], recipes=(r,), n=16384)[0]
at = list(o["at"])
C, CL = np.stack([cool[a]["acc"][:, 0] for a in ages], 1), np.stack([cool[a]["loss"][:, 0] for a in ages], 1)
np.savez(OUT + "/full.npz", seeds=seeds, at=at, acc=o["acc"], loss=o["loss"], avg=o["avg_acc"], avg_loss=o["avg_loss"], S=np.stack([kept[a] for a in ages if a >= 4096], 1).astype("f"), state_ages=[a for a in ages if a >= 4096], ages=ages, cooled=C, cooled_loss=CL, W=np.stack([kept[a][:, 0] for a in ages], 1))
i = [at.index(a) for a in ages]
R, V = o["acc"][:, i], o["avg_acc"][:, i]
print("update      rate      raw   sd     averaged  sd     cooled   sd     r with the end: raw, averaged, cooled")
E = C[:, -1]
for k, a in enumerate(ages):
    r = [np.corrcoef(M[:, k], E)[0, 1] for M in (R, V, C)]
    print(f"{a:8d}  {H.arc_rate(a):.5f}   {R[:, k].mean():.3f} {R[:, k].std():.3f}    {V[:, k].mean():.3f} {V[:, k].std():.3f}    {C[:, k].mean():.3f} {C[:, k].std():.3f}    {r[0]:+.2f} {r[1]:+.2f} {r[2]:+.2f}")
print(f"total {time.time() - T0:.0f}s")
