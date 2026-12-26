"""Long budgets: a rate that rises over 5% of the updates and falls linearly to zero, by peak rate. Scored by lawlong.py."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, TOPS, PEAK = G("N", 100), G("FIRST", 6440000), G("TOPS", (16, 17, 18)), G("PEAK", (.01, .02, .03, .06)); T0 = time.time(); seeds = FIRST + np.arange(N); W = H.birth(seeds); keep = {}
ARC = {16: .885, 17: .900, 18: .911, 19: .918, 20: .920}  # cooled, 64 whole lives
def plan(x, p, w=.05): return H.recipe(lambda t: p * np.minimum(t / (w * x), 1) * np.minimum(1, np.maximum(0, (x - t) / ((1 - w) * x))))
for k in TOPS:
    x, n = 2**k, len(PEAK); own = np.tile(seeds, n)
    o, _, E = H.live(np.tile(H.fresh(W), (n, 1, 1)), own, end=x, checks=[x // 2, x], recipes=[plan(x, p) for p in PEAK], group=np.repeat(np.arange(n), N), panel=own, n=32768, last=True, average=True, chunk=256)
    a, l, m = o["acc"][:, 1].reshape(n, N), o["last_acc"][:, 1].reshape(n, N), o["avg_acc"][:, 0].reshape(n, N); keep |= {f"acc{k}": a, f"last{k}": l, f"W{k}": E[:, 0].get().reshape(n, N, 432)}
    print(f"{x:,} updates. ARC's recipe at that age {ARC.get(k, float('nan')):.3f}   {time.time() - T0:.0f}s")
    for i, p in enumerate(PEAK): print(f"   peak {p:<6g}  found {a[i].mean():.3f} sd {a[i].std(ddof=1):.3f}, median {np.median(a[i]):.3f}, worst {a[i].min():.3f}   largest last {l[i].mean():.3f}   halfway, averaged {m[i].mean():.3f}", flush=True)
np.savez(OUT + "/frontier.npz", peaks=PEAK, seeds=seeds, **keep); print(f"total {time.time() - T0:.0f}s")
