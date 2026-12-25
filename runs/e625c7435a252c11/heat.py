"""The price of heat. Cool a network, then hold it at one learning rate just long enough for the jitter to settle."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
z = np.load(OUT + "/full.npz"); S, ages, seeds = z["S"], list(z["state_ages"]), z["seeds"]; N = len(seeds); T0 = time.time()
RATES = np.array([0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2]); COOL, HOLD = 1024, 384; rec, size = {}, {}
for k, a in enumerate(ages):
    r = H.recipe(lambda t: H.arc_rate(a) * np.maximum(0, 1 - (t - a) / COOL))
    cold = H.live(S[:, k], seeds, begin=a, end=a + COOL, checks=(), recipes=(r,))[2]
    n = len(RATES); b = a + COOL
    hot = [H.recipe(lambda t, v=v: np.full(np.shape(t), v)) for v in RATES]
    # Average several checks after the jitter has settled. Same data for every rate.
    o = H.live(cp.tile(cold, (n, 1, 1)), np.tile(seeds + 10**6, n), begin=b, end=b + HOLD, checks=range(b + 192, b + HOLD + 1, 64), recipes=hot, group=np.repeat(np.arange(n), N), panel=np.tile(seeds, n), n=16384)[0]
    rec[a] = np.stack([o["acc"].mean(1).reshape(n, N), o["loss"].mean(1).reshape(n, N)]); size[a] = np.linalg.norm(cold[:, 0].get(), axis=1)
    A = rec[a][0].mean(1); cost = A[0] - A; ok = (cost > 5e-4) & (RATES > 0)
    p = np.polyfit(np.log(RATES[ok]), np.log(cost[ok]), 1)[0] if ok.sum() > 1 else np.nan
    print(f"age {a:8d}  weight length {size[a].mean():6.1f}  accuracy held at " + "  ".join(f"{v:g}: {q:.3f}" for v, q in zip(RATES, A)) + f"   cost grows as rate^{p:.2f}", flush=True)
np.savez(OUT + "/heat.npz", rates=RATES, ages=ages, acc=np.stack([rec[a][0] for a in ages]), loss=np.stack([rec[a][1] for a in ages]), size=np.stack([size[a] for a in ages]))
print(f"total {time.time() - T0:.0f}s")
