"""What still helps once the learning rate is right? Levers on top of the schedule made for LENGTH updates (5% rise, linear fall), same starts and data."""
import time
import numpy as np
import az.herd as H
G = globals().get
N, FIRST, LENGTH, PEAK = G("N", 128), G("FIRST", 6480000), G("LENGTH", 16384), G("PEAK", .03); T0 = time.time(); seeds = FIRST + np.arange(N); W = H.birth(seeds); boot = np.random.default_rng(1).integers(0, N, (4000, N)); r = lambda a, b: np.corrcoef(a, b)[0, 1]
def eye(k): V = W.copy(); V[:, 16:272] += k * np.eye(16, dtype="f").ravel(); return V
def plan(p=PEAK, **how): return H.recipe(lambda t: p * np.minimum(t / (.05 * LENGTH), 1) * np.clip((LENGTH - t) / (.95 * LENGTH), 0, 1), **how)
ARMS = [("peak .03", W, plan(), 1024), ("peak .06", W, plan(.06), 1024), ("peak .1", W, plan(.1), 1024), ("half identity at birth", eye(.5), plan(), 1024), ("identity at birth", eye(1), plan(), 1024), ("peak .06, identity", eye(1), plan(.06), 1024), ("momentum .95", W, plan(b1=.95), 1024), ("momentum .8", W, plan(b1=.8), 1024),
        ("scale memory .9999", W, plan(b2=.9999), 1024), ("scale memory .99", W, plan(b2=.99), 1024), ("label smoothing .02", W, plan(smooth=.02), 1024), ("smoothing .05 that fades with the rate", W, plan(smooth=lambda t: .05 * np.clip(1 - t / LENGTH, 0, 1)), 1024), ("weight decay .01", W, plan(decay=.01), 1024),
        ("256 rows", W, plan(), 256), ("4,096 rows", W, plan(), 4096), ("4,096 rows, peak .06", W, plan(.06), 4096), ("4,096 rows, peak .06, identity", eye(1), plan(.06), 4096)]
A, L = np.zeros((len(ARMS), N)), np.zeros((len(ARMS), N))
for rows in (1024, 256, 4096):
    k = [i for i, a in enumerate(ARMS) if a[3] == rows]; n = len(k); own = np.tile(seeds, n); o = H.live(H.fresh(np.concatenate([ARMS[i][1] for i in k])), own, end=LENGTH, checks=[LENGTH], recipes=[ARMS[i][2] for i in k], group=np.repeat(np.arange(n), N), panel=own, n=32768, last=True, chunk=128, rows=rows)[0]; A[k], L[k] = o["acc"][:, 0].reshape(n, N), o["last_acc"][:, 0].reshape(n, N)
print(f"{N} starts, {LENGTH:,} updates, {time.time() - T0:.0f}s\nlever                                     accuracy (sd)    against peak .03                   last place   same winners   worst")
for (name, *_), a, l in zip(ARMS, A, L): d = a - A[0]; q = np.quantile(d[boot].mean(1), [.025, .975]); print(f"{name:40s}  {a.mean():.3f} ({a.std(ddof=1):.3f})   {d.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]   {l.mean():.3f}        {r(a, A[0]):+.2f}          {a.min():.3f}")
np.savez(OUT + f"/stack{LENGTH}.npz", arms=[a[0] for a in ARMS], acc=A, last=L); print(f"total {time.time() - T0:.0f}s")
