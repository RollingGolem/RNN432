"""Which way down? Rates that rise over 5% of LENGTH updates to a peak and fall to zero along different curves, same starts and data."""
import time
import numpy as np
import az.herd as H
G = globals().get
N, FIRST, LENGTH, PEAKS = G("N", 96), G("FIRST", 6490000), G("LENGTH", 65536), G("PEAKS", (.02, .04, .08)); T0 = time.time(); seeds = FIRST + np.arange(N); boot = np.random.default_rng(1).integers(0, N, (4000, N))
DOWN = {"straight": lambda u: 1 - u, "square": lambda u: (1 - u) ** 2, "cube": lambda u: (1 - u) ** 3, "fifth power": lambda u: (1 - u) ** 5, "cosine": lambda u: (1 + np.cos(np.pi * u)) / 2}
def plan(p, f, w=.05): return H.recipe(lambda t: p * np.minimum(t / (w * LENGTH), 1) * f(np.clip((t / LENGTH - w) / (1 - w), 0, 1)))
ARMS = [(f"{name}, peak {p:g}", p, f) for name, f in DOWN.items() for p in PEAKS]; n = len(ARMS); own = np.tile(seeds, n)
o = H.live(np.tile(H.fresh(H.birth(seeds)), (n, 1, 1)), own, end=LENGTH, checks=[LENGTH], recipes=[plan(p, f) for _, p, f in ARMS], group=np.repeat(np.arange(n), N), panel=own, n=32768, last=True, chunk=128)[0]; A, L = o["acc"][:, 0].reshape(n, N), o["last_acc"][:, 0].reshape(n, N)
u = (np.arange(4000) + .5) / 4000; cold = [np.mean(p * np.minimum(u / .05, 1) * f(np.clip((u - .05) / .95, 0, 1)) < .003) for _, p, f in ARMS]
print(f"{N} starts, {LENGTH:,} updates, {time.time() - T0:.0f}s\nway down                 accuracy (sd)    against the straight line at .02    share of updates below rate .003   best quarter   worst quarter   largest last")
for (name, *_), a, l, c in zip(ARMS, A, L, cold): d = a - A[0]; q = np.quantile(d[boot].mean(1), [.025, .975]); s = np.sort(a); print(f"{name:24s} {a.mean():.3f} ({a.std(ddof=1):.3f})   {d.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]          {c:.2f}                               {s[-(N // 4):].mean():.3f}          {s[: N // 4].mean():.3f}           {l.mean():.3f}")
np.savez(OUT + f"/shapes{LENGTH}.npz", arms=[a[0] for a in ARMS], acc=A, last=L); print(f"total {time.time() - T0:.0f}s")
