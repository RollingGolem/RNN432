"""Is heat a ratchet? The same number of updates as one long cooling or as several, each from a peak in a straight line to zero, same starts and data."""
import time
import numpy as np
import az.herd as H
G = globals().get
N, FIRST, LENGTH = G("N", 64), G("FIRST", 6500000), G("LENGTH", 2**18); T0 = time.time(); seeds = FIRST + np.arange(N); boot = np.random.default_rng(1).integers(0, N, (4000, N))
def cycles(peaks, w=.05): L = LENGTH / len(peaks); P = np.array(peaks); return H.recipe(lambda t: P[np.minimum((t // L).astype(int), len(P) - 1)] * np.minimum(t % L / (w * L), 1) * np.minimum(1, (L - t % L) / ((1 - w) * L)))
ARMS = [("one from .02", (.02,)), ("one from .04", (.04,)), ("two from .04", (.04,) * 2), ("four from .04", (.04,) * 4), ("eight from .04", (.04,) * 8), ("four from .03", (.03,) * 4), ("four from .04, .03, .02, .01", (.04, .03, .02, .01))]; n = len(ARMS); own = np.tile(seeds, n)
o = H.live(np.tile(H.fresh(H.birth(seeds)), (n, 1, 1)), own, end=LENGTH, checks=[LENGTH // 8 * k for k in range(1, 9)], recipes=[cycles(p) for _, p in ARMS], group=np.repeat(np.arange(n), N), panel=own, n=32768, last=True, chunk=256); A, L = o[0]["acc"].reshape(n, N, 8), o[0]["last_acc"].reshape(n, N, 8)
print(f"{N} starts, {LENGTH:,} updates, {time.time() - T0:.0f}s\ncoolings                        accuracy (sd)    against one from .02              best quarter   worst quarter   worst   largest last   at the end of each cooling")
for k, (name, p) in enumerate(ARMS): a = A[k, :, -1]; d = a - A[0, :, -1]; q = np.quantile(d[boot].mean(1), [.025, .975]); s = np.sort(a); m = 8 // len(p); print(f"{name:30s}  {a.mean():.3f} ({a.std(ddof=1):.3f})   {d.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]      {s[-(N // 4):].mean():.3f}          {s[: N // 4].mean():.3f}           {s[0]:.3f}   {L[k, :, -1].mean():.3f}          " + " ".join(f"{A[k, :, j].mean():.3f}" for j in range(m - 1, 8, m)))
np.savez(OUT + f"/ratchet{LENGTH}.npz", arms=[a[0] for a in ARMS], acc=A, last=L, W=o[2][:, 0].get().reshape(n, N, 432)); print(f"total {time.time() - T0:.0f}s")
