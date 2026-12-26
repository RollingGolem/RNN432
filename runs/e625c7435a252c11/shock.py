"""Why does a sudden rise of the rate break a network? A cold network is heated over RAMP updates, held, and cooled slowly, with Adam's usual memory of squared gradients (.999) and a shorter one (.99)."""
import time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, AGE, COLD, HOT, COOL, PEAK = G("N", 96), G("FIRST", 6520000), G("AGE", 16384), G("COLD", 4096), G("HOT", 4096), G("COOL", 16384), G("PEAK", .03); T0 = time.time(); seeds = FIRST + np.arange(N); A, B = AGE + COLD, AGE + COLD + HOT; END = B + COOL; LOW = .001; I = np.random.default_rng(1).integers(0, N, (4000, N))
def rise(ramp): return lambda t: np.where(t < A, LOW, np.where(t < B, LOW + (PEAK - LOW) * np.minimum((t - A + 1) / max(ramp, 1), 1), PEAK * np.clip((END - t) / COOL, 0, 1)))
ARMS = [("never heated", lambda t: LOW * np.clip((END - t) / COOL, 0, 1), .999)] + [(f"over {r:,} updates" if r else "in one update", rise(r), b) for b in (.999, .99) for r in (0, 16, 64, 256, 1024)]
S = cp.asarray(H.fresh(H.birth(seeds)))
for t in range(0, AGE, 256): H.advance(S, seeds, t, 256)
n = len(ARMS); own = np.tile(seeds, n); E = cp.tile(S, (n, 1, 1)); group = np.repeat(np.arange(n), N); R = [H.recipe(f, b2=b) for _, f, b in ARMS]; t, far = AGE, 0
while t < A: H.advance(E, own, t, 256, R, group); t += 256
cold = E[:, 0].copy()
for u in range(64):  # the longest stride per weight over 8 updates, in units of the rate
    old = E[:, 0].copy(); H.advance(E, own, t, 8, R, group); t += 8; r = np.repeat([f(np.arange(t - 8, t, dtype=float)).sum() for _, f, _ in ARMS], N); far = cp.maximum(far, cp.abs(E[:, 0] - old).max(1) / cp.asarray(r))
soon = H.test(E, own, t, 16384)[0].reshape(n, N)
while t < END: H.advance(E, own, t, 256, R, group); t += 256
a = H.test(E, own, END, 32768)[0].reshape(n, N); far = far.get().reshape(n, N)
print(f"{N} networks grown to {AGE:,}, held at {LOW} for {COLD:,}, heated to {PEAK}, held to {B:,}, cooled to zero at {END:,}   {time.time() - T0:.0f}s\nmemory   heated                  after 512 updates   at the end (sd)    against never heated           worst     longest stride of any weight, in rates per update")
for (name, _, b), s, v, f in zip(ARMS, soon, a, far): d = v - a[0]; q = np.quantile(d[I].mean(1), [.025, .975]); print(f"{b:<6g}   {name:22s}  {s.mean():.3f}               {v.mean():.3f} ({v.std(ddof=1):.3f})   {d.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]   {v.min():.3f}     {np.median(f):.1f}")
np.savez(OUT + "/shock.npz", arms=[f"{m} {b}" for m, _, b in ARMS], end=a, soon=soon, stride=far); print(f"total {time.time() - T0:.0f}s")
