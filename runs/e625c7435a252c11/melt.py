"""Can heat undo destiny? Networks whose end is settled are held at a higher rate, then cooled to zero. Two copies per rate see different data.
If the copies still agree with the intact network, heat only shook it. If they agree with each other less than with their own past, the end was dealt again."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, AGE, HOT, COOL, HEAT = G("N", 256), G("FIRST", 6450000), G("AGE", 32768), G("HOT", 8192), G("COOL", 24576), G("HEAT", (.005, .01, .02, .03, .04, .06)); T0 = time.time(); seeds = FIRST + np.arange(N); END = AGE + HOT + COOL
S = cp.asarray(H.fresh(H.birth(seeds)))
for t in range(0, AGE, 256): H.advance(S, seeds, t, 256)
r = lambda a, b: np.corrcoef(a, b)[0, 1]; boot = np.random.default_rng(1).integers(0, N, (2000, N)); q = lambda f: "[{:+.2f}, {:+.2f}]".format(*np.quantile([f(i) for i in boot[:500]], [.025, .975])); m = lambda d: "{:+.4f} [{:+.4f}, {:+.4f}]".format(d.mean(), *np.quantile(d[boot].mean(1), [.025, .975]))
def go(recipes, group, stream, S):
    o = H.live(S, stream, begin=AGE, end=END, checks=[AGE + HOT, END], recipes=recipes, group=group, panel=np.tile(seeds, len(S) // N), n=32768, last=True, chunk=256); return o[0]["acc"], o[0]["last_acc"], o[2][:, 0].get()
now = H.test(S, seeds, AGE, 32768, which=3)[0]; base = H.recipe(lambda t: H.arc_rate(AGE) * np.clip((END - t) / (END - AGE), 0, 1))
(a0, l0, W0) = go([base], None, np.concatenate([seeds, seeds + 10**6]), cp.tile(S, (2, 1, 1))); A0, B0 = a0[:N, 1], a0[N:, 1]
print(f"{N} networks at {AGE:,}, averaged {now.mean():.3f} sd {now.std(ddof=1):.3f}. never reheated, cooled from there to {END:,}: {A0.mean():.3f} sd {A0.std(ddof=1):.3f}, copies on other data r {r(A0, B0):+.2f}   {time.time() - T0:.0f}s")
n = len(HEAT); R = [H.recipe(lambda t, h=h: np.where(t < AGE + HOT, H.arc_rate(AGE) + (h - H.arc_rate(AGE)) * np.minimum((t - AGE) / 512, 1), h * np.clip((END - t) / COOL, 0, 1))) for h in HEAT]
a, l, W = go(R, np.repeat(np.arange(n), 2 * N), np.tile(np.concatenate([seeds, seeds + 10**6]), n), cp.tile(S, (2 * n, 1, 1))); a, l = a.reshape(n, 2, N, 2), l.reshape(n, 2, N, 2); third = np.argsort(np.argsort(now)) * 3 // N  # known before heating
print(f"held for {HOT:,} updates at   raw while hot   after cooling (sd)     change                          r with never reheated        r between copies on two data   change of poor / middle / rich third at reheating   largest last")
for k, h in enumerate(HEAT):
    x, y = a[k, 0, :, 1], a[k, 1, :, 1]; d = (x + y) / 2 - (A0 + B0) / 2
    print(f"   {h:<8g}                   {a[k, 0, :, 0].mean():.3f}           {x.mean():.3f} ({x.std(ddof=1):.3f})      {m(d)}   {(r(x, A0) + r(y, B0)) / 2:+.2f} {q(lambda i: (r(x[i], A0[i]) + r(y[i], B0[i])) / 2)}     {r(x, y):+.2f} {q(lambda i: r(x[i], y[i]))}       {', '.join(f'{d[third == j].mean():+.3f}' for j in range(3))}   {l[k, 0, :, 1].mean() - l0[:N, 1].mean():+.3f}", flush=True)
np.savez(OUT + "/melt.npz", heat=HEAT, seeds=seeds, now=now, base=a0, acc=a, last=l, last0=l0, W=W.reshape(n, 2, N, 432), W0=W0); print(f"total {time.time() - T0:.0f}s")
