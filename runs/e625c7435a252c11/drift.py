"""Random nudges heal. Do steady ones? From 8,192 on, change one setting of training a little and keep it changed. Same data for every arm."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 160); FIRST = globals().get("FIRST", 5947000); AGE = globals().get("AGE", 8192); END = globals().get("END", 65536); T0 = time.time(); seeds = FIRST + np.arange(N); FIN = [END - 2048, END - 1024, END]
o, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=END, checks=FIN, keep=(AGE,), average=True, n=16384, chunk=256); D = o["avg_acc"].mean(1); S = kept[AGE]; g = np.random.default_rng(5947)
arc = H.arc_rate; k = lambda v: H.recipe(lambda t: v * arc(t)); R = {"nothing": H.ARC, **{f"rate x{v:g}": k(v) for v in (.5, .8, .9, .95, .98, 1.02, 1.05, 1.1, 1.25)}, "momentum .8": H.recipe(b1=.8), "momentum .95": H.recipe(b1=.95), "scale memory .99": H.recipe(b2=.99), "weight decay 0": H.recipe(decay=0.), "weight decay x10": H.recipe(decay=1e-2), "label smoothing .02": H.recipe(smooth=.02)}
rms = np.concatenate([np.repeat(np.sqrt((S[:, 0, s] ** 2).mean(1, keepdims=True)), m, 1) for s, m in ((slice(0, 16), 16), (slice(16, 272), 256), (slice(272, 432), 160))], 1); E = g.standard_normal((N, 432)) * rms
def shaken(z): A = S.copy(); A[:, 0] += z * E; A[:, 3] = A[:, 0]; return A
arms = [(n, S, seeds, i) for i, n in enumerate(R)] + [("other data", S, seeds + 10**6, 0)] + [(f"one shake of {z:.0%}", shaken(z), seeds, 0) for z in (.01, .05)]; n = len(arms)
q = H.live(np.concatenate([a[1] for a in arms]), np.concatenate([a[2] for a in arms]), begin=AGE, end=END, checks=FIN, average=True, n=16384, chunk=256, recipes=list(R.values()), group=np.repeat([a[3] for a in arms], N), panel=np.tile(seeds, n))[0]["avg_acc"].mean(1).reshape(n, N)
I = g.integers(0, N, (2000, N)); r = lambda a, b: np.corrcoef(a, b)[0, 1]; out = {}
def say(name, L):
    d = L - D; c = np.quantile([r(L[i], D[i]) for i in I], [.025, .975]); m = np.quantile(d[I].mean(1), [.025, .975]); out[name] = L
    print(f"  {name:24s} identity r {r(L, D):+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]   average {d.mean():+.4f} [{m[0]:+.4f}, {m[1]:+.4f}]", flush=True)
print(f"{N} networks changed from {AGE} on, judged near {END}. {D.mean():.3f} sd {D.std():.3f}   {time.time() - T0:.0f}s")
for a, L in zip(arms, q): say(a[0], L)
for rows in (256, 512, 768, 896, 1152, 1536, 2048):
    say(f"{rows} rows per update", H.live(S, seeds, begin=AGE, end=END, checks=FIN, rows=rows, average=True, n=16384, chunk=256)[0]["avg_acc"].mean(1))
np.savez(OUT + "/drift.npz", names=list(out), L=np.stack(list(out.values())), D=D, seeds=seeds); print(f"total {time.time() - T0:.0f}s")
