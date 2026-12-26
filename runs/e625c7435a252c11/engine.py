"""Is the noise of small batches the engine of progress or only its cost? Every arm takes the mean step of Adam at 1,024 rows, and the batch size alone sets the noise around it.
Adam divides by sqrt(g^2 + s^2/B). Scaling the noise part of its estimate by B/1024 (with m^2 for g^2) gives every batch size the 1,024-row divisor while staying adaptive."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, AGES, SPAN, COOL, RATE = G("N", 256), G("FIRST", 6410000), G("AGES", (4096, 16384, 65536)), G("SPAN", 8192), G("COOL", 1024), G("RATE", .01)
ROWS = G("ROWS", (256, 512, 1024, 2048, 4096)); T0 = time.time(); seeds = FIRST + np.arange(N); boot = np.random.default_rng(1).integers(0, N, (4000, N))
src = H.SOURCE
for a, b in (("*U*10;", "*U*11;"), ("++u,c+=10", "++u,c+=11"), ("const float n=c[0]*w[I]-c[1]*m/(sqrtf(v)*c[2]+c[5]);", "const float mm=m*m, n=c[0]*w[I]-c[1]*m/(sqrtf(mm+c[10]*fmaxf(v-mm,0.f))*c[2]+c[5]);")): assert src.count(a) == 1, a; src = src.replace(a, b)
H.TRAIN = cp.RawModule(code=src, options=("-ftz=true", "-prec-div=false", "-prec-sqrt=false")).get_function("train")
def rule(rate, k=1.0): base = H.recipe(rate); return lambda t: np.concatenate([base(t), np.full((len(t), 1), k)], 1)
ci = lambda d: "{:+.4f} [{:+.4f}, {:+.4f}]".format(d.mean(), *np.quantile(d[boot[:, : len(d)]].mean(1), [.025, .975]))
S, t, out = cp.asarray(H.fresh(H.birth(seeds))), 0, {}
for AGE in AGES:
    while t < AGE: H.advance(S, seeds, t, 256, [rule(H.arc_rate)]); t += 256
    fall = rule(lambda u: RATE * np.clip(1 - (u - AGE) / COOL, 0, 1)); E = S.copy(); H.advance(E, seeds, AGE, COOL, [fall]); start = H.test(E, seeds, AGE, 32768)[0]
    print(f"\n{N} networks at {AGE:,}: raw {H.test(S, seeds, AGE, 32768)[0].mean():.3f}, cooled {start.mean():.3f}. {SPAN:,} more updates at rate {RATE}, then {COOL:,} cooling. every arm takes the same mean step   {time.time() - T0:.0f}s\nrows   noise   hot   averaged   cooled   gain over cooling at once       against 1,024 rows")
    rate = lambda u: RATE * np.clip((AGE + SPAN + COOL - u) / COOL, 0, 1); R = {}
    for b in ROWS:
        E, u = S.copy(), AGE
        while u < AGE + SPAN: H.advance(E, seeds, u, 256, [rule(rate, b / 1024)], rows=b); u += 256
        hot, avg = H.test(E, seeds, u, 32768)[0], H.test(E, seeds, u, 32768, which=3)[0]
        moved = float(cp.linalg.norm(E[:, 0] - S[:, 0], axis=1).mean()); H.advance(E, seeds, u, COOL, [rule(rate, b / 1024)], rows=b); R[b] = (hot, avg, H.test(E, seeds, u, 32768)[0], moved)
    for b in ROWS: h, a, c, mv = R[b]; out[f"{AGE} {b}"] = c; print(f"{b:5d}  x{(1024 / b) ** .5:.2f}   {h.mean():.3f}   {a.mean():.3f}     {c.mean():.3f}   {ci(c - start)}   {ci(c - R[1024][2])}   weights moved {mv:.2f}", flush=True)
np.savez(OUT + "/engine.npz", **out); print(f"\ntotal {time.time() - T0:.0f}s")
