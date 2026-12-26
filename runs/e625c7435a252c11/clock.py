"""Which clock does learning keep? Networks of one age continue at constant rates, then cool to rate zero.
Progress is compared at equal updates, equal distance (sum of rates) and equal heat (sum of squared rates)."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, AGES, SPAN, COOL = G("N", 160), G("FIRST", 6400000), G("AGES", (4096, 16384, 65536)), G("SPAN", 65536), G("COOL", 1024)
RATES, ROWS = G("RATES", (.0025, .005, .01, .02)), G("ROWS", {16384: (256, 4096)}); T0 = time.time(); seeds = FIRST + np.arange(N); boot = np.random.default_rng(1)
def fall(r, t0): return H.recipe(lambda t: r * np.clip(1 - (t - t0) / COOL, 0, 1))
def cooled(S, stream, t, rates, group, rows=1024):
    S = S.copy(); H.advance(S, stream, t, COOL, [fall(r, t) for r in rates], group, rows=rows); return H.test(S, np.tile(seeds, len(S) // N), t + COOL, 32768)[0].reshape(-1, N)
def spent(p, A):  # sum of rate^p before age A under ARC's recipe
    return (H.arc_rate(np.arange(A)) ** p).sum() if p else A
def collapse(points, acc, ps=np.arange(0, 4.01, .1)):
    """points are (age, rate, updates, rows). Smallest scatter around one smooth curve of log error against log clock."""
    y, res = np.log(1 - acc.mean(1)), []
    for p in ps:
        x = np.log([spent(p, A) + r**p * (d + COOL / (p + 1)) for A, r, d, _ in points]); x = (x - x.mean()) / x.std(); res.append(np.sqrt(np.mean((y - np.polyval(np.polyfit(x, y, 2), x)) ** 2)))
    return ps, np.array(res)
S = cp.asarray(H.fresh(H.birth(seeds))); t, P, L = 0, [], []
for A in AGES:
    while t < A: H.advance(S, seeds, t, min(256, A - t)); t += min(256, A - t)
    for rows in (1024, *ROWS.get(A, ())):
        rates = RATES if rows == 1024 else (.005, .01); span = SPAN if rows == 1024 else SPAN // 4; n = len(rates); group = np.repeat(np.arange(n), N); own = np.tile(seeds, n); E = cp.tile(S, (n, 1, 1)); u = A
        stops = [0] + [2**k for k in range(10, 40) if 2**k <= span]
        for d in stops:
            while u < A + d: c = min(256, A + d - u); H.advance(E, own, u, c, [H.recipe(lambda t, r=r: r + 0 * t) for r in rates], group, rows=rows); u += c
            a = cooled(E, own, u, rates, group, rows)
            for r, v in zip(rates, a): P.append((A, r, d, rows)); L.append(v)
        T = {(r, d): v.mean() for (a_, r, d, b), v in zip(P, L) if a_ == A and b == rows}
        print(f"\nfrom {A:,} on, {rows} rows per update: cooled accuracy after so many updates at a constant rate   {time.time() - T0:.0f}s\n   rate   " + "".join(f"{d:>8,}" for d in stops))
        for r in rates: print(f"  {r:<7g} " + "".join(f"{T[r, d]:8.3f}" for d in stops), flush=True)
L = np.array(L); np.savez(OUT + "/clock.npz", points=np.array(P), acc=L, cool=COOL)
for A in (*AGES, None):
    k = [i for i, q in enumerate(P) if q[3] == 1024 and (A is None or q[0] == A) and q[1] <= .0101]; k2 = [i for i, q in enumerate(P) if q[3] == 1024 and (A is None or q[0] == A)]
    for name, kk in (("rates to .01", k), ("all rates", k2)):
        ps, res = collapse([P[i] for i in kk], L[kk]); b = []
        for _ in range(200): j = boot.integers(0, N, N); q, s = collapse([P[i] for i in kk], L[kk][:, j]); b.append(q[s.argmin()])
        print(f"{'all ages' if A is None else f'from {A:,}':12s} {name:13s} best power {ps[res.argmin()]:.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]   scatter of log error by power " + " ".join(f"{p:g}:{res[int(round(p * 10))]:.3f}" for p in (0, .5, 1, 1.5, 2, 2.5, 3)))
print(f"total {time.time() - T0:.0f}s")
