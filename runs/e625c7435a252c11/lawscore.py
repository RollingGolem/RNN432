"""usage: lawscore.py SCHED.npz LAWTEST.npz   Score the registered test of the clock law on random schedules. The law is fitted on the 105 schedules of schedule.py alone."""
import sys
import numpy as np
from law import clock, fit, schedule
P = 1.4; z = np.load(sys.argv[1]); R = z["recipes"]; X = sorted(int(k[1:]) for k in z.files if k.startswith("x"))
plan = lambda x, p, w: lambda t: p * np.minimum(t / (w * x), 1) * np.minimum(1, np.maximum(0, (x - t) / ((1 - w) * x)))
dev = [(x, plan(x, p, w)) for x in X for p, w in R]; e = 1 - np.concatenate([z[f"x{x}"].mean(1) for x in X]).astype(float); law = {p: fit(dev, e, p) for p in (0, 1, P, 2)}
print("fitted on development schedules, log error = polynomial in log clock: " + "   ".join(f"power {p:g}: {np.round(c, 4).tolist()} miss {m:.3f}" for p, (c, m) in law.items()))
if len(sys.argv) > 2:
    y = np.load(sys.argv[2]); A = y["acc"].astype(float); M, N = A.shape; S = [schedule(k, tuple(int(b) for b in y["budgets"])) for k in range(M)]; E = np.log(1 - A.mean(1)); G = np.random.default_rng(6420); out = {}
    for p, (c, _) in law.items():
        u = np.log([max(clock(x, r, p), 1e-9) for x, r in S]); g = np.polyval(c, u); out[p] = g
    miss = lambda g, k=slice(None): np.sqrt(np.mean((E[k] - g[k]) ** 2)); r2 = lambda g, k=slice(None): 1 - np.mean((E[k] - g[k]) ** 2) / E[k].var(); K = G.integers(0, M, (4000, M)); q = lambda f: np.quantile([f(k) for k in K], [.025, .975])
    names = {0: "updates alone", 1: "distance", P: "the law, power 1.4", 2: "heat"}; print(f"{M} random schedules by {N} starts. accuracy from {A.mean(1).min():.3f} to {A.mean(1).max():.3f}, spread of log error {E.std():.3f}")
    for p, g in out.items(): a, b = q(lambda k: miss(g, k)); print(f"  {names[p]:20s} rms miss of log error {miss(g):.3f} [{a:.3f}, {b:.3f}]   R2 {r2(g):+.3f}   median miss in accuracy {np.median(abs(np.exp(g) - np.exp(E))):.3f}   bias {np.mean(E - g):+.3f}")
    a, b = q(lambda k: miss(out[1], k) - miss(out[P], k)); c, d = q(lambda k: miss(out[2], k) - miss(out[P], k)); held = [miss(out[P]) <= .15 and r2(out[P]) >= .9, a > 0 and c > 0]
    print(f"{'HELD  ' if held[0] else 'FAILED'} 1. The clock predicts any schedule: miss {miss(out[P]):.3f}, predicted at most .15. R2 {r2(out[P]):.3f}, predicted at least .90")
    print(f"{'HELD  ' if held[1] else 'FAILED'} 2. It is neither distance nor heat: extra miss of distance {miss(out[1]) - miss(out[P]):+.3f} [{a:+.3f}, {b:+.3f}], of heat {miss(out[2]) - miss(out[P]):+.3f} [{c:+.3f}, {d:+.3f}], predicted above zero for both")
    early = np.array([(r(np.arange(x)) ** P * (np.arange(x) / x)).sum() / clock(x, r, P) for x, r in S]); rs = np.corrcoef(early, E - out[P])[0, 1]; a, b = q(lambda k: np.corrcoef(early[k], (E - out[P])[k])[0, 1])
    print(f"{'HELD  ' if a > 0 else 'FAILED'} 3. Early spending is worth more: r of the residual with the mean time of spending {rs:+.2f} [{a:+.2f}, {b:+.2f}], predicted above zero")
    ps = np.arange(0, 3.01, .1); fits = [fit(S, np.exp(E), p)[1] for p in ps]; print("refitted on the random schedules themselves, best power " + f"{ps[int(np.argmin(fits))]:.1f}   miss by power " + " ".join(f"{p:g}:{fits[int(round(p * 10))]:.3f}" for p in (0, 1, 1.4, 2, 3)))
