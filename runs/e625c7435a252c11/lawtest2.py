"""usage: run.py OUT lawtest2, then lawtest2.py SCHED.npz LAWTEST.npz [LAWTEST2.npz [FRONTIER.npz]]
Registered test of the clock with timing on 105 harder schedules: six random rates between .0005 and .04, budgets from 1,024 to 65,536, every second one with jumps instead of slopes.
log(error) = quadratic in log(sum of rate^1.3 (share of training done)^-.45), fitted on the 205 earlier schedules."""
import sys, time
import numpy as np
P, Q, BUDGETS, M = 1.3, .45, (1024, 2048, 4096, 8192, 16384, 32768, 65536), 105


def schedule2(k):
    g = np.random.default_rng([2026, 1, k]); x = BUDGETS[k % 7]; end = g.uniform(.1, .4); knots = np.sort(np.r_[0, g.uniform(0, 1, 4), 1]) * x; v = g.uniform(np.log(.0005), np.log(.04), 6); jump = k // 7 % 2
    f = (lambda t: v[np.clip(np.searchsorted(knots, t, "right") - 1, 0, 5)]) if jump else (lambda t: np.interp(t, knots, v))
    return x, lambda t: np.exp(f(np.asarray(t, float))) * np.clip((x - np.asarray(t, float)) / (end * x), 0, 1), jump


def clock(x, f): t = np.arange(x) + .5; return np.log((f(t) ** P * (t / x) ** -Q).sum())


if "OUT" in globals():
    import az.herd as H
    N, FIRST = globals().get("N", 32), globals().get("FIRST", 6470000); T0 = time.time(); seeds = FIRST + np.arange(N); W = H.fresh(H.birth(seeds)); A = np.zeros((M, N)); top = globals().get("TOP", 7)
    for b, x in enumerate(BUDGETS[:top]):
        ks = list(range(b, M, 7)); n = len(ks); own = np.tile(seeds, n)
        A[ks] = H.live(np.tile(W, (n, 1, 1)), own, end=x, checks=[x], recipes=[H.recipe(schedule2(k)[1]) for k in ks], group=np.repeat(np.arange(n), N), panel=own, n=32768, chunk=256)[0]["acc"][:, 0].reshape(n, N); print(f"{x:6,} updates: {n} schedules done   {time.time() - T0:.0f}s", flush=True)
    np.savez(OUT + "/lawtest2.npz", acc=A, seeds=seeds)
elif __name__ == "__main__":
    import law
    z, y = np.load(sys.argv[1]), np.load(sys.argv[2]); X = sorted(int(k[1:]) for k in z.files if k.startswith("x")); tri = lambda x, p, w=.05: lambda t: p * np.minimum(t / (w * x), 1) * np.clip((x - t) / ((1 - w) * x), 0, 1)
    c = [clock(x, tri(x, p, w)) for x in X for p, w in z["recipes"]] + [clock(*law.schedule(k, tuple(int(b) for b in y["budgets"]))) for k in range(len(y["acc"]))]; e = np.log(1 - np.concatenate([np.concatenate([z[f"x{x}"].mean(1) for x in X]), y["acc"].mean(1)]).astype(float))
    K = np.polyfit(c, e, 2); print(f"fitted on {len(e)} schedules: {np.round(K, 4).tolist()}, miss {np.sqrt(np.mean((np.polyval(K, c) - e) ** 2)):.3f}")
    for x in (65536, 131072, 262144, 2**20): print(f"{x:9,d}  " + "   ".join(f"peak {p:g}: {1 - np.exp(np.polyval(K, clock(x, tri(x, p)))):.3f}" for p in (.01, .02, .03, .06)))
    if len(sys.argv) > 3:
        A = np.load(sys.argv[3])["acc"].astype(float); S = [schedule2(k) for k in range(M)]; E = np.log(1 - A.mean(1)); G = np.polyval(K, [clock(x, f) for x, f, _ in S]); j = np.array([s[2] for s in S]); r2 = lambda k: 1 - np.mean((E[k] - G[k]) ** 2) / E[k].var(); ok = []
        for name, k, bar in (("slopes", np.where(j == 0)[0], .95), ("jumps", np.where(j == 1)[0], .90)):
            q = np.quantile([r2(k[i]) for i in np.random.default_rng(0).integers(0, len(k), (4000, len(k)))], [.025, .975]); ok.append(r2(k) >= bar); print(f"{'HELD  ' if ok[-1] else 'FAILED'} {name}: {len(k)} schedules, accuracy {A[k].mean(1).min():.3f} to {A[k].mean(1).max():.3f}, miss of log error {np.sqrt(np.mean((E[k] - G[k]) ** 2)):.3f}, explained {r2(k):.3f} [{q[0]:.3f}, {q[1]:.3f}], predicted at least {bar:.2f}. median miss in accuracy {np.median(abs(np.exp(E[k]) - np.exp(G[k]))):.3f}")
        t = np.array([(f(np.arange(x)) * np.arange(x) / x).sum() / f(np.arange(x)).sum() for x, f, _ in S]); r = np.corrcoef(t, E - G)[0, 1]; ok.append(abs(r) <= .3); print(f"{'HELD  ' if ok[-1] else 'FAILED'} timing is used up: r of what is left with the mean time of spending {r:+.2f}, predicted within .3 of zero")
