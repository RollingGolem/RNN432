"""Does destiny keep the clock of learning? Copies are forked onto other data at several ages under a hot schedule made for LENGTH updates."""
import time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, LENGTH, PEAKS = G("N", 160), G("FIRST", 6460000), G("LENGTH", 16384), G("PEAKS", (.01, .03)); T0 = time.time(); seeds = FIRST + np.arange(N); r = lambda a, b: np.corrcoef(a, b)[0, 1]; I = np.random.default_rng(1).integers(0, N, (1000, N))
AGES = [a for a in (0, 64, 128, 256, 512, 1024, 2048, 4096, 8192) if a < LENGTH]; keep = {}
for p in PEAKS:
    rate = lambda t: p * np.minimum(t / (.05 * LENGTH), 1) * np.minimum(1, np.maximum(0, (LENGTH - t) / (.95 * LENGTH))); R = [H.recipe(rate)]; S = cp.asarray(H.fresh(H.birth(seeds))); t, forks, now = 0, [], {}
    for a in AGES + [LENGTH]:
        while t < a: n = min(64, a - t); H.advance(S, seeds, t, n, R); t += n
        if a < LENGTH: forks.append(S.copy()); now[a] = H.test(S, seeds, a, 16384, which=3)[0]
    end = H.test(S, seeds, LENGTH, 32768)[0]; F, t, live = cp.concatenate(forks), 0, 0; own = np.tile(seeds + 10**6, len(AGES))
    for a, b in zip(AGES, AGES[1:] + [LENGTH]):
        live += N; t = a
        while t < b: n = min(64, b - t); part = F[:live]; H.advance(part, own[:live], t, n, R); t += n
    E = H.test(F, np.tile(seeds, len(AGES)), LENGTH, 32768)[0].reshape(len(AGES), N); keep |= {f"end{p}": end, f"forks{p}": E}
    print(f"peak {p:g}, {LENGTH:,} updates, {N} starts: end {end.mean():.3f} sd {end.std(ddof=1):.3f}   {time.time() - T0:.0f}s\n     age   clock   settled, r between copies   visible, r of accuracy at that age with the end")
    for a, e in zip(AGES, E): q = np.quantile([r(e[i], end[i]) for i in I], [.025, .975]); c = (rate(np.arange(a, dtype=float)) ** 1.4).sum(); print(f"  {a:6,d}  {c:6.2f}   {r(e, end):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]          " + (f"{r(now[a], end):+.2f}   accuracy {now[a].mean():.3f}" if a else ""), flush=True)
np.savez(OUT + "/hotforks.npz", ages=AGES, **keep); print(f"total {time.time() - T0:.0f}s")
