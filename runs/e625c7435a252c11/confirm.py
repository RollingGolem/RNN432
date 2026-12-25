"""Registered confirmation of the study `destiny` on fresh starts. Every prediction is scored as written in the plan."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
FIRST, N, M, C = globals().get("FIRST", 6310000), globals().get("N", 192), globals().get("M", 64), 24; END = 2**17; FIN = [END - 2048, END - 1024, END]; T0 = time.time(); rows = []
seeds = FIRST + np.arange(N); g = np.random.default_rng(6310); I = g.integers(0, N, (4000, N)); r = lambda a, b: np.corrcoef(a, b)[0, 1]
ci = lambda f, n=N: np.quantile([f(i) for i in np.random.default_rng(6311).integers(0, n, (1000, n))], [.025, .975])


def say(name, text, ok): rows.append(ok); print(f"{'HELD  ' if ok else 'FAILED'} {name}\n         {text}", flush=True)


def runs(W, X, part=64):
    """Scores and last gates of many networks on shared inputs."""
    for k in range(0, len(W), part):
        w = cp.asarray(W[k : k + part], cp.float32); a, R, O = w[:, :16], w[:, 16:272].reshape(-1, 16, 16), w[:, 272:].reshape(-1, 10, 16); h = cp.zeros((len(w), len(X), 16), cp.float32)
        for t in range(10): z = h @ R.swapaxes(1, 2) + X[None, :, t, None] * a[:, None]; h = cp.maximum(z, 0)
        yield h @ O.swapaxes(1, 2), z, h, O


# One life each, a copy forked onto other data at 8,192, and a copy with extra practice on last-place maxima.
W = H.birth(seeds); S = H.fresh(W); practice = H.recipe(practice=0.25)
o, k0, E = H.live(np.concatenate([S, S]), np.tile(seeds, 2), end=END, checks=[8192, 16384, *FIN], keep=(8192, 16384), last=True, recipes=(H.ARC, practice), group=np.repeat([0, 1], N), panel=np.tile(seeds, 2), n=16384, chunk=256)
A, L = o["acc"].reshape(2, N, -1), o["last_acc"].reshape(2, N, -1); D, DL = A[:, :, -3:].mean(2), L[:, :, -3:].mean(2); at8 = k0[8192][:N]; at16 = k0[16384][:N]; end = E[:N, 0].get()
f = H.live(at8, seeds + 10**6, begin=8192, end=END, checks=FIN, panel=seeds, n=16384, chunk=256)[0]["acc"].mean(1); print(f"{time.time() - T0:.0f}s {N} fresh starts. accuracy at 131,072 {D[0].mean():.3f} sd {D[0].std(ddof=1):.3f}", flush=True)
v, s = r(A[0, :, 0], D[0]), r(f, D[0]); qv, qs = ci(lambda i: r(A[0, i, 0], D[0][i])), ci(lambda i: r(f[i], D[0][i]))
say("1. Sealed but invisible at 8,192", f"own accuracy at 8,192 against the end r {v:+.2f} [{qv[0]:+.2f}, {qv[1]:+.2f}], predicted -.15 to .25. copy on other data from 8,192 r {s:+.2f} [{qs[0]:+.2f}, {qs[1]:+.2f}], predicted at least .85", -.15 <= v <= .25 and s >= .85)
X = cp.asarray(np.random.default_rng(6312).standard_normal((131072, 10)), cp.float32); q = X.argsort(1); p1, p2 = q[:, -1], q[:, -2]; cell = p1 * 10 + p2; cnt = cp.bincount(cell, minlength=100); cells = []; sw = []
for z, last, h, O in runs(end, X):
    ok = (z.argmax(2) == p2[None]); cells.append(cp.stack([cp.bincount(cell, weights=o_.astype(cp.float32), minlength=100) / cp.maximum(cnt, 1) for o_ in ok]).get())
    on = (last > 0).mean(1); vo = h.std(1) * cp.linalg.norm(O - O.mean(1, keepdims=True), axis=1); vo = vo / vo.sum(1, keepdims=True); sw.append((vo * ((on > .05) & (on < .95))).sum(1).get())
cells, sw = np.concatenate(cells), np.concatenate(sw); lab = [i for i in range(100) if i // 10 != i % 10]; Q = cells[:, lab]; noise = (Q * (1 - Q) / cnt.get()[lab]).mean(0).sum(); U, e, V = np.linalg.svd(Q - Q.mean(0), full_matrices=False); e = e**2 / (N - 1); share = (e[0] - noise / 90) / (e.sum() - noise); V = V[0] * np.sign(V[0].sum())
load = np.array([V[[k for k, i in enumerate(lab) if i // 10 == p]].mean() for p in range(10)]) * 90**.5; acc = np.array([(cells[k, lab] * cnt.get()[lab]).sum() / cnt.get()[lab].sum() for k in range(N)]); wl = cnt.get()[90:99].sum() / cnt.get()[lab].sum(); la = (cells[:, 90:99] * cnt.get()[90:99]).sum(1) / cnt.get()[90:99].sum(); part = wl * np.cov(la, acc)[0, 1] / acc.var(ddof=1)
say("2. The largest difference between networks is how fast they take in a late maximum", f"first factor holds {share:.2f} of the differences over 90 placements, predicted at least .30 at this age. mean loading by position of the largest {load.round(2).tolist()}, predicted largest at 9 and at least three times position 0. inputs with the largest last carry {part:.2f} of the variance in accuracy, predicted .15 to .40", share >= .3 and load.argmax() == 9 and load[9] >= 3 * load[0] and .15 <= part <= .4)
d, dl = D[1] - D[0], DL[1] - DL[0]; qd, ql = np.quantile(d[I].mean(1), [.025, .975]), np.quantile(dl[I].mean(1), [.025, .975])
say("3. Practice moves competence and does not add any", f"last-place skill {dl.mean():+.3f} [{ql[0]:+.3f}, {ql[1]:+.3f}], predicted at least +.08. overall {d.mean():+.4f} [{qd[0]:+.4f}, {qd[1]:+.4f}], predicted within .012 of zero", dl.mean() >= .08 and abs(d.mean()) <= .012)
c = r(sw, D[0]); qc = ci(lambda i: r(sw[i], D[0][i])); say("4. A finished network is as good as its switches", f"share of the answer carried by switching units against accuracy r {c:+.2f} [{qc[0]:+.2f}, {qc[1]:+.2f}], predicted at least .45", c >= .45)
cool = H.live(at16, seeds, begin=16384, end=18432, checks=[18432], recipes=(H.recipe(lambda t: H.arc_rate(16384) * np.maximum(0, 1 - (t - 16384) / 2048)),), n=16384, chunk=256)[0]["acc"][:, 0]; now = A[0, :, 1]
say("5. Heat is a small tax and not what separates networks", f"cooling at 16,384 lifts accuracy by {(cool - now).mean():+.3f}, predicted +.025 to +.065. raw against cooled r {r(now, cool):+.2f}, predicted at least .90", .025 <= (cool - now).mean() <= .065 and r(now, cool) >= .9)
# Forks: 1% shakes of the first M networks at three ages, judged at 49,152.
J = seeds[:M]; b, kept, _ = H.live(S[:M], J, end=49152, checks=[48128, 49152], keep=(2048, 8192, 32768), average=True, n=16384, chunk=256); between = b["avg_acc"].mean(1).var(ddof=1); P = X[:512]; out = {}
for age in (2048, 8192, 32768):
    K = kept[age]; rms = np.concatenate([np.repeat(np.sqrt((K[:, 0, s_] ** 2).mean(1, keepdims=True)), m, 1) for s_, m in ((slice(0, 16), 16), (slice(16, 272), 256), (slice(272, 432), 160))], 1); B = np.repeat(K[:, None], C, 1); B[:, 1:, 0] += .01 * g.standard_normal((M, C - 1, 432)) * rms[:, None]; B[:, :, 3] = B[:, :, 0]
    u, _, Z = H.live(B.reshape(-1, 4, 432), np.repeat(J, C), begin=age, end=49152, checks=[48128, 49152], average=True, n=16384, chunk=256); a = u["avg_acc"].mean(1).reshape(M, C); G = [(z - z.mean(2, keepdims=True), (l > 0).mean(1)) for z, l, _, _ in runs(Z[:, 0].get(), P)]; sc, on = cp.concatenate([x for x, _ in G]).reshape(M, C, -1), cp.concatenate([x for _, x in G]).reshape(M, C, 16)
    dim = []
    for i in range(M): y = sc[i] - sc[i].mean(0); w = cp.maximum(cp.linalg.eigvalsh((y @ y.T).astype(cp.float64)), 0).get(); dim.append(w.sum() ** 2 / (w**2).sum())
    out[age] = (a.var(1, ddof=1), ((on.max(1) - on.min(1)) > .1).sum(1).get(), np.array(dim))
und = {k: v[0].mean() / between for k, v in out.items()}; tot = sum(out[k][0].sum() for k in (2048, 8192)); inside = sum(out[k][0][out[k][1] > 0].sum() for k in (2048, 8192)) / tot; md = {k: float(np.median(v[2])) for k, v in out.items()}
say("6. What is still open are forks, and a fork is a unit choosing its role", f"undecided share of variance at 2,048 {und[2048]:.3f}, at 8,192 {und[8192]:.3f} (predicted at most .12), at 32,768 {und[32768]:.4f} (at most .01). variance among copies in networks where a unit splits {inside:.2f} (at least .90). effective directions {md[2048]:.1f} and {md[8192]:.1f} (at most 3). units that split {out[2048][1].mean():.1f}, {out[8192][1].mean():.1f}, {out[32768][1].mean():.1f}", und[8192] <= .12 and und[32768] <= .01 and inside >= .9 and md[2048] <= 3 and md[8192] <= 3)
np.savez(OUT + "/confirm.npz", seeds=seeds, acc=A, last=L, fork=f, cells=cells, switches=sw, cooled=cool, end=end, **{f"var{k}": v[0] for k, v in out.items()}, **{f"split{k}": v[1] for k, v in out.items()}, **{f"dim{k}": v[2] for k, v in out.items()}, between=between)
print(f"\n{sum(rows)} of {len(rows)} predictions held\ntotal {time.time() - T0:.0f}s")
