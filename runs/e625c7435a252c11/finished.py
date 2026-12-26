"""usage: finished.py FULL.npz   What separates finished networks, and what grows while the error falls. 64 whole lives, weights at every power of two."""
import sys
import numpy as np
z = np.load(sys.argv[1]); W, ages, E = z["W"], list(z["ages"]), 1 - z["cooled"].astype(float); n = len(W)
X = np.random.default_rng(12).standard_normal((40000, 10)).astype("f"); o = X.argsort(1); P, Q = o[:, -1], o[:, -2]; last = P == 9; old = X[:, :9].argsort(1)  # old[:, -2]: the runner-up before a last maximum
r = lambda a, b: np.corrcoef(a, b)[0, 1]


def run(w):
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16); h = np.zeros((len(X), 16), "f")
    for t in range(10): d = h @ R.T + X[:, t, None] * a; h = np.maximum(d, 0)
    return d, h, h @ O.T, O - O.mean(0)


print("age        error   weight length   error x length   median winning gap of the scores   r between networks: error with length, with gap")
for k, a in enumerate(ages):
    if a < 4096: continue
    L = np.linalg.norm(W[:, k], axis=1); G = []
    for w in W[:, k]: s = np.sort(run(w)[2], 1); G.append(np.median(s[:, -1] - s[:, -2]))
    print(f"{a:9,d}  {E[:, k].mean():.3f}   {L.mean():5.1f}           {E[:, k].mean() * L.mean():.2f}             {np.mean(G):5.1f}                              {r(E[:, k], L):+.2f}  {r(E[:, k], G):+.2f}")
acc = 1 - E[:, -1]; rows = []
for w in W[:, -1]:
    d, h, s, O = run(w); g = s.argmax(1); on = (d > 0).mean(0); v = h.std(0) * np.linalg.norm(O, axis=0); v /= v.sum(); sw = (on > .05) & (on < .95)
    new = X[:, 9] > X[:, :9].max(1); off = ((d > 0)[~new].mean(0) - (d > 0)[new].mean(0) > .5).sum()
    rows.append([(g == Q)[last].mean(), (g == Q)[~last].mean(), (g == old[:, -2])[last].mean(), (g == 9)[last].mean(), (on >= .95).sum(), sw.sum(), v[sw].sum(), off])
T = np.array(rows); order = np.argsort(acc); lo, hi = order[: n // 4], order[-(n // 4):]
print(f"\n{n} networks at {ages[-1]:,}, accuracy {acc.mean():.3f} sd {acc.std(ddof=1):.3f}            weakest quarter   strongest quarter   r with accuracy")
for i, name in enumerate(("right when the largest comes last", "right on all other inputs", "keeps the old runner-up when the largest comes last", "answers the newcomer itself", "units always on", "units that switch", "share of the answer carried by switching units", "units a last new maximum shuts off")):
    print(f"  {name:52s} {T[lo, i].mean():8.3f}         {T[hi, i].mean():8.3f}         {r(T[:, i], acc):+.2f}")
print(f"share of the variance in accuracy carried by inputs with the largest last {last.mean() * np.cov(T[:, 0], acc)[0, 1] / acc.var(ddof=1):.2f} (they are {last.mean():.2f} of inputs)")
