"""usage: wall.py FRONTIER.npz   What limits long hot training? The networks of frontier.py by quarters of accuracy, with the structure of each group."""
import sys
import numpy as np
z = np.load(sys.argv[1]); P = z["peaks"]; T = sorted(int(k[3:]) for k in z.files if k.startswith("acc")); X = np.random.default_rng(12).standard_normal((12000, 10)).astype("f"); o = X.argsort(1); last, Q = o[:, -1] == 9, o[:, -2]; new = X[:, 9] > X[:, :9].max(1); r = lambda a, b: np.corrcoef(a, b)[0, 1]
def look(w):
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16); h = np.zeros((len(X), 16), "f")
    for t in range(10): d = h @ R.T + X[:, t, None] * a; h = np.maximum(d, 0)
    y = h @ O.T; g, s = y.argmax(1), np.sort(y, 1); return (g == Q)[last].mean(), (g == Q)[~last].mean(), ((d > 0).mean(0) >= .95).sum(), ((d > 0)[~new].mean(0) - (d > 0)[new].mean(0) > .5).sum(), np.median(s[:, -1] - s[:, -2])
print("updates   peak   accuracy (sd)    by quarter, weakest to strongest    largest last, others   always on   shut off by a last maximum   error x gap"); best = {}
for k in T:
    for j, p in enumerate(P): a = z[f"acc{k}"][j].astype(float); V = np.array([look(w) for w in z[f"W{k}"][j]]).mean(0); q = [v.mean() for v in np.array_split(np.sort(a), 4)]; best[k, j] = 1 - q[3]; print(f"{2**k:7,d}   {p:<4g}   {a.mean():.3f} ({a.std(ddof=1):.3f})    " + " ".join(f"{v:.3f}" for v in q) + f"            {V[0]:.3f}, {V[1]:.3f}           {V[2]:.1f}          {V[3]:.1f}                          {(1 - a).mean() * V[4]:.3f}")
print("error of the strongest quarter as a power of updates: " + "   ".join(f"peak {p:g}: {np.polyfit(np.array(T) * np.log(2), np.log([best[k, j] for k in T]), 1)[0]:.2f}" for j, p in enumerate(P)))
print(f"same winners at {2**T[-1]:,}, r between peaks: " + "   ".join(f"{P[i]:g} and {P[j]:g} {r(z[f'acc{T[-1]}'][i], z[f'acc{T[-1]}'][j]):+.2f}" for i in range(len(P)) for j in range(i + 1, len(P))))
