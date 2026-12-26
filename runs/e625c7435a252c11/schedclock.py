"""usage: schedclock.py SCHED.npz   The clock on 105 complete schedules (seven peaks, three warmups, five budgets), all ending at rate zero."""
import sys
import numpy as np
z = np.load(sys.argv[1]); R = z["recipes"]; X = sorted(int(k[1:]) for k in z.files if k.startswith("x")); A = {x: z[f"x{x}"].astype(float) for x in X}; N = A[X[0]].shape[1]
print("accuracy by budget and peak, warmup 5% / 25% / 50%"); P = sorted({p for p, _ in R}); Ws = sorted({w for _, w in R}); ix = {(p, w): i for i, (p, w) in enumerate(map(tuple, R))}
for x in X: print(f"{x:7,d}  " + "   ".join(f"{p:g}: " + "/".join(f"{A[x][ix[p, w]].mean():.3f}" for w in Ws) for p in P))
def clock(x, p, w, a):  # sum of rate^a over a rise of w*x and a fall of (1-w)*x
    return x * p**a / (a + 1) if a else x
def fit(pts, y, f, deg=2):
    u = np.array([f(*q) for q in pts]); u = (u - u.mean(0)) / u.std(0); B = np.stack([u**k for k in range(deg + 1)], 1); c = np.linalg.lstsq(B, y, rcond=None)[0]; return y - B @ c
pts = [(x, p, w) for x in X for p, w in R]; Y = np.array([[np.log(1 - A[x][ix[p, w]]) for p, w in R] for x in X]).reshape(len(pts), N) if False else None
def ys(pts, i=slice(None)): return np.array([np.log(1 - A[x][ix[p, w]][i].mean()) for x, p, w in pts])
grid = np.arange(0, 3.01, .05)
for name, keep in [("all", lambda x, p, w: True)] + [(f"warmup {w:.0%}", lambda x, p, w, w0=w: w == w0) for w in Ws] + [(f"budgets to {X[2]:,}, 5%", lambda x, p, w: x <= X[2] and w == Ws[0]), (f"budgets from {X[2]:,}, 5%", lambda x, p, w: x >= X[2] and w == Ws[0])]:
    q = [t for t in pts if keep(*t)]; y = ys(q); s = [np.sqrt((fit(q, y, lambda x, p, w: np.log(clock(x, p, w, a))) ** 2).mean()) for a in grid]; b = []
    for k in range(200): i = np.random.default_rng(k).integers(0, N, N); v = ys(q, i); b.append(grid[int(np.argmin([(fit(q, v, lambda x, p, w: np.log(clock(x, p, w, a))) ** 2).mean() for a in grid]))])
    print(f"{name:26s} best power {grid[int(np.argmin(s))]:.2f} [{np.quantile(b, .025):.2f}, {np.quantile(b, .975):.2f}]   scatter of log error: " + " ".join(f"{a:g}:{s[int(round(a * 20))]:.3f}" for a in (0, .5, 1, 1.5, 2, 3)) + f"   to explain {y.std():.3f}")
q = pts; y = ys(q); M = np.array([[1, np.log(x), np.log(p), np.log(w)] for x, p, w in q]); c, *_ = np.linalg.lstsq(M, y, rcond=None); print(f"plain power law: error ~ updates^{c[1]:.3f} rate^{c[2]:.3f} warmup share^{c[3]:.3f}, scatter {np.sqrt(np.mean((y - M @ c) ** 2)):.3f}. ratio of the exponents {c[2] / c[1]:.2f}")
