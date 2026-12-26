"""usage: atlasclock.py ATLAS.npz   Which clock lines up the rate and warmup arms of the atlas? Averaged weights at every age."""
import sys
import numpy as np
z = np.load(sys.argv[1]); names = [str(n) for n in z["names"]]; at = np.array(z["at"]); A = z["avg_acc"].astype(float); N = A.shape[1]; T = np.arange(at[-1], dtype=float); tail = np.maximum(.01 ** (2 * T / 2**20), .01)
R = {"untouched": .01 * np.minimum(T / 16384, 1) * tail} | {f"rate x{k}": float(k) * .01 * np.minimum(T / 16384, 1) * tail for k in ("0.1", "0.25", "0.5", "2", "4")} | {f"warmup {k}": .01 * np.minimum(T / v, 1) * tail for k, v in (("64", 64), ("1,024", 1024), ("4,096", 4096), ("65,536", 65536))}
def table(ages, arms, pick=slice(None)):
    pts = [(n, a) for n in arms for a in ages]; y = np.array([np.log(1 - A[names.index(n), pick][:, list(at).index(a)].mean()) for n, a in pts]); return pts, y
def scatter(pts, y, p, deg=3):
    c = {n: np.cumsum(r**p) for n, r in R.items()}; x = np.log([c[n][a - 1] for n, a in pts]); x = (x - x.mean()) / x.std(); k = np.polyfit(x, y, deg); return np.sqrt(np.mean((y - np.polyval(k, x)) ** 2)), y - np.polyval(k, x)
ps = np.arange(0, 3.01, .1); early, late = [a for a in at if 2048 <= a <= 16384], [a for a in at if a >= 16384]
for title, ages, arms in (("ages 2,048-65,536, all schedules", [a for a in at if a >= 2048], list(R)), ("to 16,384", early, list(R)), ("from 16,384", late, list(R)), ("rate arms only, no x4", [a for a in at if a >= 2048], [n for n in R if "warmup" not in n and "x4" not in n]), ("warmup arms only", [a for a in at if a >= 2048], [n for n in R if "rate" not in n])):
    pts, y = table(ages, arms); s = [scatter(pts, y, p)[0] for p in ps]; b = []
    for q in range(200): i = np.random.default_rng(q).integers(0, N, N); u, v = table(ages, arms, i); b.append(ps[int(np.argmin([scatter(u, v, p)[0] for p in ps]))])
    print(f"{title:36s} best power {ps[int(np.argmin(s))]:.1f} [{np.quantile(b, .025):.1f}, {np.quantile(b, .975):.1f}]   scatter of log error: " + " ".join(f"{p:g}:{s[int(round(p * 10))]:.3f}" for p in (0, .5, 1, 1.5, 2, 3)) + f"   spread to explain {y.std():.3f}")
