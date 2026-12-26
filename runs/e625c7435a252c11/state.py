"""usage: state.py ATLAS.npz   Does error times the median winning gap stay at one value whatever the recipe? Averaged-weight error and end weights of every arm of the atlas."""
import sys
import numpy as np
z = np.load(sys.argv[1]); names = [str(n) for n in z["names"]]; at = list(z["at"]); E = 1 - z["avg_acc"][:, :, -3:].mean(2).astype(float); W = z["W"]; X = np.random.default_rng(12).standard_normal((4096, 10)).astype("f"); D = np.load(sys.argv[1])
rate = lambda t: .01 * np.minimum(t / 16384, 1) * np.maximum(.01 ** (2 * t / 2**20), .01); t = np.arange(at[-1]); base = rate(t).sum()
dist = {"rate x0.1": .1 * base, "rate x0.25": .25 * base, "rate x0.5": .5 * base, "rate x2": 2 * base, "rate x4": 4 * base} | {f"warmup {k}": (rate(t) / np.minimum(t / 16384, 1).clip(1e-9) * np.minimum(t / v, 1)).sum() for k, v in (("64", 64), ("1,024", 1024), ("4,096", 4096), ("65,536", 65536))}
def gap(w):
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16); h = np.zeros((len(X), 16), "f")
    for k in range(10): h = np.maximum(h @ R.T + X[:, k, None] * a, 0)
    s = np.partition(h @ O.T, -2, 1); return np.median(s[:, -1] - s[:, -2])
G = np.array([[gap(w) for w in arm] for arm in W]); P = E.mean(1) * G.mean(1); e0 = E[0].mean()
print("lever                                      error   gap    product   r of error with gap across networks   distance   error the distance law gives")
for i, n in enumerate(names):
    d = dist.get(n); print(f"{n:42s} {E[i].mean():.3f}  {G[i].mean():5.2f}   {P[i]:.3f}     {np.corrcoef(E[i], G[i])[0, 1]:+.2f}" + (f"                                {d:7.0f}    {e0 * (d / base) ** -.375:.3f}" if d else ""))
b = [i for i, n in enumerate(names) if not n.startswith(("label", "weight decay 0.", "ARC rate"))]; print(f"\nwithout smoothing and strong decay: product {P[b].mean():.3f}, range {P[b].min():.3f} to {P[b].max():.3f}, within 10% of .33 in {np.mean(abs(P[b] / .33 - 1) < .1):.2f} of {len(b)} arms. error ranges {E[b].mean(1).min():.3f} to {E[b].mean(1).max():.3f}")
