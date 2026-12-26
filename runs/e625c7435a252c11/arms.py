"""usage: arms.py ATLAS.npz   What do the better recipes build? Structure of the networks at the end of every arm, averaged over starts."""
import sys
import numpy as np
z = np.load(sys.argv[1]); names = [str(n) for n in z["names"]]; E = 1 - z["avg_acc"][:, :, -3:].mean(2).astype(float); L = z["last_acc"][:, :, -3:].mean(2).astype(float); W = z["W"]; X = np.random.default_rng(12).standard_normal((3000, 10)).astype("f"); new = X[:, 9] > X[:, :9].max(1)
def look(w):
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16); h = np.zeros((len(X), 16), "f"); on = []
    for t in range(10): d = h @ R.T + X[:, t, None] * a; h = np.maximum(d, 0); on.append((d > 0).mean(0))
    p = on[-1]; O = O - O.mean(0); v = h.std(0) * np.linalg.norm(O, axis=0); v /= v.sum(); sw = (p > .05) & (p < .95); off = (d > 0)[~new].mean(0) - (d > 0)[new].mean(0)
    return [(p >= .95).sum(), sw.sum(), (p <= .05).sum(), v[sw].sum(), (off > .5).sum(), (off < -.5).sum(), 1 / (v**2).sum(), np.linalg.norm(w), (a < 0).sum()]
T = np.array([[look(w) for w in arm] for arm in W]); M = T.mean(1)
print("lever                                      error  max last | always on  switching  silent  share by switching  shut off by a last maximum  turned on by it  effective units  length  negative inputs")
for i in np.argsort(E.mean(1)): print(f"{names[i]:42s} {E[i].mean():.3f}   {L[i].mean():.3f}   |   {M[i, 0]:4.1f}      {M[i, 1]:4.1f}      {M[i, 2]:4.1f}        {M[i, 3]:.2f}                  {M[i, 4]:4.2f}                     {M[i, 5]:4.2f}            {M[i, 6]:4.1f}         {M[i, 7]:4.1f}      {M[i, 8]:4.1f}")
free = [i for i, n in enumerate(names) if not n.startswith(("label", "weight decay 0.", "ARC rate", "rate x0"))]; print("across arms with ordinary pressure, r of mean error with: " + ", ".join(f"{k} {np.corrcoef(E[free].mean(1), M[free, j])[0, 1]:+.2f}" for j, k in enumerate(("always on", "switching", "silent", "share by switching", "shut off", "turned on", "effective units", "length", "negative inputs"))))
