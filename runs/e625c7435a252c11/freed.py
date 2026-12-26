"""usage: freed.py MELT.npz   What does heat change in poor networks and spare in rich ones? Networks cooled from 32,768 without and with 8,192 updates at each rate, by thirds of accuracy before heating."""
import sys
import numpy as np
z = np.load(sys.argv[1]); N = len(z["seeds"]); third = np.argsort(np.argsort(z["now"])) * 3 // N; X = np.random.default_rng(12).standard_normal((6000, 10)).astype("f"); o = X.argsort(1); last, Q = o[:, -1] == 9, o[:, -2]; old = X[:, :9].argsort(1)[:, -2]; new = X[:, 9] > X[:, :9].max(1)
def look(w):
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16); h = np.zeros((len(X), 16), "f")
    for t in range(10): d = h @ R.T + X[:, t, None] * a; h = np.maximum(d, 0)
    g, on = (h @ O.T).argmax(1), (d > 0).mean(0); off = (d > 0)[~new].mean(0) - (d > 0)[new].mean(0) > .5; return on, off, np.array([(g == Q).mean(), (g == Q)[last].mean(), (g == old)[last].mean(), (on >= .95).sum(), off.sum(), np.linalg.norm(w)])
B = [look(w) for w in z["W0"][:N]]; names = ("accuracy", "right when the largest is last", "keeps the old runner-up then", "units always on", "units a last maximum shuts off", "weight length")
print(f"{N} networks by third of accuracy at 32,768, before heating\n{'':34s}" + "".join(f"{t:>24s}" for t in ("poor", "middle", "rich")) + "\n" + f"{'':34s}" + "     never -> reheated  " * 3)
for k, h in enumerate(z["heat"]):
    if h < .015: continue
    V = [look(w) for w in z["W"][k, 0]]; print(f"held at {h:g}")
    for i, n in enumerate(names): print(f"  {n:32s}" + "".join(f"{np.mean([B[j][2][i] for j in np.where(third == t)[0]]):12.3f} -> {np.mean([V[j][2][i] for j in np.where(third == t)[0]]):.3f}  " for t in range(3)))
    freed = np.array([((b[0] >= .95) & (v[0] < .95)).sum() for b, v in zip(B, V)]); stuck = np.array([((b[0] < .95) & (v[0] >= .95)).sum() for b, v in zip(B, V)]); lost = np.array([(b[1] & ~v[1]).sum() / max(b[1].sum(), 1) for b, v in zip(B, V)]); gain = np.array([v[2][0] - b[2][0] for b, v in zip(B, V)])
    print("  " + "always-on units set free".ljust(32) + "".join(f"{freed[third == t].mean():20.2f}    " for t in range(3)) + "\n  " + "units newly stuck on".ljust(32) + "".join(f"{stuck[third == t].mean():20.2f}    " for t in range(3)) + "\n  " + "share of shut-off units lost".ljust(32) + "".join(f"{lost[third == t].mean():20.2f}    " for t in range(3)) + f"\n  r across networks of the gain with units set free {np.corrcoef(gain, freed)[0, 1]:+.2f}, with new shut-off units {np.corrcoef(gain, [v[2][4] - b[2][4] for b, v in zip(B, V)])[0, 1]:+.2f}")
