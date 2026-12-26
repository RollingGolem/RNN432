"""usage: speed.py CLOCK.npz   How fast networks learn at constant rates, from the runs of clock.py.
First the power of the rate that puts all rates on one curve, by starting age. Then the speed of learning by error level and rate."""
import sys
import numpy as np
z = np.load(sys.argv[1]); P, A, cool = z["points"], z["acc"].astype(float), int(z["cool"]); N = A.shape[1]; ps = np.arange(0, 3.01, .1); g = np.random.default_rng(0); I = g.integers(0, N, (300, N)); t = np.arange(65536, dtype=float); arc = .01 * np.minimum(t / 16384, 1) * np.maximum(.01 ** (2 * t / 2**20), .01)
before = {a: np.array([(arc[: int(a)] ** p).sum() if p else a for p in ps]) for a in np.unique(P[:, 0])}
def collapse(k):
    """Best power, and the scatter of log error around one curve at every power. Clocks count the cooling."""
    q = P[k]; U = np.log(np.array([before[a] + r**ps * (d + cool / (ps + 1)) for a, r, d, _ in q])); U = (U - U.mean(0)) / U.std(0); H = [np.eye(len(q)) - (lambda B: B @ np.linalg.pinv(B))(np.stack([u**j for j in range(4)], 1)) for u in U.T]
    f = lambda i: np.array([np.sqrt(np.mean((h @ np.log(1 - A[k][:, i].mean(1))) ** 2)) for h in H]); s = f(slice(None)); b = [ps[f(i).argmin()] for i in I]; return ps[s.argmin()], np.quantile(b, [.025, .975]), s
for a in (*np.unique(P[:, 0]), None):
    for name, top in (("rates to .01", .0101), ("all rates", 1)):
        k = np.where((P[:, 3] == 1024) & (P[:, 1] <= top) & ((P[:, 0] == a) if a else True))[0]; p, q, s = collapse(k)
        print(f"{f'from {int(a):,}' if a else 'all ages':12s} {name:13s} best power {p:.1f} [{q[0]:.1f}, {q[1]:.1f}]   scatter of log error by power " + " ".join(f"{v:g}:{s[int(round(v * 10))]:.3f}" for v in (0, .5, 1, 1.5, 2, 3)) + f"   to explain {np.log(1 - A[k].mean(1)).std():.3f}")
def speeds(i):
    out = []
    for a in np.unique(P[:, 0]):
        for r in np.unique(P[:, 1]):
            k = np.where((P[:, 0] == a) & (P[:, 1] == r) & (P[:, 3] == 1024) & (P[:, 2] >= 2048))[0]; k = k[np.argsort(P[k, 2])]; e = 1 - A[k][:, i].mean(1); d = P[k, 2]; out += [(a, r, np.sqrt(e[j] * e[j + 1]), np.log(e[j] / e[j + 1]) / (d[j + 1] - d[j])) for j in range(len(k) - 1)]
    return np.array(out)
V = speeds(slice(None)); bins = [(.35, .2), (.2, .16), (.16, .13), (.13, .11), (.11, .09)]; print("\nfall of log error per million updates, by error level and rate, starting ages pooled\n   rate    " + "".join(f"{f'{a:g}-{b:g}':>11s}" for a, b in bins))
cell = lambda r, a, b: (lambda v: f"{v.mean() * 1e6:11.1f}" if len(v) else " " * 11)(V[(V[:, 1] == r) & (V[:, 2] <= a) & (V[:, 2] > b), 3])
for r in np.unique(V[:, 1]): print(f"  {r:<8g} " + "".join(cell(r, a, b) for a, b in bins))
def power(V, lo, hi): m = (V[:, 2] > lo) & (V[:, 2] <= hi) & (V[:, 3] > 0); return np.linalg.lstsq(np.stack([np.ones(m.sum()), np.log(V[m, 1]), np.log(V[m, 2])], 1), np.log(V[m, 3]), rcond=None)[0]
B = [speeds(i) for i in I]
for lo, hi in ((.13, .5), (.09, .13)): c = power(V, lo, hi); q = np.quantile([power(v, lo, hi) for v in B], [.025, .975], 0); print(f"error {lo:g} to {hi:g}: speed ~ rate^{c[1]:.2f} [{q[0, 1]:.2f}, {q[1, 1]:.2f}] error^{c[2]:.1f} [{q[0, 2]:.1f}, {q[1, 2]:.1f}]")
print("\nbatch size, from 16,384 on, cooled accuracy after 16,384 more updates: " + "   ".join(f"rate {r:g}: " + ", ".join(f"{int(b)} rows {A[(P[:, 0] == 16384) & (P[:, 1] == r) & (P[:, 2] == 16384) & (P[:, 3] == b)].mean():.3f}" for b in (256, 1024, 4096)) for r in (.005, .01)))
