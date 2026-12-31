"""usage: score.py DIR   How concentrated are errors over arrival orders, and does an earlier age name the bad ones? DIR holds errors.py output, END.npz twice (two halves) and AGE.npz."""
import sys
import numpy as np
d = sys.argv[1]; r = lambda a, b: np.corrcoef(a, b)[0, 1]; load = lambda n: dict(np.load(f"{d}/{n}.npz")); g = np.arange(10000); D = np.stack([g // 1000, g // 100 % 10, g // 10 % 10, g % 10], 1)
def rates(n, K):
    z = load(n); ok = z["cnt"] > 0; key = (D[ok, :K] * 10 ** np.arange(K)[::-1]).sum(1); u, i = np.unique(key, return_inverse=True); e = np.zeros((len(u), len(z["err"]))); np.add.at(e, i, z["err"][:, ok].T); return (e / np.bincount(i, weights=z["cnt"][ok])[:, None]).T
print("Orders are chosen on one half of the inputs and measured on the other.")
half = {}
for K in (2, 3, 4):
    a, b = rates("end_a", K), rates("end_b", K); o = np.argsort(-a, 1); s = np.take_along_axis(b, o, 1); c = np.cumsum(s, 1) / s.sum(1, keepdims=True); n = a.shape[1]; half[K] = np.median((c < .5).sum(1) + 1) / n
    print(f"{K} places, {n} orders: share of the error in the worst 1%, 5%, 10%, 25%: " + ", ".join(f"{c[:, max(1, round(q * n)) - 1].mean():.2f}" for q in (.01, .05, .1, .25)) + f". half the error needs {half[K]:.0%} of the orders")
own = lambda v: (v - v.mean(0)) - (v - v.mean(0)).mean(1, keepdims=True); R = {}
for K in (2, 3):
    E = own(rates("end_a", K)); same = np.mean([r(x, y) for x, y in zip(E, own(rates("end_b", K)))]); R[K] = {t: np.mean([r(x, y) for x, y in zip(own(rates(f"age{t}", K)), E)]) for t in (0, 1, 2, 3)}; print(f"{K} places, r of a network's own pattern with its pattern at the end: " + ", ".join(f"{t:,}: {R[K][j]:.2f}" for j, t in enumerate((8192, 16384, 32768, 65536))) + f". two halves of the end: {same:.2f}")
ok = [half[3] > .1, half[4] > .1, R[3][2] < .6]; print("\nFew orders would mean half the error in under 10% of them: " + ("REFUTED" if ok[0] and ok[1] else "not refuted") + f" ({half[3]:.0%} and {half[4]:.0%}). Named by training would mean r of at least .6 at 32,768: " + ("REFUTED" if ok[2] else "not refuted") + f" ({R[3][2]:.2f})")
