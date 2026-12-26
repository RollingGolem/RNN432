"""usage: named.py LIVES.npz ...   How much of a network's end do named traits read, all together? Ridge on squares too, tenfold, lives from lives_cpu.py."""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from traits import traits


def one(w): return list(traits(w).values())


if __name__ == "__main__":
    Z = [np.load(f) for f in sys.argv[1:]]; ages = list(Z[0]["ages"]); W = np.concatenate([z["W"] for z in Z]); D = np.concatenate([z["avg_acc"][:, -3:].mean(1) for z in Z]).astype(float); n = len(D); fold = np.random.default_rng(0).permutation(n) % 10
    print(f"{n} lives, end {D.mean():.3f} sd {D.std(ddof=1):.3f}. {len(traits(W[0, 0]))} named traits")
    with ProcessPoolExecutor(3) as pool:
        for k, a in enumerate(ages):
            T = np.array(list(pool.map(one, W[:, k], chunksize=32)), float); T = (T - T.mean(0)) / (T.std(0) + 1e-9); T = np.clip(T, -4, 4); F = np.concatenate([T, T**2 - 1], 1); best = -9
            for lam in (30, 100, 300, 1000, 3000):
                p = np.zeros(n)
                for f in range(10): i = fold != f; m = D[i].mean(); p[~i] = m + F[~i] @ np.linalg.solve(F[i].T @ F[i] + lam * np.eye(F.shape[1]), F[i].T @ (D[i] - m))
                best = max(best, 1 - ((p - D) ** 2).sum() / ((D - D.mean()) ** 2).sum())
            single = max((abs(np.corrcoef(T[:, j], D)[0, 1]), j) for j in range(T.shape[1])); print(f"age {a:6,}: held-out R2 {best:+.3f}   strongest single trait r {np.corrcoef(T[:, single[1]], D)[0, 1]:+.2f} ({list(traits(W[0, 0]))[single[1]]})", flush=True)
