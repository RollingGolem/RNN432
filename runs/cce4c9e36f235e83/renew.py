"""usage: renew.py FIRST STARTS OUT [END]   Registered test of late renewal, on CPU threads.
Grow STARTS networks to 32,768 updates, keep the weaker half by accuracy there, replace two units in copies of each, train all to END on the same data."""
import os, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0"); sys.path[:0] = ["/content", os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from az.learner import advance, draw
from az.panel import choices
AGE, STEP, KEEP = 32768, 16, 1 - (1 - 1 / 256) ** 16
ARMS = {"intact": (), "two designed units": ("referee",) * 2, "two random units": ("newborn",) * 2}


def score(ws, seed, t, n):
    x = draw(seed, t, 1, n, 1)[0].T.astype(float); y = x.copy(); i = x.argmax(1); r = np.arange(n); y[r, i], y[r, 9] = x[r, 9], x[r, i]
    return np.array([(lambda p, q: (p == q).mean(1))(*choices(np.stack(ws).astype(float), v)) for v in (x, y)])


def run(job):
    seed, s, begin, end, checks = job; s = np.ascontiguousarray(s, "f").copy(); avg, rec = s[0].copy(), []
    for t in range(begin, end, STEP):
        advance(s, t, draw(seed, t, STEP)); avg += KEEP * (s[0] - avg); n = t + STEP
        if n in checks: rec.append(score([s[0], avg], seed, n, 65536 if n > 2**19 else 16384))
    return np.array(rec, "f"), s


def give(s, kinds, rng, X):
    """The design of study `referees`: the unit with the smallest direct vote is replaced. referee reads the earlier maximum minus the last input, newborn is random. No outgoing weight."""
    s = s.copy(); taken = np.zeros(16, bool); lead = np.maximum.accumulate(X, 1)[:, 1:9]
    for kind in kinds:
        a, R, O = s[0, :16].astype(float), s[0, 16:272].reshape(16, 16).astype(float), s[0, 272:].reshape(10, 16); h, H = np.zeros((len(X), 16)), []
        for v in X.T: h = np.maximum(h @ R.T + v[:, None] * a, 0); H.append(h)
        H = np.array(H); e = H[-1].std(0) * np.linalg.norm(O - O.mean(0), axis=0); e[taken] = np.inf; u = int(e.argmin()); taken[u] = True
        if kind == "newborn": new, row = rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25, 16)
        else:
            G = H[1:9].transpose(1, 0, 2).reshape(-1, 16).copy(); G[:, u] = 0; b = np.linalg.solve(G.T @ G + 1e-6 * np.trace(G.T @ G) / 16 * np.eye(16), G.T @ lead.reshape(-1)); b[u] = 0
            c = np.median(H[-1].std(0)) / np.maximum(H[8] @ b - X[:, 9], 0).std(); new, row = -c, c * b
        for q, f in enumerate((None, lambda p: 0.0, np.median)):
            A, B, C = s[q, :16], s[q, 16:272].reshape(16, 16), s[q, 272:].reshape(10, 16)
            if q == 0: B[:, u], C[:, u], A[u], B[u] = 0, 0, new, row
            else: v = f(B); A[u], C[:, u] = f(A), f(C); B[u], B[:, u] = v, v
    return s


if __name__ == "__main__":
    first, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; END = int(sys.argv[4]) if len(sys.argv) > 4 else 2**20; T0 = time.time(); seeds = np.arange(first, first + n)
    checks = sorted({c for c in (65536, 2**17, 2**18, 2**19) if c < END - 8192} | set(range(END - 8192 + 2048, END + 1, 2048)))
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        born = [np.concatenate([np.random.default_rng(int(s)).uniform(-0.25, 0.25, 432)[None], np.zeros((2, 432))]) for s in seeds]
        G = list(pool.map(run, [(int(s), b, 0, AGE, (AGE,)) for s, b in zip(seeds, born)])); now = np.array([g[0][0, 0, 1] for g in G]); weak = np.sort(np.argsort(now, kind="stable")[: n // 2])
        print(f"{time.time() - T0:.0f}s grown. accuracy at {AGE} {now.mean():.3f}, weaker half {now[weak].mean():.3f}", flush=True)
        X = np.random.default_rng(first).standard_normal((1500, 10)); J = [(int(seeds[i]), give(G[i][1], k, np.random.default_rng([first, int(seeds[i]), j]), X), AGE, END, checks) for j, k in enumerate(ARMS.values()) for i in weak]; R = []
        for r in pool.map(run, J):
            R.append(r)
            if len(R) % 44 == 0: print(f"{time.time() - T0:.0f}s {len(R)} of {len(J)} lives", flush=True)
    A = np.stack([r[0] for r in R]).reshape(len(ARMS), len(weak), len(checks), 2, 2)  # arm, network, check, (ordinary, largest last), (weights, averaged)
    np.savez_compressed(out, arms=list(ARMS), seeds=seeds, weak=seeds[weak], now=now, checks=checks, acc=A, W=np.stack([r[1][0] for r in R]).reshape(len(ARMS), len(weak), 432)); print(f"total {time.time() - T0:.0f}s")
