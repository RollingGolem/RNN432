"""usage: c_dlives.py FIRST COUNT   The CPU twin of x_dlives.py: the same record for lives FIRST.. on all threads."""
import os, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from az.learner import advance, draw
from az.panel import choices
END, STEP, AGES = 2**16, 8, (2048, 4096, 8192, 16384); FIN = [END - 2048, END - 1024, END]; CHECK = [2048, 4096, 8192, 16384, 32768, *FIN]; KEEP = 1 - (1 - 1 / 256) ** STEP


def score(ws, seed, t, n=8192):
    x = draw(seed, t, 1, n, 1)[0].T.astype(float); y = x.copy(); i = x.argmax(1); r = np.arange(n); y[r, i], y[r, 9] = x[r, 9], x[r, i]; out = []
    for v in (x, y):
        p, q = choices(np.stack(ws).astype(float), v); out.append((p == q).mean(1))
    return np.array(out)  # ordinary and max last, by weights and averaged weights


def life(seed):
    s = np.zeros((3, 432), "f"); s[0] = np.random.default_rng(seed).uniform(-0.25, 0.25, 432); avg, rec, W = s[0].copy(), [], []
    for t in range(0, END, STEP):
        advance(s, t, draw(seed, t, STEP)); avg += KEEP * (s[0] - avg); n = t + STEP
        if n in CHECK: rec.append(score([s[0], avg], seed, n))
        if n in AGES: W.append(s[0].copy())
    return np.array(rec, "f"), np.array(W)


if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2]); T0 = time.time(); P = os.cpu_count(); part = P * 8
    with ProcessPoolExecutor(P) as pool:
        for a in range(first, first + count, part):
            seeds = np.arange(a, min(a + part, first + count)); R = list(pool.map(life, map(int, seeds))); r = np.stack([q[0] for q in R])
            np.savez(f"out/dlives-{a}.npz", seeds=seeds, at=CHECK, ages=AGES, W=np.stack([q[1] for q in R]), acc=r[:, :, 0, 0], avg_acc=r[:, :, 0, 1], last_acc=r[:, :, 1, 0], avg_last_acc=r[:, :, 1, 1])
            print(f"{time.time() - T0:.0f}s {a - first + len(seeds)} lives, destiny {r[:, -3:, 0, 1].mean():.4f} sd {r[:, -3:, 0, 1].mean(1).std():.4f}", flush=True)
