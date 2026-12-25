"""usage: renew_gpu.py FIRST STARTS OUT [END]   renew.py on the GPU trainer. Same starts, batches, operation, checks and output file."""
import sys, time
from pathlib import Path
sys.path[:0] = [".", str(Path(__file__).resolve().parent)]
import cupy as cp, numpy as np
import az.herd as H
from renew import AGE, ARMS, give
first, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; END = int(sys.argv[4]) if len(sys.argv) > 4 else 2**20; T0 = time.time(); seeds = np.arange(first, first + n)
checks = sorted({c for c in (65536, 2**17, 2**18, 2**19) if c < END - 8192} | set(range(END - 8192 + 2048, END + 1, 2048)))
S = cp.asarray(H.fresh(H.birth(seeds)))
for t in range(0, AGE, 256): H.advance(S, seeds, t, 256)
now = H.test(S, seeds, AGE, 16384, which=3)[0]; weak = np.sort(np.argsort(now, kind="stable")[: n // 2])
print(f"{time.time() - T0:.0f}s grown. accuracy at {AGE} {now.mean():.3f}, weaker half {now[weak].mean():.3f}", flush=True)
X, grown = np.random.default_rng(first).standard_normal((1500, 10)), S[:, :3].get()
E = np.stack([give(grown[i], k, np.random.default_rng([first, int(seeds[i]), j]), X) for j, k in enumerate(ARMS.values()) for i in weak]).astype("f")
S = cp.asarray(np.concatenate([E, E[:, :1]], 1)); own = np.tile(seeds[weak], len(ARMS)); A = []
for t in range(AGE, END, 256):
    H.advance(S, own, t, 256); u = t + 256
    if u in checks: A.append([[H.test(S, own, u, 65536 if u > 2**19 else 16384, which=w, place=p)[0] for w in (0, 3)] for p in (-1, 9)]); print(f"{time.time() - T0:.0f}s check at {u:,} stored", flush=True)
A = np.array(A, "f").transpose(3, 0, 1, 2).reshape(len(ARMS), len(weak), len(checks), 2, 2)
np.savez_compressed(out, arms=list(ARMS), seeds=seeds, weak=seeds[weak], now=now, checks=checks, acc=A, W=S[:, 0].get().reshape(len(ARMS), len(weak), 432)); print(f"total {time.time() - T0:.0f}s")
