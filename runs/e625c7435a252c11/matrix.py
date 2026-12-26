"""Whose distance keeps the clock? Steps of one matrix are doubled or halved for the whole life. The gain is read as the change of distance that would give the same error under error ~ distance^-.375."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, END = G("N", 128), G("FIRST", 6430000), G("END", 65536); T0 = time.time(); seeds = FIRST + np.arange(N); boot = np.random.default_rng(1).integers(0, N, (4000, N))
IN, REC, READ, ALL = slice(0, 16), slice(16, 272), slice(272, 432), slice(0, 432)
ARMS = [("ordinary", ALL, 1)] + [(f"{name} x{f:g}", part, f) for f in (.5, 2) for name, part in (("input", IN), ("recurrent", REC), ("readout", READ), ("all", ALL))]; n = len(ARMS)
free = np.ones((n, 432), "f")
for k, (_, part, f) in enumerate(ARMS): free[k, part] = f
ages = [a for a in (8192, 16384, 32768, 65536) if a <= END]; own = np.tile(seeds, n)
o, _, E = H.live(np.tile(H.fresh(H.birth(seeds)), (n, 1, 1)), own, end=END, checks=ages, average=True, n=32768, panel=own, chunk=256, free=np.repeat(free, N, 0))
A = o["avg_acc"].reshape(n, N, -1).astype(float); np.savez(OUT + "/matrix.npz", arms=[a[0] for a in ARMS], at=ages, acc=A, raw=o["acc"].reshape(n, N, -1), W=E[:, 0].get().reshape(n, N, 432))
print(f"{N} starts per arm, averaged weights, {time.time() - T0:.0f}s\n{'steps scaled':16s}" + "".join(f"{f'{a:,}':>30s}" for a in ages))
for k, (name, _, f) in enumerate(ARMS):
    line = f"{name:16s}"
    for j in range(len(ages)):
        d = A[k, :, j] - A[0, :, j]; q = np.quantile(d[boot].mean(1), [.025, .975]); same = ((1 - A[k, :, j].mean()) / (1 - A[0, :, j].mean())) ** (-1 / .375); line += f"  {A[k, :, j].mean():.3f} [{q[0]:+.3f},{q[1]:+.3f}] x{same:.2f}"
    print(line, flush=True)
print(f"total {time.time() - T0:.0f}s")
