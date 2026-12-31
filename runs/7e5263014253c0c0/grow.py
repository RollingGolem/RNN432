"""usage: grow.py OUT.npz N M FIRST   Fresh networks on ARC's recipe, a heated and a merely cooled copy of the first M, and noisy copies of ARC's example.

Heat is the fate study's schedule: from 32,768 updates rise to .04 over 512, hold to 40,960, then a straight line to zero at 65,536."""
import sys, time
import numpy as np, torch, cupy as cp  # torch first, it loads the CUDA libraries CuPy needs
sys.path.insert(0, ".")
from az import herd as H, model
out, N, M, FIRST = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); T0 = time.time(); seeds = FIRST + np.arange(N); AGES = [8192, 16384, 32768, 65536, 131072]; END = AGES[-1]; BIG = 2**18
S = cp.asarray(H.fresh(H.birth(seeds))); t = 0; W, acc, end = [], [], []
for stop in sorted({*AGES, END - 2048, END - 1024}):
    while t < stop: n = min(256, stop - t); H.advance(S, seeds, t, n); t += n
    a = H.test(S, seeds, stop, BIG)[0]
    if stop >= END - 2048: end.append(a)
    if stop in AGES: W.append(S[:, 0].get()); acc.append(a)
    if stop == 32768: at32 = S[:M].copy()
A, E = 32768, 65536; now = H.test(at32, seeds[:M], A, BIG, which=3)[0]
cold = H.recipe(lambda u: H.arc_rate(A) * np.clip((E - u) / (E - A), 0, 1))
hot = H.recipe(lambda u: np.where(u < 40960, H.arc_rate(A) + (.04 - H.arc_rate(A)) * np.minimum((u - A) / 512, 1), .04 * np.clip((E - u) / 24576, 0, 1)))
Z, st = cp.concatenate([at32, at32]), np.tile(seeds[:M], 2)
for u in range(A, E, 256): H.advance(Z, st, u, 256, recipes=(cold, hot), group=np.repeat([0, 1], M))
e = np.concatenate([p.ravel() for p in model.load("example")]); d = np.random.default_rng(FIRST).standard_normal((24, 432)); noisy = np.concatenate([e[None], e + .004 * d]).astype("f")
nets = [model.W(f[:16].astype(float), f[16:272].reshape(16, 16).astype(float), f[272:].reshape(10, 16).astype(float)) for f in noisy]
np.savez(out, ages=AGES, seeds=seeds, W=np.stack(W, 1), acc=np.stack(acc, 1), end=np.mean(end, 0), now=now, hW=Z[:, 0].get().reshape(2, M, 432), hacc=H.test(Z, st, E, BIG)[0].reshape(2, M), noisy=noisy, nacc=np.concatenate([model.accuracy(nets[i:i + 5], 2**22, seed=FIRST + i, chunk=2**19) for i in range(0, 25, 5)]))
print(f"grown {N} networks, {M} heated: {time.time() - T0:.0f}s, end {np.mean(end):.3f}")
