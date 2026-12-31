"""usage: grow.py OUT.npz N FIRST   Networks on ARC's whole recipe, 1,048,576 updates. Keeps the weights and their running average (rate 1/16,384) every 4,096 updates of the second half."""
import sys, time
import numpy as np, torch, cupy as cp  # torch first, it loads the CUDA libraries CuPy needs
sys.path.insert(0, ".")
from az import herd as H
out, N, FIRST = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); seeds = FIRST + np.arange(N); S = cp.asarray(H.fresh(H.birth(seeds))); t0 = time.time(); W, A, ages = [], [], []
for t in range(512, 2**20 + 1, 512):
    H.advance(S, seeds, t - 512, 512, recipes=(H.recipe(average=1 / 16384),))
    if t >= 2**19 and t % 4096 == 0: W.append(S[:, 0].get()); A.append(S[:, 3].get()); ages.append(t)
end = H.test(S, seeds, 2**20, 2**18)[0]; np.savez(out, seeds=seeds, ages=ages, W=np.stack(W, 1), average=np.stack(A, 1), end=end); print(f"grown {N} networks, mean end {end.mean():.3f}, {time.time() - t0:.0f}s")
