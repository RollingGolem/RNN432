"""usage: pick.py FULL.npz   How much does choosing among siblings buy? From 64 whole lives: grow k, keep the best at one age by averaged weights, finish only that one."""
import sys
import numpy as np
from math import comb
z = np.load(sys.argv[1]); at = list(z["at"]); V = z["avg"].astype(float); end = z["cooled"][:, -1].astype(float); n = len(end)
print(f"{n} whole lives, end {end.mean():.3f} sd {end.std(ddof=1):.3f}, best {end.max():.3f}")
print("expected end accuracy when the best of k at one age is finished alone, and the updates this costs in whole lives")
print("age        " + "".join(f"   k={k:<13d}" for k in (2, 4, 8, 16)))
for a in (4096, 8192, 16384, 32768, 65536, 131072):
    o = np.argsort(V[:, at.index(a)])  # ascending: the i-th is the best of a random k-subset with probability C(i, k-1) / C(n, k)
    line = f"{a:8,d}   "
    for k in (2, 4, 8, 16):
        p = np.array([comb(i, k - 1) / comb(n, k) for i in range(n)]); line += f"{(p * end[o]).sum():.3f} at x{(k * a + 2**20 - a) / 2**20:.2f}   "
    print(line)
