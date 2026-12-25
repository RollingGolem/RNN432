"""How cheaply can a network's future be known? Replay its life from a given age with less and less data per update."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 256); END = 16384; T0 = time.time()
seeds = 5940000 + np.arange(N); CH = list(range(1024, END + 1, 1024))
base, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=END, checks=CH, keep=(0, 2048, 4096, 8192), n=16384)
later = lambda o: np.stack([o["acc"][:, list(o["at"]).index(t)] for t in CH[11:]], 1).mean(1)
F = later(base); print(f"{N} lives {time.time() - T0:.0f}s, later accuracy {F.mean():.3f} sd {F.std():.4f}", flush=True)
rec = {}
for age in (0, 2048, 4096, 8192):
    for rows in (32, 64, 128, 256, 512, 1024, 4096):
        if rows == 4096 and age != 4096: continue
        o = H.live(kept[age], seeds + 10**6, begin=age, end=END, checks=[t for t in CH if t > age], rows=rows, n=16384, panel=seeds)[0]
        L = later(o); rec[f"{age}-{rows}"] = o["acc"]
        print(f"  from {age:5d} on other data, {rows:4d} rows per update ({rows / 1024 * (END - age) / END:6.1%} of a life): r with the real life {np.corrcoef(L, F)[0, 1]:+.2f}   mean {L.mean():.3f} sd {L.std():.4f}", flush=True)
np.savez(OUT + "/cheap.npz", seeds=seeds, base=base["acc"], **rec)
print(f"total {time.time() - T0:.0f}s")
