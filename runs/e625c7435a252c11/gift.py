"""The designed-unit gift of study `referees`, judged at 131,072 updates instead of 16,384."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
from surgery import give
N = globals().get("N", 128); FIRST = globals().get("FIRST", 5980000); END = 2**17; T0 = time.time()
ARMS = {"referee (shuts off for a new maximum)": ("referee",), "cheerleader (same unit, input sign flipped)": ("cheerleader",), "newborn (random unit)": ("newborn",), "two referees": ("referee",) * 2}
AGES = (4096, 32768); CHECK = [16384, 32768, 49152, 65536, END - 2048, END - 1024, END]
seeds = FIRST + np.arange(N); rng = np.random.default_rng(5980)
o, kept, S = H.live(H.fresh(H.birth(seeds)), seeds, end=END, checks=CHECK, keep=AGES, last=True, chunk=256)
A0, L0 = o["acc"], o["last_acc"]; print(f"{time.time() - T0:.0f}s intact", flush=True); out, W = {}, {"intact": S[:, 0].get()}
for age in AGES:
    G = np.concatenate([give(kept[age][:, :3], k, rng) for k in ARMS.values()]); G = np.concatenate([G, G[:, :1]], 1)
    ch = [c for c in CHECK if c > age]
    q, _, S = H.live(G, np.tile(seeds, len(ARMS)), begin=age, end=END, checks=ch, last=True, chunk=256, panel=np.tile(seeds, len(ARMS)))
    out[age] = q["acc"].reshape(len(ARMS), N, -1), q["last_acc"].reshape(len(ARMS), N, -1), ch; W[f"{age}"] = S[:, 0].get().reshape(len(ARMS), N, 432); print(f"{time.time() - T0:.0f}s gifts at {age}", flush=True)
np.savez(OUT + "/gift.npz", at=CHECK, acc=A0, last=L0, **{f"acc{a}": v[0] for a, v in out.items()}, **{f"last{a}": v[1] for a, v in out.items()}, **{f"W{k}": v for k, v in W.items()})
D0, g = A0[:, -3:].mean(1), np.random.default_rng(0); I = g.integers(0, N, (4000, N)); third = np.argsort(np.argsort(D0)) * 3 // N
ci = lambda d: f"{d.mean():+.4f} [{np.quantile(d[I].mean(1), .025):+.4f}, {np.quantile(d[I].mean(1), .975):+.4f}]"
print(f"{N} starts. intact at 131,072: {D0.mean():.3f} sd {D0.std():.3f}")
for age, (a, l, ch) in out.items():
    for k, n in enumerate(ARMS):
        d = a[k][:, -3:].mean(1) - D0; i = ch.index(16384) if 16384 in ch else None
        print(f"  at {age:6d} {n:44s}" + (f" at 16,384 {ci(a[k][:, i] - A0[:, CHECK.index(16384)])}" if i is not None else " " * 38) + f"   at 131,072 {ci(d)}   poor / middle / rich third {', '.join(f'{d[third == t].mean():+.3f}' for t in range(3))}   last-place {(l[k][:, -3:].mean(1) - L0[:, -3:].mean(1)).mean():+.3f}")
    d = a[0][:, -3:].mean(1) - a[1][:, -3:].mean(1); print(f"     referee minus cheerleader at 131,072 {ci(d)}")
print(f"total {time.time() - T0:.0f}s")
