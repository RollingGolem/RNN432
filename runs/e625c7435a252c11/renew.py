"""Renewal: replace a network's least used units late in life. How many, when, and does the new unit need a design?"""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
from surgery import give
N = globals().get("N", 256); FIRST = globals().get("FIRST", 5985000); END = globals().get("END", 2**17); T0 = time.time(); AGES = globals().get("AGES", (32768, 65536))
ARMS = {f"{k} {name}{'s' if k > 1 else ''}": (name,) * k for name in ("referee", "newborn") for k in (1, 2, 4)}
FIN = [END - 2048, END - 1024, END]; seeds = FIRST + np.arange(N); rng = np.random.default_rng(5985)
o, kept, S = H.live(H.fresh(H.birth(seeds)), seeds, end=END, checks=sorted({c for c in (32768, 65536, 98304, *AGES) if c < FIN[0]} | set(FIN)), keep=AGES, average=True, last=True, chunk=256)
D0, L0 = o["avg_acc"][:, -3:].mean(1), o["last_acc"][:, -3:].mean(1); g = np.random.default_rng(0); I = g.integers(0, N, (4000, N))
early = o["avg_acc"][:, list(o["at"]).index(AGES[0])]; print(f"{time.time() - T0:.0f}s intact {D0.mean():.3f} sd {D0.std():.3f}. r(accuracy at 32,768, end) {np.corrcoef(early, D0)[0, 1]:+.2f}", flush=True)
ci = lambda d, i=None: f"{d.mean():+.4f} [{np.quantile(d[I].mean(1), .025):+.4f}, {np.quantile(d[I].mean(1), .975):+.4f}]"; out = {"intact": D0}
for age in AGES:
    G = np.concatenate([give(kept[age][:, :3], k, rng) for k in ARMS.values()]); G = np.concatenate([G, G[:, :1]], 1); n = len(ARMS); ch = sorted({c for c in (age + 1024, age + 8192, 98304) if c < FIN[0]} | set(FIN))
    q, _, E = H.live(G, np.tile(seeds, n), begin=age, end=END, checks=ch, average=True, last=True, chunk=256, panel=np.tile(seeds, n))
    V, L = q["avg_acc"].reshape(n, N, -1), q["last_acc"].reshape(n, N, -1); D = V[:, :, -3:].mean(2); out[f"D{age}"] = D; out[f"W{age}"] = E[:, 0].get().reshape(n, N, 432)
    now = o["avg_acc"][:, list(o["at"]).index(age)]; third = np.argsort(np.argsort(now)) * 3 // N   # ranked by what is visible when the gift is made
    np.savez(OUT + "/renew.npz", seeds=seeds, W0=S[:, 0].get(), at=o["at"], acc0=o["avg_acc"], names=list(ARMS), **out)
    print(f"gifts at {age} ({time.time() - T0:.0f}s). thirds are by accuracy at that age, known when giving")
    for k, name in enumerate(ARMS):
        d = D[k] - D0; print(f"   {name:12s} {ci(d)}   poor / middle / rich third {', '.join(f'{d[third == t].mean():+.4f}' for t in range(3))}   spread x{D[k].std() / D0.std():.2f}   worst tenth {np.sort(D[k])[:N // 10].mean() - np.sort(D0)[:N // 10].mean():+.3f}   last-place {(L[k][:, -3:].mean(1) - L0).mean():+.3f}   after 1,024: {V[k, :, 0].mean():.3f}", flush=True)

print(f"total {time.time() - T0:.0f}s")
