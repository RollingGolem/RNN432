"""When is a network's destiny sealed? Fork every life onto new data at several ages and run all copies to 131,072 updates.
Destiny is accuracy there, which ranks the end of the full million updates at r .97. Also for inputs whose largest comes last."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 192); FIRST = globals().get("FIRST", 5960000); END = 2**17
FORKS = [0, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
CHECK = sorted({2**k for k in range(12, 18)} | {3 * 2**k for k in range(11, 16)} | set(range(126976, END + 1, 1024)))
seeds = FIRST + np.arange(N); S = cp.asarray(H.fresh(H.birth(seeds))); st = seeds.copy(); T0 = time.time(); A, L, at = [], [], []
for k, age in enumerate(FORKS):
    S = cp.concatenate([S, S[:N]]); st = np.concatenate([st, seeds + 10**6 * (k + 1)]); end = (FORKS + [END])[k + 1]
    o, _, S = H.live(S, st, begin=age, end=end, checks=[c for c in CHECK if age < c <= end], last=True, panel=np.tile(seeds, len(S) // N), n=16384, chunk=256)
    pad = lambda v: np.concatenate([v.reshape(-1, N, v.shape[1]), np.full((len(FORKS) - 1 - k, N, v.shape[1]), np.nan)])
    if "acc" in o: A.append(pad(o["acc"])); L.append(pad(o["last_acc"])); at += list(o["at"])
    print(f"{time.time() - T0:.0f}s at {end}", flush=True)
A, L = np.concatenate(A, 2), np.concatenate(L, 2)  # copy (0 is the original), network, check
np.savez(OUT + "/destiny.npz", at=at, acc=A, last=L, forks=FORKS, seeds=seeds, W=S[:, 0].get().reshape(len(FORKS) + 1, N, 432).astype("f"))
r = lambda a, b: np.corrcoef(a, b)[0, 1]; fin = [i for i, t in enumerate(at) if t > 126000]
D, DL = A[:, :, fin].mean(2), L[:, :, fin].mean(2); g = np.random.default_rng(0); I = g.integers(0, N, (2000, N))
ci = lambda a, b: np.quantile([r(a[i], b[i]) for i in I], [.025, .975])
print(f"{N} networks at 131,072: accuracy {D[0].mean():.3f} sd {D[0].std():.3f}, max last {DL[0].mean():.3f} sd {DL[0].std():.3f}")
print("fork at     r of final accuracy between copies      r of the last-place skill        r of accuracy at 16,384")
i16 = at.index(16384)
for k, age in enumerate(FORKS):
    a, b = ci(D[0], D[k + 1]), ci(DL[0], DL[k + 1]); e = r(A[0, :, i16], A[k + 1, :, i16]) if age < 16384 else np.nan
    print(f"{age:6d}      {r(D[0], D[k + 1]):+.2f} [{a[0]:+.2f}, {a[1]:+.2f}]                     {r(DL[0], DL[k + 1]):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}]              {e:+.2f}")
print(f"total {time.time() - T0:.0f}s")
