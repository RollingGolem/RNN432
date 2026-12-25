"""A census of open forks. Shake many networks at several ages and see which still split into different futures, along how many directions, and in how many units."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 64); C = globals().get("C", 24); FIRST = 5960000; END = 49152; SIZE = .01; T0 = time.time()
AGES = (1024, 2048, 4096, 8192, 16384, 32768); seeds = FIRST + np.arange(N); FIN = [END - 1024, END]
o, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=END, checks=FIN, keep=AGES, average=True, n=16384, chunk=256); between = o["avg_acc"].mean(1).std()
g = np.random.default_rng(5962); X = cp.asarray(np.random.default_rng(1).standard_normal((512, 10)), cp.float32); out = {}
def look(W):
    W = cp.asarray(W, cp.float32); a, R, O = W[:, :16], W[:, 16:272].reshape(-1, 16, 16), W[:, 272:].reshape(-1, 10, 16); h = cp.zeros((len(W), len(X), 16), cp.float32)
    for t in range(10): z = h @ R.swapaxes(1, 2) + X[None, :, t, None] * a[:, None]; h = cp.maximum(z, 0)
    s = h @ O.swapaxes(1, 2); s -= s.mean(2, keepdims=True); return s.reshape(len(W), -1), (z > 0).mean(1).get()
print(f"{N} networks, {C} copies shaken by {SIZE:.0%}, judged at {END}. sd between networks {between:.4f}", flush=True)
for age in AGES:
    S = kept[age]; rms = np.concatenate([np.repeat(np.sqrt((S[:, 0, s] ** 2).mean(1, keepdims=True)), m, 1) for s, m in ((slice(0, 16), 16), (slice(16, 272), 256), (slice(272, 432), 160))], 1)
    A = np.repeat(S[:, None], C, 1); A[:, 1:, 0] += SIZE * g.standard_normal((N, C - 1, 432)) * rms[:, None]; A[:, :, 3] = A[:, :, 0]
    q, _, E = H.live(A.reshape(-1, 4, 432), np.repeat(seeds, C), begin=age, end=END, checks=FIN, average=True, n=16384, chunk=256)
    acc = q["avg_acc"].mean(1).reshape(N, C); W = E[:, 0].get().reshape(N, C, 432); dim, first, split, rel = [], [], [], []
    for i in range(N):
        s, on = look(W[i]); d = s - s.mean(0); e = np.maximum(cp.linalg.eigvalsh((d @ d.T).astype(cp.float64)).get()[::-1], 0); dim.append(e.sum() ** 2 / (e ** 2).sum()); first.append(e[0] / e.sum()); rel.append(float((d ** 2).mean()) ** .5 / float(s.std()))
        split.append(int(((on.max(0) - on.min(0)) > .1).sum()))
    dim, first, split, rel = map(np.array, (dim, first, split, rel)); sd = acc.std(1, ddof=1); out[f"acc{age}"], out[f"split{age}"], out[f"dim{age}"], out[f"rel{age}"], out[f"W{age}"] = acc, split, dim, rel, W[:, :, :].astype("f2")
    op = sd > .005
    print(f"shaken at {age:6d}: networks with an open fork (copies' accuracy sd over .005) {op.mean():.2f}. variance among copies over variance between networks {(sd ** 2).mean() / between ** 2:.2f}. answers differ by {np.median(rel):.3f} of their spread, along {np.median(dim):.1f} effective directions (first holds {np.median(first):.2f})."
          + f" units that split per network {split.mean():.1f}: none in {(split == 0).mean():.2f}, one in {(split == 1).mean():.2f}, more in {(split > 1).mean():.2f}. sd of accuracy when none split {sd[split == 0].mean() if (split == 0).any() else np.nan:.4f}, when some do {sd[split > 0].mean() if (split > 0).any() else np.nan:.4f}   {time.time() - T0:.0f}s", flush=True)
np.savez(OUT + "/forks.npz", ages=AGES, seeds=seeds, between=between, **out); print(f"total {time.time() - T0:.0f}s")
