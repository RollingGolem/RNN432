"""usage: keep.py PANEL NETWORK...   What must a group's summary keep? Run 2^22 real inputs, but after every input from the third on swap each state for a redraw from its group's summary. For diagnosis only.

Groups are the places of the four largest inputs in order and how many are above zero. Groups with under three inputs per function keep their states."""
import itertools, sys, time; sys.path[:0] = ["runs/7e5263014253c0c0", "."]
import numpy as np, torch as th, leaders as L
from az import model
th.set_grad_enabled(False); D = L.D; N, C, K = 2**22, 2**15, 4; panel, names = np.load(sys.argv[1]), sys.argv[2:]; G = th.Generator(device=D).manual_seed(3); X = th.randn(N, 10, generator=G, device=D); second = X.topk(2, 1).indices[:, 1]; t0 = time.time()
KINDS = {"straight line in the leaders": (1, 0), "products to third order": (3, 0), "and the last lower input": (3, 1), "and every lower input": (3, 9)}; chunks = [slice(i, i + C) for i in range(0, N, C)]
def summary(t, degree, last):
    x = X[:, :t]; k = min(t, K); V, i = x.topk(k, 1); code = th.as_tensor(L.places(t, k)[1], device=D); r = V.norm(dim=1, keepdim=True); f = [th.ones_like(r)] + [V[:, c].prod(1, keepdim=True) / r ** (len(c) - 1) for d in range(1, degree + 1) for c in map(list, itertools.combinations_with_replacement(range(k), d))]
    low = x * th.ones_like(x).scatter_(1, i, 0.); f += [q for z in low.split(1, 1)[::-1][:last] for q in (z, z * z / r, z.clamp(min=0))]; return th.unique(code[(i * 11 ** th.arange(k, device=D)).sum(1)] * (k + 1) + (V > 0).sum(1), return_inverse=True)[1], th.cat(f, 1)
def redraw(h, group, f):
    n = th.bincount(group).double(); g, k = len(n), f.shape[1]; f = f / (f * f).mean(0).sqrt().clamp(min=1e-6); gram, cross, S, mean = th.zeros(g, k, k, device=D, dtype=th.double), th.zeros(g, k, 16, device=D, dtype=th.double), th.zeros(g, 16, 16, device=D), th.empty_like(h)
    for j in chunks: b = f[j].double(); gram.index_add_(0, group[j], b[:, :, None] * b[:, None]); cross.index_add_(0, group[j], b[:, :, None] * h[j, None].double())
    A = th.linalg.solve(gram + (1e-5 * n[:, None, None] + 1e-4) * th.eye(k, device=D), cross).float()
    for j in chunks: mean[j] = (f[j, None] @ A[group[j]])[:, 0]; e = h[j] - mean[j]; S.index_add_(0, group[j], e[:, :, None] * e[:, None])
    w, U = th.linalg.eigh((S / (n - k).clamp(min=1)[:, None, None]).double()); F = (U * w.clamp(min=0).sqrt()[:, None]).float()
    for j in chunks: mean[j] += (F[group[j]] @ th.randn(len(mean[j]), 16, 1, generator=G, device=D))[..., 0]
    return th.where((n[group] >= 3 * k)[:, None], mean, h)
table = {}
for name in names:
    W = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]).astype("f") if name in model.NAMES else panel["W"][int(name), -1].copy(), device=D); a, R, O = W[:16], W[16:272].reshape(16, 16), W[272:].reshape(10, 16)
    for kind, way in {"true": None, **KINDS}.items():
        h = th.zeros(N, 16, device=D)
        for t in range(1, 11): h = th.relu(h @ R.T + X[:, t - 1:t] * a); h = redraw(h, *summary(t, *way)) if way and 3 <= t <= 9 else h
        table.setdefault(kind, []).append(((h @ O.T).argmax(1) == second).float().mean().item())
true = np.array(table.pop("true")); print(f"{'':32s}", *[f"{n:>7s}" for n in names]); print(f"{'true accuracy':32s}", *[f"{v:7.3f}" for v in true])
for kind, v in table.items(): e = np.array(v) - true; print(f"{kind:32s}", *[f"{q:+7.3f}" for q in e], f"   rms {np.sqrt((e**2).mean()):.4f}")
print(f"{time.time() - t0:.0f}s")
