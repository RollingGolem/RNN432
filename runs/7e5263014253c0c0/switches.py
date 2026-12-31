"""usage: switches.py PANEL.npz OUT.npz AGE_INDEX N   How much of the units' switching does the arrival order of the leaders decide?

For each unit and step t = 5..9 the variance of its on/off state splits into a part between groups (places of the K largest so far
and how many are above zero) and a part within them. Units count by how much of the spread of the scores they carry."""
import sys, time
import numpy as np, torch as th
th.set_grad_enabled(False); D = "cuda"; n = 2**18
z = np.load(sys.argv[1]); k = int(sys.argv[3]); N = int(sys.argv[4]); t0 = time.time(); X = th.randn(n, 10, generator=th.Generator(device=D).manual_seed(11), device=D); G = {}
for t in range(5, 10):
    v, o = X[:, :t + 1].topk(4, 1); c = (v > 0)
    for K in (1, 2, 3, 4): key = (o[:, :K] * 10 ** th.arange(K, device=D)).sum(1) * 8 + c[:, :K].sum(1); _, g, m = th.unique(key, return_inverse=True, return_counts=True); G[t, K] = g, m.float()
out = []
for f in z["W"][:N, k]:
    f = th.as_tensor(f, device=D); a, R, O = f[:16], f[16:272].reshape(16, 16), f[272:].reshape(10, 16); h = th.zeros(n, 16, device=D); tot, dec = 0, {K: 0 for K in (1, 2, 3, 4)}; q = []
    for t in range(10):
        h = th.relu(h @ R.T + X[:, t, None] * a)
        if t >= 5: q.append((h > 0).float())
    w = h.std(0) * (O - O.mean(0)).norm(dim=0); w = w / w.sum()
    for t, on in zip(range(5, 10), q):
        p = on.mean(0); tot = tot + (w * p * (1 - p)).sum()
        for K in dec: g, m = G[t, K]; s = th.zeros(len(m), 16, device=D).index_add_(0, g, on) / m[:, None]; within = (m[:, None] / n * s * (1 - s) * m[:, None] / (m[:, None] - 1).clamp(min=1)).sum(0); dec[K] = dec[K] + (w * (p * (1 - p) - within)).sum()
    out.append([tot.item() / 5 * 4] + [dec[K].item() / 5 * 4 for K in (1, 2, 3, 4)])
np.savez(sys.argv[2], v=np.array(out)); print(f"age {z['ages'][k]} {time.time() - t0:.0f}s", flush=True)
