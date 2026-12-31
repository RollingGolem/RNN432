"""usage: ladder.py PANEL.npz OUT.npz MODES AGES N [heat]   Which information, carried from input to input, lets a calculation see luck?

Every step is exact. Between steps each input's state is redrawn from what a summary of its group keeps, so the accuracy that
is left is the best any calculation carrying that summary could reach. Groups are the places of the running leaders.
  gauss   means and covariances of the units and the leading values (what ordinary deduction carries)
  order   the same numbers, but the leading values keep their true law and only the units are redrawn, given them
  +on     groups also split by which units are on
  +pre    the units' inputs before the ReLU are redrawn instead of their outputs after it
  +x      the latest input is kept exactly as well, for one step
  +sign   groups also split by how many leaders are above zero
  +topN   like +on for the N units whose switching carries most of the answer, not all sixteen
Digits say how many leaders are kept: order2 the largest two, order3 three, order4 four. order5p3 keeps five values and three places."""
import sys, time
import numpy as np, torch as th
th.set_grad_enabled(False); D = "cuda"; BITS = (2 ** th.arange(16)).to(D)

def moments(v, gid, m):
    """Counts, means and covariances of v by group, in double precision."""
    n, d = v.shape; cnt = th.bincount(gid, minlength=m).double(); iu = th.triu_indices(d, d, device=D)
    mu = th.zeros(m, d, device=D, dtype=th.float64).index_add_(0, gid, v.double()) / cnt[:, None]; s = th.zeros(m, iu.shape[1], device=D, dtype=th.float64)
    for k in range(0, n, 2**17): e = v[k:k + 2**17].double() - mu[gid[k:k + 2**17]]; s.index_add_(0, gid[k:k + 2**17], e[:, iu[0]] * e[:, iu[1]])
    C = th.zeros(m, d, d, device=D, dtype=th.float64); C[:, iu[0], iu[1]] = s / cnt[:, None]; return cnt, mu, C + C.mT - th.diag_embed(th.diagonal(C, dim1=1, dim2=2))

def root(C):
    d = C.shape[1]; tr = th.diagonal(C, dim1=1, dim2=2).sum(1) / d
    L, bad = th.linalg.cholesky_ex(C + (1e-9 * tr + 1e-12)[:, None, None] * th.eye(d, device=D, dtype=th.float64))
    if (bad > 0).any(): e, U = th.linalg.eigh(C[bad > 0]); L[bad > 0] = U * e.clamp(min=0).sqrt()[:, None, :]
    return L * (th.diagonal(C, dim1=1, dim2=2) > 0)[:, :, None]

def redraw(h, lead, gid, order, g):
    """h and the leading values, redrawn by group. With order the leaders stay and h is a line through them plus Gaussian noise."""
    n, k = lead.shape; m = int(gid.max()) + 1; cnt, mu, C = moments(th.cat([h, lead], 1), gid, m); keep = (cnt[gid] < 30)[:, None]
    if order:
        A = C[:, 16:, 16:]; A = A + 1e-9 * th.diag_embed(th.diagonal(A, dim1=1, dim2=2)) + 1e-12 * th.eye(k, device=D, dtype=th.float64)
        B = th.linalg.solve(A, C[:, 16:, :16]).mT; L = root(C[:, :16, :16] - B @ C[:, 16:, :16]).float(); a = (mu[:, :16] - (B @ mu[:, 16:, None])[:, :, 0]).float(); B = B.float()
        z = th.randn(n, 16, generator=g, device=D); out = h.clone()
        for i in range(0, n, 2**17): q = gid[i:i + 2**17]; out[i:i + 2**17] = a[q] + th.einsum("nij,nj->ni", B[q], lead[i:i + 2**17]) + th.einsum("nij,nj->ni", L[q], z[i:i + 2**17])
        return th.where(keep, h, out), lead
    L, mu = root(C).float(), mu.float(); z = th.randn(n, 16 + k, generator=g, device=D); v = th.cat([h, lead], 1); out = v.clone()
    for i in range(0, n, 2**17): q = gid[i:i + 2**17]; out[i:i + 2**17] = mu[q] + th.einsum("nij,nj->ni", L[q], z[i:i + 2**17])
    v = th.where(keep, v, out); return v[:, :16], v[:, 16:]

def influence(a, R, O, X):
    """How much of the spread of the scores each unit carries, times how evenly it splits between on and off at the last step."""
    h = th.zeros(2**15, 16, device=D)
    for t in range(10): h = th.relu(h @ R.T + X[:2**15, t, None] * a)
    p = (h > 0).float().mean(0); return h.std(0) * (O - O.mean(0)).norm(dim=0) * 4 * p * (1 - p)

def run(f, X, mode, seed=8):
    f = th.as_tensor(np.asarray(f), device=D, dtype=th.float32); a, R, O = f[:16], f[16:272].reshape(16, 16), f[272:].reshape(10, 16); n = len(X)
    mode, *extra = mode.split("+"); on, pre, late, sign = (k in extra for k in ("on", "pre", "x", "sign")); few = [int(k[3:]) for k in extra if k.startswith("top")]; bits = BITS; order = mode.startswith("order"); K, _, Kp = mode[5:].partition("p") if mode != "none" else ("3", "", ""); K = int(K); Kp = int(Kp or K)
    g = th.Generator(device=D).manual_seed(seed); h = th.zeros(n, 16, device=D); top = th.full((n, K), -1e9, device=D); pos = th.full((n, K), -1, dtype=th.long, device=D)
    if few: on, bits = True, th.where(influence(a, R, O, X).argsort(descending=True).argsort() < few[0], BITS, 0)
    for t in range(10):
        y = h @ R.T + X[:, t, None] * a; h = th.relu(y); T = th.cat([top, X[:, t, None]], 1); o = T.argsort(1, descending=True)[:, :K]
        top = T.gather(1, o); pos = th.cat([pos, th.full((n, 1), t, dtype=th.long, device=D)], 1).gather(1, o)
        if t == 9 or mode == "none": continue
        k = min(t + 1, K); key = th.zeros(n, dtype=th.long, device=D)
        for j in range(Kp): key = key * 11 + pos[:, j] + 1
        if sign: key = key * 8 + (top > 0).sum(1)
        if on: _, c, m = th.unique(key * 65536 + ((h > 0).long() * bits).sum(1), return_inverse=True, return_counts=True); key = th.where(m[c] >= 60, 10**9 + c, key)
        lead = th.cat([top[:, :k], X[:, t, None]], 1) if late and t >= K else top[:, :k]
        y, lead = redraw(y if pre else h, lead, th.unique(key, return_inverse=True)[1], order, g); h = th.relu(y) if pre else y; top[:, :k] = lead[:, :k]
    p, q = (pos[:, 0], pos[:, 1]) if K > 1 else X.topk(2, 1).indices.T
    cell = p * 10 + q; hit = ((h @ O.T).argmax(1) == q).float(); return (th.bincount(cell, weights=hit, minlength=100) / n).cpu().numpy()  # hits by places of the largest and the runner-up

def inputs(logn, seed=7): return th.randn(2**logn, 10, generator=th.Generator(device=D).manual_seed(seed), device=D)

if __name__ == "__main__":
    t0 = time.time(); z = np.load(sys.argv[1]); modes = sys.argv[3].split(","); ages = [int(v) for v in sys.argv[4].split(",")]; N = int(sys.argv[5]); X = inputs(18); out = {}
    at = [list(z["ages"]).index(a) for a in ages]
    for m in modes:
        out[m] = np.array([[run(z["W"][i, k], X, m) for i in range(N)] for k in at])
        if len(sys.argv) > 6: weak = np.argsort(z["now"])[:len(z["now"]) // 3][:int(sys.argv[6])]; out[m + "|heat"] = np.array([[run(z["hW"][a, i], X, m) for i in weak] for a in (0, 1)])
    np.savez(sys.argv[2], modes=modes, at=at, **out); print(" ".join(modes), f"{time.time() - t0:.0f}s", flush=True)
