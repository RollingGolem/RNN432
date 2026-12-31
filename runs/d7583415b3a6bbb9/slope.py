"""Derivatives of the leaders calculation (runs/7e5263014253c0c0/leaders.py) with respect to the 432 weights. Pieces are recomputed on the way back to save memory."""
import math, sys
import numpy as np, torch as th
from torch.utils.checkpoint import checkpoint
sys.path[:0] = [".", "runs/7e5263014253c0c0"]
import leaders as L
D = L.D
def orthant(mu, C):
    """leaders.orthant with a hazard whose derivative stays finite far in the tail."""
    p = th.ones(mu.shape[:-1], device=D); used = th.zeros_like(mu, dtype=th.bool)
    for _ in range(mu.shape[-1]):
        v = th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5); z = mu / v.sqrt(); i = th.where(used, th.inf, z).detach().argmin(-1, keepdim=True); used = used.scatter(-1, i, True)
        zi, vi = z.gather(-1, i), v.gather(-1, i); safe = zi.clamp(min=-20); lam = th.where(zi < -20, -zi, th.exp(-safe * safe / 2 - .9189385 - th.special.log_ndtr(safe))); c = C.gather(-1, i[..., None].expand(*C.shape[:-1], 1))[..., 0]; e = (v * vi).sqrt(); c = th.minimum(th.maximum(c, -e), e)
        p = p * L.Phi(zi)[..., 0]; mu = mu + c * lam / vi.sqrt(); C = C - (lam * (lam + zi) / vi)[..., None] * c[..., None] * c[..., None, :]
    return p
def step(A, S, W, t, K, r, par, c0, V0, x, V1, w):
    m, cs, var, rho = L.moments(A, S, W, t, K, r, par, c0, V0, x); sw = w.sqrt()[:, None]; f = lambda h: (h * sw).mT @ (h * sw); cov = sum(f(h) * rho ** (i + 1) / math.factorial(i + 1) for i, h in enumerate(cs))
    return th.einsum("n,bcpni,nk->bcik", w, m, V1) / par.shape[1], (f(m) + cov + th.diag_embed((var * w[:, None]).sum(-2) - th.diagonal(cov, dim1=-2, dim2=-1))).mean(2)
def last(A, S, W, K, r, par, c0, V0, x, w, o):
    m, cs, var, rho = L.moments(A, S, W, 9, K, r, par, c0, V0, x); g = (o @ m[..., None])[..., 0]; H = [h[..., None, :] * o for h in cs]; Q = [h @ (rho[:, :, :, None] ** (j + 1) / math.factorial(j + 1)) for j, h in enumerate(H)]; d = sum((q * h).sum(-1) for q, h in zip(Q, H)); var = var - sum(h * h / math.factorial(j + 1) for j, h in enumerate(cs))
    d = (d + ((o * o) @ var[..., None])[..., 0]).clamp(min=1e-5); f = g / d.sqrt(); close = f.detach().topk(4, -1, largest=False).indices; pick = close[..., None].expand(*close.shape, 16); o4 = o.expand(*g.shape, 16).gather(-2, pick)
    C = sum(q.gather(-2, pick) @ h.gather(-2, pick).mT for q, h in zip(Q, H)) + (o4 * var[..., None, :]) @ o4.mT; far = L.Phi(f).scatter(-1, close, 1.).prod(-1)
    return (orthant(g.gather(-1, close), C) * far * w).sum(-1).mean(2)
def accuracy(W, K=3, J=3, early=4, ties=3, part=60000, classes=None):
    """Same number as leaders.accuracy, for one network, with a graph. classes keeps only inputs with so many leaders above zero."""
    W = W.reshape(1, 432); keep = lambda f, *a: checkpoint(f, *a, use_reentrant=False); A, S = th.zeros(1, 1, 1, 16, 1, device=D), th.zeros(1, 1, 1, 16, 16, device=D)
    for t in range(9):
        k1 = min(t + 1, K); G = len(L.places(t + 1, k1)[0]); n = early if t + 1 <= K else J; M1, M2 = [], []
        for c1 in range(k1 + 1):
            q = L.fine(t + 1, k1, c1, n) if t + 1 > K else n; a1, a2 = th.zeros(1, G, 16, k1 + 1, device=D), th.zeros(1, G, 16, 16, device=D)
            for r, ch, par in L.moves(t, K):
                for c0, V0, x, V1, w in L.rules(t, K, r, c1, q):
                    size = max(1, part // (par.shape[1] * len(w)) * 4)
                    for i in range(0, len(ch), size): u, v = keep(step, A, S, W, t, K, r, par[i:i + size], c0, V0, x, V1, w); at = th.as_tensor(ch[i:i + size], device=D); a1, a2 = a1.index_add(1, at, u), a2.index_add(1, at, v)
            V, w = L.leaders(t + 1, k1, c1, q); V = L.T(np.column_stack([np.ones(len(w)), V])); gram = V.T @ (V * L.T(w)[:, None]); a = th.linalg.solve(gram, a1.mT).mT; M1.append(a); M2.append(a2 - a @ gram @ a.mT)
        A, S = th.stack(M1, 2), th.stack(M2, 2)
    O = W[:, 272:].reshape(1, 10, 16); P, G = L.places(10, K)[0], len(L.places(10, K)[0]); others = np.array([[j for j in range(10) if j != q] for q in range(10)]); out = 0
    for r, ch, par in L.moves(9, K):
        q = P[ch, 1]
        for c1 in classes or range(K + 1):
            for c0, V0, x, V1, w in L.rules(9, K, r, c1, L.fine(10, K, c1, J), 2, L.fine(10, K, c1, ties)):
                size = max(1, part // (par.shape[1] * len(w)))
                for i in range(0, len(ch), size): o = (O[:, q[i:i + size], None] - O[:, others[q[i:i + size]]])[:, :, None, None]; out = out + keep(last, A, S, W, K, r, par[i:i + size], c0, V0, x, w, o).sum() * L.mass(10, K, c1) / G
    return out
def gradient(W, **k):
    with th.enable_grad(): w = th.as_tensor(W, device=D, dtype=th.float32).clone().requires_grad_(); v = accuracy(w, **k); g, = th.autograd.grad(v, w)
    return v.item(), g.detach()
def curvature(W, steps=12, h=.003, seed=0, **k):
    """Leading curvature of the calculation at W by Lanczos, from differences of slopes over +-h. Returns value, slope, eigenvalues, directions."""
    v, g = gradient(W, **k); W = th.as_tensor(W, device=D, dtype=th.float32); q = th.randn(432, generator=th.Generator(device=D).manual_seed(seed), device=D); Q, a, b = [q / q.norm()], [], []
    for i in range(steps):
        y = (gradient(W + h * Q[-1], **k)[1] - gradient(W - h * Q[-1], **k)[1]) / (2 * h); a.append((y @ Q[-1]).item())
        for _ in range(2):
            for u in Q: y = y - (u @ y) * u
        b.append(y.norm().item()); Q.append(y / b[-1])
    e, V = np.linalg.eigh(np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)); o = np.argsort(-abs(e)); return v, g, e[o], (th.stack(Q[:-1], 1) @ th.as_tensor(V[:, o].copy(), device=D, dtype=th.float32)).T
