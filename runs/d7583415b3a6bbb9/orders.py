"""Accuracy of a second-argmax network from its weights alone, cheaper than runs/7e5263014253c0c0/leaders.py and with derivatives.

A group is the places, in order, of the positive inputs so far, or of the K largest once there are more. Inputs below zero need no place, zero acts
as a leader of its own. The units are carried as a line through the leading values plus Gaussian noise. Averages over the values use small rules with
positive weights that are exact for every quadratic, so a unit whose switch is settled by the order is carried without error."""
import itertools, math, sys
from functools import lru_cache
import numpy as np, torch as th
from scipy.optimize import linprog
from scipy.special import comb, ndtr, ndtri
from torch.utils.checkpoint import checkpoint
sys.path[:0] = ["runs/7e5263014253c0c0"]
import leaders as L
D = L.D; T = lambda x: th.as_tensor(np.ascontiguousarray(x), dtype=th.float32, device=D)

def compress(Z, w, degree=2):
    """Few of the nodes Z with new positive weights that keep every moment up to the degree. Among all such rules the one with the smallest fourth moments."""
    d = Z.shape[1]; q = [c for k in range(degree + 1) for c in itertools.combinations_with_replacement(range(d), k)]
    if len(w) <= len(q): return Z, w
    s = w.sum(); m = w @ Z / s; X = (Z - m) / np.sqrt(np.maximum(w @ (Z - m) ** 2 / s, 1e-12)); F = np.stack([X[:, list(c)].prod(1) for c in q]); r = linprog((X**4).sum(1), A_eq=F, b_eq=F @ w / s, bounds=(0, None), method="highs"); keep = r.x > 1e-10
    return Z[keep], r.x[keep] * s

@lru_cache(None)
def values(n, c, K, J, ties=0):
    """Rule for the leading values, c positive ones in falling order, or the K largest of n given that at least K are positive."""
    rule = lambda fine: L.near(ties) if ties and fine else L.expo(J); cols, w = [], np.ones(1); left = c
    if c == K < n: E = np.linspace(0, 14, 40001)[1:]; p = np.exp(-E) / 2; e, we = L.gauss_rule(E, p**K * (1 - p) ** (n - K), J); cols, w = L.spread(cols, w, e[None], we); left = K - 1
    for m in range(left, 0, -1): x, wx = rule(m < 3); cols, w = L.spread(cols, w, (cols[-1] if cols else np.zeros(1))[:, None] + x / m, wx)
    return (np.stack([L.half(e) for e in reversed(cols)], 1) if cols else np.zeros((1, 0))), w

@lru_cache(None)
def moves(t, c1, K, J=3, ties=0, degree=2):
    """Ways into groups with c1 leaders at input t: (children, parents (children, k), parent's leaders, V of the parent, new input, V of the child, weights)."""
    n = t + 1; P = L.places(n, c1)[0]; old = ~(P == t).any(1) if c1 else np.ones(1, bool); V, w = values(n, c1, K, J, ties); m = n - K; out = []; x, wx = L.expo(J); at = np.arange(max(c1 - 2, 0)) + 2
    def add(ch, par, c0, X, f, w):  # f maps nodes to (V of the parent, new input, V of the child). Tie gaps keep their nodes, the rest is thinned
        if ties and c1 >= 2:
            key = np.round(np.stack([ndtr(-X[:, 0]) / ndtr(-X[:, 1]), ndtr(-X[:, 1]) / (ndtr(-X[:, 2]) if c1 > 2 else .5)], 1), 6); _, g = np.unique(key, axis=0, return_inverse=True); g = g.ravel(); Q = [compress(X[g == i], w[g == i], degree) for i in range(g.max() + 1)]; X, w = np.concatenate([q[0] for q in Q]), np.concatenate([q[1] for q in Q])
        else: X, w = compress(X, w, degree)
        v0, new, v1 = f(X); one = np.ones((len(w), 1)); out.append((ch, par, c0, T(np.hstack([one, v0])), T(new), T(np.hstack([one, v1])), T(w)))
    grid = lambda u, wu: (np.column_stack([np.repeat(V, np.shape(wu)[-1], 0), np.broadcast_to(u, (len(w), np.shape(wu)[-1])).ravel()]), (w[:, None] * np.broadcast_to(wu, (len(w), np.shape(wu)[-1]))).ravel())
    if old.any() and t >= c1:
        ch = np.where(old)[0]; par = L.find(t, c1, P[old])[:, None] if c1 else np.zeros((1, 1), int)
        X, ww = grid(-L.half(x)[None], wx) if c1 < K else grid(ndtri(ndtr(V[:, -1:]) * np.exp(-x)), wx); add(ch, par, c1, X, lambda X: (X[:, :-1], X[:, -1], X[:, :-1]), ww)
    for r in range(c1):
        ch = np.where(P[:, r] == t)[0]; rest = np.delete(P[ch], r, 1); none = (.5 / ndtr(V[:, -1])) ** m if c1 == K and m > 0 else np.ones(len(w))
        if t >= c1 - 1: add(ch, (L.find(t, c1 - 1, rest) if c1 > 1 else np.zeros(len(ch), int))[:, None], c1 - 1, V, lambda X: (np.delete(X, r, 1), X[:, r], X), w * none)
        if c1 == K and m > 0 and t >= K:
            free = np.array([[d for d in range(t) if d not in row] for row in rest]); par = np.stack([L.find(t, K, np.column_stack([rest, d])) for d in free.T], 1); g, wg = np.polynomial.legendre.leggauss(J); Y = np.log(2 * ndtr(V[:, -1:])) * (g + 1) / 2
            X, ww = grid(ndtri(ndtr(V[:, -1:]) * np.exp(-Y)), m * np.exp(-m * Y) * np.log(2 * ndtr(V[:, -1:])) / 2 * wg); add(ch, par, K, X, lambda X: (np.column_stack([np.delete(X[:, :-1], r, 1), X[:, -1]]), X[:, r], X[:, :-1]), ww)
    return out

def enter(A, S, W, par, V0, x, w):
    """Units' inputs: mean at each node, spread and correlations. Several parents (places of the value that dropped out) are pooled first."""
    a, R = W[:16], W[16:272].reshape(16, 16); par = th.as_tensor(par, device=D); B, Y = A[par], S[par]
    if par.shape[1] > 1: M = B.mean(1); Q = (V0 * w[:, None]).T @ V0 / w.sum(); d = B - M[:, None]; Y = (Y + d @ Q @ d.mT).mean(1); B = M
    else: B, Y = B[:, 0], Y[:, 0]
    Y = R @ Y @ R.T; s = th.diagonal(Y, dim1=-2, dim2=-1).clamp(min=1e-10).sqrt(); return V0 @ (R @ B).mT + x[:, None] * a, s, (Y / (s[..., None] * s[..., None, :])).clamp(-1, 1)

def carry(A, S, W, par, V0, x, V1, w):
    mu, s, rho = enter(A, S, W, par, V0, x, w); m, cs, var = L.rectify(mu, s[:, None]); sw = w.sqrt()[:, None]; f = lambda h: (h * sw).mT @ (h * sw); C = sum(f(h) * rho ** (i + 1) / math.factorial(i + 1) for i, h in enumerate(cs))
    return m.mT @ (V1 * w[:, None]), f(m) + C - th.diag_embed(th.diagonal(C, dim1=-2, dim2=-1)) + th.diag_embed((var * w[:, None]).sum(-2))

def hazard(z): y = z.clamp(min=-20); return th.where(z < -20, -z, th.exp(-y * y / 2 - .9189385 - th.special.log_ndtr(y)))
def orthant(mu, C):
    """P(all coordinates of N(mu, C) above zero), tightest first, refitting a Gaussian to what is left."""
    p = th.ones(mu.shape[:-1], device=D); used = th.zeros_like(mu, dtype=th.bool)
    for _ in range(mu.shape[-1]):
        v = th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5); z = mu / v.sqrt(); i = th.where(used, th.inf, z).detach().argmin(-1, keepdim=True); used = used.scatter(-1, i, True); zi, vi = z.gather(-1, i), v.gather(-1, i); lam = hazard(zi)
        c = C.gather(-1, i[..., None].expand(*C.shape[:-1], 1))[..., 0]; e = (v * vi).sqrt(); c = th.minimum(th.maximum(c, -e), e); p = p * L.Phi(zi)[..., 0]; mu = mu + c * lam / vi.sqrt(); C = C - (lam * (lam + zi) / vi)[..., None] * c[..., None] * c[..., None, :]
    return p

def decide(A, S, W, par, V0, x, w, o):
    """P(right) per child: score gaps to the nine rivals at every node, their covariance after the last ReLU node by node, four closest rivals jointly."""
    mu, s, rho = enter(A, S, W, par, V0, x, w); m, cs, var = L.rectify(mu, s[:, None]); o = o[:, None]; g = (o @ m[..., None])[..., 0]; H = [h[..., None, :] * o for h in cs]; Q = [h @ (rho[:, None] ** (j + 1) / math.factorial(j + 1)) for j, h in enumerate(H)]; var = var - sum(h * h / math.factorial(j + 1) for j, h in enumerate(cs))
    d = (sum((q * h).sum(-1) for q, h in zip(Q, H)) + ((o * o) @ var[..., None])[..., 0]).clamp(min=1e-5); f = g / d.sqrt(); close = f.detach().topk(4, -1, largest=False).indices; pick = close[..., None].expand(*close.shape, 16); o4 = o.expand(*g.shape, 16).gather(-2, pick)
    C = sum(q.gather(-2, pick) @ h.gather(-2, pick).mT for q, h in zip(Q, H)) + (o4 * var[..., None, :]) @ o4.mT; far = L.Phi(f).scatter(-1, close, 1.).prod(-1); return (orthant(g.gather(-1, close), C) * far) @ w

def accuracy(W, K=5, J=3, ties=3, degree=2, part=4e5, low=True):
    """Accuracy of one network, 432 weights in the trainer's order. low adds the 1% of inputs with fewer than two positive values, from two leaders of any sign."""
    keep = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if W.requires_grad else (lambda f, *a: f(*a)); A, S = {0: th.zeros(1, 16, 1, device=D)}, {0: th.zeros(1, 16, 16, device=D)}
    for t in range(9):
        A1, S1 = {}, {}
        for c1 in range(min(K, t + 1) + 1):
            G = len(L.places(t + 1, c1)[0]); a1, a2 = th.zeros(G, 16, c1 + 1, device=D), th.zeros(G, 16, 16, device=D)
            for ch, par, c0, V0, x, V1, w in moves(t, c1, K, J, 0, degree):
                size = int(max(1, part // len(w)))
                for i in range(0, len(ch), size): u, v = keep(carry, A[c0], S[c0], W, par[i:i + size], V0, x, V1, w); at = th.as_tensor(ch[i:i + size], device=D); a1, a2 = a1.index_add(0, at, u), a2.index_add(0, at, v)
            V, w = values(t + 1, c1, K, J); V = np.column_stack([np.ones(len(w)), V]); gram = T(V.T @ (V * w[:, None])); a = th.linalg.solve(gram, a1.mT).mT; A1[c1], S1[c1] = a, a2 - a @ gram @ a.mT
        A, S = A1, S1
    O = W[272:].reshape(10, 16); others = np.array([[j for j in range(10) if j != q] for q in range(10)]); out = 0
    for c1 in range(2, K + 1):
        P = L.places(10, c1)[0]; mass = (comb(10, c1) if c1 < K else sum(comb(10, j) for j in range(K, 11))) / 1024 / len(P)
        for ch, par, c0, V0, x, V1, w in moves(9, c1, K, J, ties, degree):
            q = P[ch, 1]; size = int(max(1, part // len(w) // 4))
            for i in range(0, len(ch), size): u = q[i:i + size]; out = out + keep(decide, A[c0], S[c0], W, par[i:i + size], V0, x, w, O[u][:, None] - O[others[u]]).sum() * mass
    return out + (few(W, keep) if low else 0)

def few(W, keep):
    """Part of the accuracy from inputs with fewer than two positive values."""
    W1 = W[None]; A, S = th.zeros(1, 1, 1, 16, 1, device=D), th.zeros(1, 1, 1, 16, 16, device=D); import slope; return slope.accuracy(W, K=2, classes=(0, 1))
