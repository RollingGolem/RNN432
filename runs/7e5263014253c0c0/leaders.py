"""Accuracy of a second-argmax network from its weights alone. No input is run and nothing is fitted.

After t inputs a group is (places of the K largest so far in order, how many of them are above zero). Places are uniform and the
values V of these leaders have a known law, the same for every network. In each group the units are carried as a line through V
plus Gaussian noise, h = A [1, V] + e with covariance S. A new input either becomes a leader, and the smallest leader u joins the
rest, or it stays below them. Given V and u the units' next inputs are Gaussian, so means and covariances after the ReLU follow
from normal integrals, and the average over (V, u) is a Gauss rule in the exponential spacings of ordered values."""
import itertools, math
from functools import lru_cache
import numpy as np, torch as th
from scipy.special import ndtr, ndtri, comb
th.set_grad_enabled(False); D, F = "cuda" if th.cuda.is_available() else "cpu", th.float32  # double gives the same four digits

def gauss_rule(x, w, n):
    """n-point Gauss rule of a density given on a fine grid, by Lanczos."""
    w = w / w.sum(); q = np.sqrt(w); a, b, Q = [], [], [q]
    for _ in range(n):
        v = x * Q[-1]; a.append(Q[-1] @ v)
        for _ in range(2):
            for p in Q: v = v - (p @ v) * p
        b.append(np.linalg.norm(v)); Q.append(v / b[-1])
    e, U = np.linalg.eigh(np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)); return e, U[0] ** 2

@lru_cache(None)
def expo(n): x, w = np.polynomial.laguerre.laggauss(n); return x, w
@lru_cache(None)
def near(n): x, w = np.polynomial.legendre.leggauss(n); s = (x + 1) / 2; return -np.log1p(-s * s), w * s  # the same law with nodes crowding zero, where ties are
half = lambda E: -ndtri(np.exp(-E) / 2)  # |z| whose survival is exp(-E)

def spread(cols, w, x, wx):
    """Tensor step: every row so far with every node. x may depend on the row (rows, nodes)."""
    n = np.shape(wx)[-1]; x, wx = np.broadcast_to(x, (len(w), n)), np.broadcast_to(wx, (len(w), n))
    return [np.repeat(c, n) for c in cols] + [x.ravel()], (w[:, None] * wx).ravel()

@lru_cache(None)
def leaders(n, k, c, J, ties=0):
    """Rule for the k largest of n normals, in order, given that exactly c of them are above zero. J nodes per gap, ties for the
    gaps that separate the first three."""
    rule = lambda fine: near(ties) if ties and fine else expo(J); cols, w = [], np.ones(1); up, down = [], []
    if c == k and n > k:  # the k-th largest, given that it is positive
        E = np.linspace(0, 14, 40001)[1:]; p = np.exp(-E) / 2; dens = p ** k * (1 - p) ** (n - k); e, we = gauss_rule(E, dens, J); cols, w = spread(cols, w, e[None], we); up, left = [0], k - 1
    else: left = c
    for m in range(left, 0, -1): (x, wx), base = rule(m < 3), cols[up[-1]] if up else np.zeros(len(w)); cols, w = spread(cols, w, base[:, None] + x / m, wx); up.append(len(cols) - 1)
    for i in range(k - c): (x, wx), base = rule(c + i in (1, 2)), cols[down[-1]] if down else np.zeros(len(w)); cols, w = spread(cols, w, base[:, None] + x / (n - c - i), wx); down.append(len(cols) - 1)
    return np.stack([half(cols[i]) for i in reversed(up)] + [-half(cols[i]) for i in down], 1), w

def below(v, m, split, J):
    """Rules for the largest of m normals below v (m = 1: any one). With split, u above and below zero apart."""
    x, wx = expo(J); P = ndtr(v)[:, None]; inv = lambda Y: ndtri(P * np.exp(-Y))
    if not split: return [(inv(x[None] / m), np.broadcast_to(wx, (len(v), J)))]
    L = np.log(2 * P); g, wg = np.polynomial.legendre.leggauss(J); Y = L * (g + 1) / 2; dens = m * np.exp(-m * Y) * L / 2 * wg
    return [(inv(Y), dens), (inv(L + x[None] / m), np.exp(-m * L) * wx)]

def mass(n, k, c): return comb(n, c) / 2**n if c < k else sum(comb(n, j) for j in range(k, n + 1)) / 2**n

def fine(n, k, c, J): return J if mass(n, k, c) > .05 else 2  # rare sign patterns get by with coarse rules

@lru_cache(None)
def places(t, k):
    P = list(itertools.permutations(range(t), k)); P = np.array(P, int).reshape(len(P), k); code = np.full(11**k, -1); code[(P * 11 ** np.arange(k)).sum(1)] = np.arange(len(P)); return P, code
def find(t, k, P): return places(t, k)[1][(P * 11 ** np.arange(k)).sum(-1)]

@lru_cache(None)
def moves(t, K):
    """Children after input t (the t+1st): for each kind of move the child groups, their parents and the new input's rank (None: below)."""
    k, k1 = min(t, K), min(t + 1, K); P, out = places(t + 1, k1)[0], []; old = ~(P == t).any(1)
    if t >= K: out.append((None, np.where(old)[0], find(t, k, P[old])[:, None]))
    for r in range(k1):
        ch = np.where(P[:, r] == t)[0]; rest = np.delete(P[ch], r, 1)
        if t < K: out.append((r, ch, find(t, k, rest)[:, None])); continue
        free = np.array([[d for d in range(t) if d not in row] for row in rest]); out.append((r, ch, np.stack([find(t, k, np.column_stack([rest, d])) for d in free.T], 1)))
    return out

T = lambda x: th.as_tensor(np.ascontiguousarray(x), dtype=F, device=D)

@lru_cache(None)
def rules(t, K, r, c1, J, J0=3, ties=0):
    """For a move into class c1: list of (parent class, [1, V] of the parent, new input, [1, V'] of the child, weights).
    J nodes for each gap between leaders, J0 for the value that stays or falls below them."""
    k1 = min(t + 1, K); V, w = leaders(t + 1, k1, c1, J, ties); one = np.ones; out = []
    if t < K: x = V[:, r]; return [(c1 - (r < c1), T(np.column_stack([one(len(w)), np.delete(V, r, 1)])), T(x), T(np.column_stack([one(len(w)), V])), T(w))]
    for i, (u, wu) in enumerate(below(V[:, -1], 1 if r is None else t + 1 - K, r is not None and c1 == K, J0)):
        n = u.shape[1]; W = np.repeat(V, n, 0); u, ww = u.ravel(), (w[:, None] * wu).ravel(); row = np.column_stack([one(len(ww)), W])
        if r is None: out.append((c1, T(row), T(u), T(row), T(ww)))
        else: out.append((c1 - (r < c1) + (c1 == K and i == 0), T(np.column_stack([one(len(ww)), np.delete(W, r, 1), u])), T(W[:, r]), T(row), T(ww)))
    return out

phi = lambda z: th.exp(-z * z / 2) / math.sqrt(2 * math.pi); Phi = lambda z: th.special.ndtr(z)

def rectify(mu, s):
    """Mean of ReLU(y), y normal, and the first Hermite coefficients that give covariances: cov = sum c_n c_n' rho^n / n!."""
    z = mu / s; P, p = Phi(z), phi(z); m = mu * P + s * p; return m, (s * P, s * p, -s * z * p, s * (z * z - 1) * p), (mu * mu + s * s) * P + mu * s * p - m * m

def orthant(mu, C):
    """P(all coordinates of N(mu, C) above zero), one at a time, tightest first, each time refitting a Gaussian to what is left."""
    n = mu.shape[-1]; p = th.ones(mu.shape[:-1], dtype=F, device=D); used = th.zeros_like(mu, dtype=th.bool)
    for _ in range(n):
        v = th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5); z = mu / v.sqrt(); i = th.where(used, th.inf, z).argmin(-1, keepdim=True); used = used.scatter(-1, i, True)
        zi, vi = z.gather(-1, i), v.gather(-1, i); q = Phi(zi).clamp(min=1e-30); lam = th.where(zi < -8, -zi, phi(zi) / q); c = C.gather(-1, i[..., None].expand(*C.shape[:-1], 1))[..., 0]; e = (v * vi).sqrt(); c = c.clamp(-e, e)
        p = p * q[..., 0]; mu = mu + c * lam / vi.sqrt(); C = C - (lam * (lam + zi) / vi)[..., None] * c[..., None] * c[..., None, :]
    return p

def moments(A, S, W, t, K, r, par, c0, V0, x):
    """Mean, Hermite coefficients, variance and input correlations of the units after input t, per parent group and node."""
    a, R = W[:, :16], W[:, 16:272].reshape(-1, 16, 16); P = th.as_tensor(par, device=D); RA = th.einsum("bij,b...jk->b...ik", R, A[:, P, c0]); Y = th.einsum("bij,b...jk,blk->b...il", R, S[:, P, c0], R)
    s = th.diagonal(Y, dim1=-2, dim2=-1).clamp(min=1e-10).sqrt(); mu = th.einsum("b...ik,nk->b...ni", RA, V0) + (x[:, None] * a[:, None, :])[:, None, None]
    return *rectify(mu, s[..., None, :]), (Y / (s[..., None] * s[..., None, :])).clamp(-1, 1)

def carry(W, K=3, J=3, early=4):
    """The carried state after nine inputs: lines A and covariances S by (network, places, leaders above zero)."""
    B = len(W); A, S = th.zeros(B, 1, 1, 16, 1, dtype=F, device=D), th.zeros(B, 1, 1, 16, 16, dtype=F, device=D)
    for t in range(9):
        k1 = min(t + 1, K); G = len(places(t + 1, k1)[0]); n = early if t + 1 <= K else J; M1, M2 = th.zeros(B, G, k1 + 1, 16, k1 + 1, dtype=F, device=D), th.zeros(B, G, k1 + 1, 16, 16, dtype=F, device=D)
        for r, ch, par in moves(t, K):
            for c1 in range(k1 + 1):
                for c0, V0, x, V1, w in rules(t, K, r, c1, fine(t + 1, k1, c1, n) if t + 1 > K else n):
                    m, cs, var, rho = moments(A, S, W, t, K, r, par, c0, V0, x); sw = w.sqrt()[:, None]; f = lambda h: (h * sw).mT @ (h * sw)
                    M1[:, ch, c1] += th.einsum("n,bcpni,nk->bcik", w, m, V1) / par.shape[1]; cov = sum(f(h) * rho ** (i + 1) / math.factorial(i + 1) for i, h in enumerate(cs))
                    M2[:, ch, c1] += (f(m) + cov + th.diag_embed((var * w[:, None]).sum(-2) - th.diagonal(cov, dim1=-2, dim2=-1))).mean(2)
        A, S = th.zeros_like(M1), th.zeros_like(M2)
        for c1 in range(k1 + 1):
            V, w = leaders(t + 1, k1, c1, fine(t + 1, k1, c1, n) if t + 1 > K else n); V = T(np.column_stack([np.ones(len(w)), V])); gram = V.T @ (V * T(w)[:, None]); A[:, :, c1] = th.linalg.solve(gram, M1[:, :, c1].mT).mT; S[:, :, c1] = M2[:, :, c1] - A[:, :, c1] @ gram @ A[:, :, c1].mT
    return A, S

def decide(A, S, W, K=3, ties=3, J=3, part=150000):
    """Probability of the right answer by places of the largest and the runner-up, after the tenth input."""
    O = W[:, 272:].reshape(-1, 10, 16); out = th.zeros(len(W), 100, dtype=F, device=D); P, G = places(10, K)[0], len(places(10, K)[0]); others = np.array([[j for j in range(10) if j != q] for q in range(10)])
    for r, ch, par in moves(9, K):
        p, q = P[ch, 0], P[ch, 1]; size = max(1, part // (len(W) * par.shape[1]))
        for i in (slice(k, k + size) for k in range(0, len(ch), size)):
            o = (O[:, q[i], None] - O[:, others[q[i]]])[:, :, None, None]; to = th.as_tensor(p[i] * 10 + q[i], device=D)  # score gaps to the nine rivals
            for c1 in range(K + 1):
                for c0, V0, x, V1, w in rules(9, K, r, c1, fine(10, K, c1, J), 2, fine(10, K, c1, ties)):
                    step = max(1, part // (len(W) * o.shape[1] * par.shape[1]))
                    for z in range(0, len(w), step):
                        m, cs, var, rho = moments(A, S, W, 9, K, r, par[i], c0, V0[z:z + step], x[z:z + step]); g = (o @ m[..., None])[..., 0]; d = 0
                        L = [h[..., None, :] * o for h in cs]; LQ = [l @ (rho[:, :, :, None] ** (j + 1) / math.factorial(j + 1)) for j, l in enumerate(L)]
                        for j, h in enumerate(cs): d = d + (LQ[j] * L[j]).sum(-1); var = var - h * h / math.factorial(j + 1)
                        d = (d + ((o * o) @ var[..., None])[..., 0]).clamp(min=1e-5); f = g / d.sqrt(); close = f.topk(4, -1, largest=False).indices; pick = close[..., None].expand(*close.shape, 16)
                        o4 = o.expand(*g.shape, 16).gather(-2, pick); C = sum(a.gather(-2, pick) @ l.gather(-2, pick).mT for a, l in zip(LQ, L)) + (o4 * var[..., None, :]) @ o4.mT
                        far = Phi(f).scatter(-1, close, 1.).prod(-1)  # the five rivals furthest behind count one by one
                        out.index_add_(1, to, (orthant(g.gather(-1, close), C) * far * w[z:z + step]).sum(-1).mean(2) * mass(10, K, c1) / G)
    return out

def accuracy(W, K=3, J=3, early=4, ties=3, cells=False):
    """Networks as rows of 432 weights in the trainer's order. Accuracy, or its parts by places of the largest and the runner-up."""
    W = th.as_tensor(np.asarray(W), dtype=F, device=D).reshape(-1, 432); v = decide(*carry(W, K, J, early), W, K, ties, J); return (v if cells else v.sum(1)).cpu().numpy()
