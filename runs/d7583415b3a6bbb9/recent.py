"""Accuracy of a second-argmax network from its weights alone. No input is run and nothing is fitted. Follows runs/7e5263014253c0c0/leaders.py.

A group is the places, in order, of the K largest inputs so far and how many of them are above zero. Within a group the units are a curved function of
the leaders' values and of the last m inputs, h = A f(V, z) + e, with Gaussian noise e of covariance S. f holds 1, V and V_i V_j / |V|, and for each
recent input z that is no leader z, z^2 / |V| and z above zero. Ordered values have a known law, the same for every network, sampled by a lattice."""
import itertools, math, sys
from functools import lru_cache
import numpy as np, torch as th
from scipy.special import ndtr, ndtri
from torch.utils.checkpoint import checkpoint
sys.path[:0] = ["runs/7e5263014253c0c0"]
import leaders as L
D = L.D; T = lambda x: th.as_tensor(np.ascontiguousarray(x), dtype=th.float32, device=D)

@lru_cache(None)
def generator(N, d):
    """Best of 4,000 random lattice generators by the usual error bound for smooth periodic functions."""
    g = np.random.default_rng(0); Z = g.integers(1, N, (4000, d)); Z[:, 0] = 1; e = np.ones((4000, N)); i = np.arange(N)
    for j in range(d): x = np.outer(Z[:, j], i) % N / N; e *= 1 + 2 * np.pi**2 * (x * x - x + 1 / 6) * .9**j
    return Z[e.mean(1).argmin()]
def lattice(N, d, seed): x = (np.outer(np.arange(N), generator(N, d)) / N + np.random.default_rng(seed).random(d)) % 1; return np.clip(1 - abs(2 * x - 1), 1e-9, 1 - 1e-9)

@lru_cache(None)
def smallest(n, k): E = np.linspace(0, 20, 200001); p = np.exp(-E) / 2; c = np.cumsum(p**k * (1 - p) ** (n - k)); return c / c[-1], E
def leading(n, k, c, U, ties=False):
    """The k largest of n normals in falling order, given that exactly c of them are above zero, and weights. ties crowds points where the first three nearly tie."""
    w = np.ones(len(U)); up, down, col = [], [], iter(U.T)
    def gap(fine):
        nonlocal w; u = next(col)
        if ties and fine: w = w * 2 * u; u = u * u
        return -np.log1p(-u)
    if c == k < n: up.append(np.interp(next(col), *smallest(n, k)))
    for m in range(c - len(up), 0, -1): up.append((up[-1] if up else 0) + gap(m < 3) / m)
    for i in range(k - c): down.append((down[-1] if down else 0) + gap(c + i in (1, 2)) / (n - c - i))
    return np.stack([L.half(e) for e in reversed(up)] + [-L.half(e) for e in down], 1) if k else np.zeros((len(U), 0)), w / w.sum()

def curved(V): i, j = np.triu_indices(V.shape[1]); return np.column_stack([np.ones(len(V)), V] + ([V[:, i] * V[:, j] / np.linalg.norm(V, axis=1)[:, None]] if V.shape[1] > 1 else []))
@lru_cache(None)
def frame(n, k, c):
    """Map from the functions of the leaders to orthonormal ones."""
    B = curved(leading(n, k, c, lattice(4096, k, 1))[0]) if k else np.ones((1, 1)); s = np.sqrt((B * B).mean(0)); e, U = np.linalg.eigh((B / s).T @ (B / s) / len(B)); keep = e > 1e-5; return U[:, keep] / np.sqrt(e[keep]) / s[:, None]
def functions(n, V, z, c):
    """f at every node. z holds the recent inputs, None where that input leads."""
    r = np.linalg.norm(V, axis=1) if V.shape[1] else 1; return np.column_stack([curved(V) @ frame(n, V.shape[1], c)] + [f for u in z for f in ((np.zeros(len(V)),) * 3 if u is None else (u, u * u / r, np.maximum(u, 0)))])

@lru_cache(None)
def moves(t, K, m):
    """Ways into the groups after input t: {(rank of the new input or -1, what each recent input is): (children, parents, share)}. A recent input leads (0), is low (1) or just fell out of the leaders (2)."""
    k0, k1 = min(t, K), min(t + 1, K); P = L.places(t + 1, k1)[0]; rows = []
    for r in range(-1, k1):
        ch = np.where(P[:, r] == t if r >= 0 else ~(P == t).any(1))[0]; rest = np.delete(P[ch], r, 1) if r >= 0 else P[ch]
        if r < 0 and t < K or not len(ch): continue
        fell = np.array([[d for d in range(t) if d not in row] for row in rest]).T if r >= 0 and t >= K else [np.full(len(ch), -1)]
        for d in fell: par = L.find(t, k0, np.column_stack([rest, d]) if d[0] >= 0 else rest) if k0 else 0 * ch; code = sum(3**j * np.where(d == t - 1 - j, 2, (rest != t - 1 - j).all(1) & (t > j)) for j in range(m)) + 0 * ch; rows.append(np.column_stack([0 * ch + r, code, ch, par]))
    R = np.concatenate(rows); return {(r, tuple(code // 3**j % 3 for j in range(m))): (*R[(R[:, 0] == r) & (R[:, 1] == code)].T[2:], 1 / (t + 1 - K) if r >= 0 and t >= K else 1.) for r, code in np.unique(R[:, :2], axis=0)}

@lru_cache(None)
def rule(t, K, m, r, code, c1, N, ties=False):
    """Nodes for one way: list of (class of the parent, f of the parent, new input, f of the child, weights)."""
    k0, k1 = min(t, K), min(t + 1, K); low = [j for j in range(m) if code[j] == 1]; U = lattice(N, k1 + (t >= K) + len(low), hash((t, r, code, c1)) % 2**32); V1, w = leading(t + 1, k1, c1, U[:, :k1], ties); below = lambda v, u: ndtri(ndtr(v) * u); V0 = np.delete(V1, r, 1) if r >= 0 else V1; u = None
    if t >= K: u = below(V1[:, -1], U[:, k1] ** (1 / (t + 1 - K if r >= 0 else 1)))
    if t >= K and r >= 0: V0 = np.column_stack([V0, u])
    x = V1[:, r] if r >= 0 else u; z = [None] * m
    for i, j in enumerate(low): z[j] = below(V0[:, -1], U[:, k1 + 1 + i])
    new = [x if r < 0 else None] + [u if code[j] == 2 else z[j] for j in range(m - 1)]; c0 = (V0 > 0).sum(1); f1 = functions(t + 1, V1, new[:m], c1); return [(int(c), T(functions(t, V0[c0 == c], [q if q is None else q[c0 == c] for q in z], int(c))), T(x[c0 == c]), T(f1[c0 == c]), T(w[c0 == c])) for c in np.unique(c0)]

def enter(A, S, W):
    """Units' inputs of every group before the new one: f's coefficients, spread, powers of the correlations."""
    R = W[16:272].reshape(16, 16); Y = R @ S @ R.T; s = th.diagonal(Y, dim1=-2, dim2=-1).clamp(min=1e-10).sqrt(); rho = (Y / (s[..., None] * s[..., None, :])).clamp(-1, 1); return R @ A, s, th.stack([rho ** (i + 1) / math.factorial(i + 1) for i in range(4)], 1)
def units(E, W, par, f0, x): B, s, rho = (q[par] for q in E); return L.rectify((B @ f0.T).mT + x[:, None] * W[:16], s[:, None]), rho
def carry(B, s, rho, W, par, f0, x, f1, w):
    (m, cs, var), rho = units((B, s, rho), W, par, f0, x); sw = w.sqrt()[:, None]; g = lambda h: (h * sw).mT @ (h * sw); C = sum(g(h) * rho[:, i] for i, h in enumerate(cs)); return m.mT @ (f1 * w[:, None]), g(m) + C - th.diag_embed(th.diagonal(C, dim1=-2, dim2=-1)) + th.diag_embed((var * w[:, None]).sum(-2))

def hazard(z): y = z.clamp(min=-20); return th.where(z < -20, -z, th.exp(-y * y / 2 - .9189385 - th.special.log_ndtr(y)))
def orthant(mu, C):
    """P(all coordinates of N(mu, C) above zero), tightest first, refitting a Gaussian to what is left."""
    p = th.ones(mu.shape[:-1], device=D); used = th.zeros_like(mu, dtype=th.bool)
    for _ in range(mu.shape[-1]):
        v = th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5); z = mu / v.sqrt(); i = th.where(used, th.inf, z).detach().argmin(-1, keepdim=True); used = used.scatter(-1, i, True); zi, vi = z.gather(-1, i), v.gather(-1, i); lam = hazard(zi)
        c = C.gather(-1, i[..., None].expand(*C.shape[:-1], 1))[..., 0]; e = (v * vi).sqrt(); c = th.minimum(th.maximum(c, -e), e); p = p * L.Phi(zi)[..., 0]; mu = mu + c * lam / vi.sqrt(); C = C - (lam * (lam + zi) / vi)[..., None] * c[..., None] * c[..., None, :]
    return p
def decide(B, s, rho, W, par, f0, x, w, o):
    """P(right) per way: score gaps o to the nine rivals at every node, four closest rivals jointly."""
    (m, cs, var), rho = units((B, s, rho), W, par, f0, x); o = o[:, None]; g = (o @ m[..., None])[..., 0]; H = [h[..., None, :] * o for h in cs]; Q = [h @ rho[:, None, j] for j, h in enumerate(H)]; var = var - sum(h * h / math.factorial(j + 1) for j, h in enumerate(cs))
    d = (sum((q * h).sum(-1) for q, h in zip(Q, H)) + ((o * o) @ var[..., None])[..., 0]).clamp(min=1e-5); f = g / d.sqrt(); close = f.detach().topk(4, -1, largest=False).indices; pick = close[..., None].expand(*close.shape, 16); o4 = o.expand(*g.shape, 16).gather(-2, pick)
    C = sum(q.gather(-2, pick) @ h.gather(-2, pick).mT for q, h in zip(Q, H)) + (o4 * var[..., None, :]) @ o4.mT; far = L.Phi(f).scatter(-1, close, 1.).prod(-1); return (orthant(g.gather(-1, close), C) * far) @ w

def accuracy(W, K=4, m=2, N=128, part=3e5):
    """Accuracy of one network, 432 weights in the trainer's order."""
    keep = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if W.requires_grad else (lambda f, *a: f(*a)); split = lambda n, size: (slice(i, i + size) for i in range(0, n, size)); state = {0: (th.zeros(1, 16, 1 + 3 * m, device=D), th.zeros(1, 16, 16, device=D))}; at = lambda i: th.as_tensor(i, device=D)
    for t in range(9):
        E = {c: enter(*q, W) for c, q in state.items()}; state = {}; k1 = min(t + 1, K); G = len(L.places(t + 1, k1)[0])
        for c1 in range(k1 + 1):
            M1 = M2 = gram = 0
            for (r, code), (ch, par, share) in moves(t, K, m).items():
                for c0, f0, x, f1, w in rule(t, K, m, r, code, c1, N):
                    if not th.is_tensor(gram): e = f1.shape[1]; M1, M2, gram = th.zeros(G, 16, e, device=D), th.zeros(G, 16, 16, device=D), th.zeros(G, e, e, device=D, dtype=th.double)
                    gram = gram.index_add(0, at(ch), (share * (f1 * w[:, None]).T @ f1).double().expand(len(ch), -1, -1))
                    for i in split(len(ch), int(max(1, part // len(w)))): u, v = keep(carry, *E[c0], W, at(par[i]), f0, x, f1, w); M1, M2 = M1.index_add(0, at(ch[i]), share * u), M2.index_add(0, at(ch[i]), share * v)
            A = th.linalg.solve(gram + 1e-7 * th.eye(e, device=D), M1.mT.double()).mT; state[c1] = A.float(), M2 - (A @ gram @ A.mT).float()
    E = {c: enter(*q, W) for c, q in state.items()}; O = W[272:].reshape(10, 16); P = L.places(10, K)[0]; others = np.array([[j for j in range(10) if j != q] for q in range(10)]); out = 0
    for c1 in range(K + 1):
        for (r, code), (ch, par, share) in moves(9, K, m).items():
            for c0, f0, x, f1, w in rule(9, K, m, r, code, c1, N, True):
                for i in split(len(ch), int(max(1, part // len(w) // 6))): q = P[ch[i], 1]; out = out + keep(decide, *E[c0], W, at(par[i]), f0, x, w, O[q][:, None] - O[others[q]]).sum() * share * L.mass(10, K, c1) / len(P)
    return out
