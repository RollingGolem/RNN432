"""Accuracy of second-argmax networks from their weights alone. No input is run and nothing is fitted. Follows runs/7e5263014253c0c0/leaders.py.

A group is the places, in order, of the K largest inputs so far and how many of them are above zero. Within a group the units are a curved function of
the leaders' values V and of the last m inputs, h = A f(V, z) + e, with Gaussian noise e of covariance S. f holds the products of up to three leaders
over |V|^(degree - 1), and for each recent input z that is no leader z, z^2 / |V| and z above zero. Ordered values have a known law, the same for
every network, sampled by a lattice of N points."""
import itertools, math, sys
from functools import lru_cache
import numpy as np, torch as th
from scipy.special import ndtr, ndtri
from torch.utils.checkpoint import checkpoint
sys.path[:0] = ["runs/7e5263014253c0c0"]
import leaders as L
D = L.D; T = lambda x: th.as_tensor(np.ascontiguousarray(x), dtype=th.float32, device=D); I = lambda x: th.as_tensor(np.ascontiguousarray(x), device=D)

@lru_cache(None)
def generator(N, d):
    """Best of 4,000 random lattice generators by the usual error bound for smooth periodic functions."""
    Z = np.random.default_rng(0).integers(1, N, (4000, d)); Z[:, 0] = 1; e = np.ones((4000, N))
    for j in range(d): x = np.outer(Z[:, j], np.arange(N)) % N / N; e *= 1 + 2 * np.pi**2 * (x * x - x + 1 / 6) * .9**j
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
    for i in range(c - len(up), 0, -1): up.append((up[-1] if up else 0) + gap(i < 3) / i)
    for i in range(k - c): down.append((down[-1] if down else 0) + gap(c + i in (1, 2)) / (n - c - i))
    return np.stack([L.half(e) for e in reversed(up)] + [-L.half(e) for e in down], 1), w / w.sum()

products = lambda k: [list(i) for d in (1, 2, 3) for i in itertools.combinations_with_replacement(range(k), d)]
def curve(V): r = np.linalg.norm(V, axis=1) if V.shape[1] else 1; return np.column_stack([np.ones(len(V))] + [np.prod(V[:, i], 1) / r ** (len(i) - 1) for i in products(V.shape[1])])
@lru_cache(None)
def frame(n, k, c):
    """Map from the functions of the leaders to orthonormal ones, zero where they are dependent."""
    B = curve(leading(n, k, c, lattice(4096, k, 1))[0]) if k else np.ones((1, 1)); s = np.sqrt((B * B).mean(0)); e, U = np.linalg.eigh((B / s).T @ (B / s) / len(B)); return U * np.where(e > 1e-5, np.maximum(e, 1e-5) ** -.5, 0) / s[:, None]
def functions(n, V, z, c, K):
    """f at every node, z holds the recent inputs, None where that input leads."""
    r = np.linalg.norm(V, axis=1) if V.shape[1] else 1; o = np.zeros(len(V)); B = curve(V) @ frame(n, V.shape[1], c); return np.column_stack([B, np.zeros((len(V), 1 + len(products(K)) - B.shape[1]))] + [f for u in z for f in ((o, o, o) if u is None else (u, u * u / r, np.maximum(u, 0)))])

def nodes(t, K, m, r, code, c1, N, ties):
    """Nodes for one way into class c1: list of (class of the parent, f of the parent, new input, f of the child, weights)."""
    k1 = min(t + 1, K); low = [j for j in range(m) if code[j] == 1]; U = lattice(N, k1 + (t >= K) + len(low), abs(hash((t, r, code, c1)))); V1, w = leading(t + 1, k1, c1, U[:, :k1], ties); out = []; free = t + 1 - K if r >= 0 else 1
    none = (.5 / ndtr(V1[:, -1])) ** free if t >= K and r >= 0 and c1 == K else None  # chance that the value that falls out of the leaders is below zero
    for part in ((0, 1) if none is not None else (0,)):
        V0 = np.delete(V1, r, 1) if r >= 0 else V1; u = None; v = w
        if t >= K: y = U[:, k1]; y, v = (y, w) if none is None else (none * y, w * none) if part else (none + (1 - none) * y, w * (1 - none)); u = ndtri(ndtr(V1[:, -1]) * y ** (1 / free))
        if t >= K and r >= 0: V0 = np.column_stack([V0, u])
        x = V1[:, r] if r >= 0 else u; z = [None] * m
        for i, j in enumerate(low): z[j] = ndtri(ndtr(V0[:, -1]) * U[:, k1 + 1 + i])
        c0 = c1 - (0 <= r < c1) + (none is not None and not part); new = [x if r < 0 else None] + [u if code[j] == 2 else z[j] for j in range(m - 1)]; out.append((c0, functions(t, V0, z, c0, K), x, functions(t + 1, V1, new[:m], c1, K), v))
    return out

@lru_cache(None)
def ways(t, K, m, N):
    """Every way into the groups after input t. Arrays child, parent, table, share, then tables of f of the parent, new input, f of the child and weights, then per child which projection onto f, and the projections.
    A recent input leads (0), is low (1) or just fell out of the leaders (2)."""
    k0, k1 = min(t, K), min(t + 1, K); P = L.places(t + 1, k1)[0]; G0, G1 = len(L.places(t, k0)[0]), len(P); rows = []
    for r in range(-1, k1):
        ch = np.where(P[:, r] == t if r >= 0 else ~(P == t).any(1))[0]; rest = np.delete(P[ch], r, 1) if r >= 0 else P[ch]
        if r < 0 and t < K: continue
        for d in np.array([[d for d in range(t) if d not in row] for row in rest]).T if r >= 0 and t >= K else [0 * ch - 1]:
            code = sum([3**j * np.where(d == t - 1 - j, 2, (rest != t - 1 - j).all(1) & (t > j)) for j in range(m)], 0 * ch); rows.append(np.column_stack([0 * ch + r, code, ch, L.find(t, k0, np.column_stack([rest, d]) if t >= K and r >= 0 else rest) if k0 else 0 * ch]))
    R = np.concatenate(rows); pairs, tables, first = [], [], np.full((k1 + 1) * G1, -1); inverse, seen = [], {}
    for r, code in np.unique(R[:, :2], axis=0):
        ch, par = R[(R[:, 0] == r) & (R[:, 1] == code)].T[2:]; digits = tuple(int(code) // 3**j % 3 for j in range(m))
        for c1 in range(k1 + 1):
            for c0, *q in nodes(t, K, m, int(r), digits, c1, N, t == 9): pairs.append(np.column_stack([c1 * G1 + ch, c0 * G0 + par, 0 * ch + len(tables), 0 * ch + (r >= 0 and t >= K)])); tables.append(q)
    Q = np.concatenate(pairs); share = np.where(Q[:, 3], 1 / max(t + 1 - K, 1), 1.); order = np.argsort(Q[:, 0], kind="stable"); s = Q[order]; start = np.unique(s[:, 0], return_index=True)[1]; which = np.empty((k1 + 1) * G1, int)
    for g, (i, j) in enumerate(zip(start, [*start[1:], len(s)])):  # groups entered by the same tables share a projection
        key = tuple(sorted(s[i:j, 2])); which[s[i, 0]] = seen.setdefault(key, len(seen))
        if len(inverse) < len(seen): inverse.append(np.linalg.pinv(sum((share[order[i]] * (tables[b][2] * tables[b][3][:, None]).T @ tables[b][2] for b in key)), rcond=1e-7, hermitian=True))
    return *(I(Q[:, i]) for i in range(3)), T(share), *(T(np.stack([q[i] for q in tables])) for i in range(4)), I(which), T(np.stack(inverse))

def units(E, a, par, f0, x):
    """Mean, Hermite coefficients and variance of the units after the new input at every node, and the correlations of what went into them."""
    B, s, rho = (q[:, par] for q in E); return *L.rectify((B @ f0.mT).mT.contiguous() + x[..., None] * a[:, None, None], s[:, :, None]), rho
def carry(B, s, rho, a, par, f0, x, f1, w):
    m, cs, var, rho = units((B, s, rho), a, par, f0, x); w = w[..., None]; C = 0
    for j in (3, 2, 1, 0): C = (C + (cs[j] * w).mT @ cs[j]) * rho / (j + 1)
    return (m * w).mT @ f1, (m * w).mT @ m + C - th.diag_embed(th.diagonal(C, dim1=-2, dim2=-1)) + th.diag_embed((var * w).sum(-2))

def hazard(z): y = z.clamp(min=-20); return th.where(z < -20, -z, th.exp(-y * y / 2 - .9189385 - th.special.log_ndtr(y)))
def orthant(mu, C):
    """P(all coordinates of N(mu, C) above zero), tightest first, refitting a Gaussian to what is left."""
    p = th.ones(mu.shape[:-1], device=D); used = th.zeros_like(mu, dtype=th.bool)
    for _ in range(mu.shape[-1]):
        v = th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5); z = mu / v.sqrt(); i = th.where(used, th.inf, z).detach().argmin(-1, keepdim=True); used = used.scatter(-1, i, True); zi, vi = z.gather(-1, i), v.gather(-1, i); lam = hazard(zi)
        c = C.gather(-1, i[..., None].expand(*C.shape[:-1], 1))[..., 0]; e = (v * vi).sqrt(); c = th.minimum(th.maximum(c, -e), e); p = p * L.Phi(zi)[..., 0]; mu = mu + c * lam / vi.sqrt(); C = C - (lam * (lam + zi) / vi)[..., None] * c[..., None] * c[..., None, :]
    return p
def decide(B, s, rho, a, par, f0, x, w, o):
    """P(right) per way: score gaps o to the nine rivals at every node, four closest rivals jointly."""
    m, cs, var, rho = units((B, s, rho), a, par, f0, x); b, p, n, _ = m.shape; own = var - sum(c * c / math.factorial(j + 1) for j, c in enumerate(cs)); g = m @ o.mT; C = 0; gaps = lambda y: y @ o.mT
    for j in (3, 2, 1, 0): C = (C + cs[j][..., None] * cs[j][..., None, :]) * (rho[:, :, None] / (j + 1))  # series in the correlation, last term first
    C = (gaps(gaps(C.reshape(b, p, n * 16, 16)).view(b, p, n, 16, 9).mT.reshape(b, p, n * 9, 16)) + gaps((own[:, :, :, None] * o[:, :, None]).reshape(b, p, n * 9, 16))).view(b, p, n, 9, 9)
    f = g / th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5).sqrt(); near = f.detach().topk(4, -1, largest=False).indices; far = L.Phi(f).scatter(-1, near, 1.).prod(-1); return ((orthant(g.gather(-1, near), C.gather(-2, near[..., None].expand(b, p, n, 4, 9)).gather(-1, near[..., None, :].expand(b, p, n, 4, 4))) * far) * w).sum(-1)

def accuracy(W, K=4, m=2, N=256, part=2e5):
    """Accuracy of networks, rows of 432 weights in the trainer's order."""
    keep = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if W.requires_grad else (lambda f, *a: f(*a)); b = len(W); a, R, O = W[:, :16], W[:, 16:272].reshape(b, 1, 16, 16), W[:, 272:].reshape(b, 10, 16); size = int(max(1, part // N // b)); A, S = th.zeros(b, 1, 16, 1 + len(products(K)) + 3 * m, device=D), th.zeros(b, 1, 16, 16, device=D)
    for t in range(10):
        child, par, table, share, f0, x, f1, w, which, inverse = ways(t, K, m, N); Y = R @ S @ R.mT; s = th.diagonal(Y, dim1=-2, dim2=-1).clamp(min=1e-10).sqrt(); E = R @ A, s, (Y / (s[..., None] * s[..., None, :])).clamp(-1, 1); cut = [slice(i, i + size) for i in range(0, len(child), size)]
        if t == 9: break
        M1, M2 = th.zeros(b, len(which), 16, A.shape[-1], device=D), th.zeros(b, len(which), 16, 16, device=D)
        for i in cut: h = table[i]; u, v = keep(carry, *E, a, par[i], f0[h], x[h], f1[h], w[h]); q = share[i, None, None]; M1, M2 = M1.index_add(1, child[i], u * q), M2.index_add(1, child[i], v * q)
        A = M1 @ inverse[which]; S = M2 - A @ M1.mT
    P = L.places(10, K)[0]; G = len(P); rivals = I([[j for j in range(10) if j != q] for q in range(10)]); gap = O[:, :, None] - O[:, rivals]; second = I(P[:, 1])[child % G]; weight = share * T([L.mass(10, K, c) / G for c in range(K + 1)])[child // G]
    return sum((keep(decide, *E, a, par[i], f0[table[i]], x[table[i]], w[table[i]], gap[:, second[i]]) * weight[i]).sum(-1) for i in cut)
