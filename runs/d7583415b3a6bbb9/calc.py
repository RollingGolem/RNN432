"""Accuracy of second-argmax networks from their weights alone. No input is run and nothing is fitted. Follows runs/7e5263014253c0c0/leaders.py.

A group is the places, in order, of the K largest inputs so far (the leaders) and its kind: how many of them are above zero and how close neighbours are.
Within a group the units are a sum of terms, h = A f + e. The leaders' values V enter together, as 1, V and V_i V_j / |V|, and every lower input z enters
alone, as z, z^2 / |(V, z)| and z above zero. The rest e is Gaussian noise of covariance S. Lower inputs sit in slots, latest first. Ordered values have a
known law, the same for every network, which fixed Sobol points stand for."""
import itertools, math, sys
from functools import lru_cache
import numpy as np, torch as th
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from torch.utils.checkpoint import checkpoint
sys.path += [".", "runs/7e5263014253c0c0"]
import leaders as L
D = L.D; T = lambda x: th.as_tensor(np.ascontiguousarray(x), dtype=th.float32, device=D); I = lambda x: th.as_tensor(np.ascontiguousarray(x), device=D)

def spread(n, d, seed): return np.clip(qmc.Sobol(d, rng=seed).random(2 ** math.ceil(math.log2(n))), 1e-9, 1 - 1e-9)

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

products = lambda k: [list(i) for d in (1, 2) for i in itertools.combinations_with_replacement(range(k), d)]
def curve(V): r = np.maximum(np.linalg.norm(V, axis=1), 1e-9) if V.shape[1] else 1; return np.column_stack([np.ones(len(V))] + [np.prod(V[:, i], 1) / r ** (len(i) - 1) for i in products(V.shape[1])])
CUTS = .5, .8; kinds = lambda k: 1 + sum((len(CUTS) + 1) ** j for j in range(k))
def kind(V):
    """Number of a group's kind: how many leaders are above zero and, for each neighbouring pair of them, between which cuts their ratio lies."""
    c = (V > 0).sum(1); q = np.zeros(len(V), int)
    for i in range(V.shape[1] - 1): q = np.where(i < c - 1, q * (len(CUTS) + 1) + sum(V[:, i + 1] > cut * V[:, i] for cut in CUTS), q)
    return np.array([0] + [kinds(j) for j in range(V.shape[1])])[c] + q
@lru_cache(None)
def frame(n, k, s):
    """Map from the leaders' products to orthonormal ones within a kind, zero where they are dependent."""
    c = next(c for c in range(k + 1) if s < kinds(c)); V = leading(n, k, c, spread(2**15, k, 1))[0] if k else np.zeros((1, 0)); B = curve(V[kind(V) == s]); m = np.sqrt((B * B).mean(0)); e, U = np.linalg.eigh((B / m).T @ (B / m) / len(B)); return U * np.where(e > 1e-6, np.maximum(e, 1e-6) ** -.5, 0) / m[:, None]
width = lambda K: 1 + len(products(K)) + 3 * (10 - K)
def functions(n, V, low, s, K):
    """f at every node of one kind, low holds the lower inputs, latest first."""
    r = np.linalg.norm(V, axis=1) if V.shape[1] else 1; B = curve(V) @ frame(n, V.shape[1], s); f = np.zeros((len(V), width(K))); f[:, :B.shape[1]] = B
    for j, z in enumerate(low): i = 1 + len(products(K)) + 3 * j; f[:, i:i + 3] = np.column_stack([z, z * z / np.hypot(z, r), np.maximum(z, 0)])
    return f

SPLIT, SIZE = 4, 16  # groups with several parents take a quarter of the nodes from each, nodes go in tables of SIZE
def nodes(t, K, r, slot, c1, N):
    """Tables for one way into the groups with c1 leaders above zero, the new input being leader r (-1: none) and the leader it drives out going to a slot: list of (kind of the parent, kind of the child, f of the parent, new input, f of the child, weights).
    N nodes for every kind of child, at the last input for every c1."""
    k1 = min(t + 1, K); late = t >= K; last = t == 9; many = (len(CUTS) + 1) ** max(c1 - 1, 0); each = N if late and r < 0 else N // SPLIT; free = t + 1 - K if r >= 0 else 1; both = late and r >= 0 and c1 == K; out = []
    U = spread(each if last else each * many * 4, t + 1, abs(hash((t, r, slot, c1))) % 2**32); V1, w = leading(t + 1, k1, c1, U[:, :k1], last); s1 = np.full(len(V1), c1) if last else kind(V1)
    if not last:  # as many nodes for every kind
        keep, v = [], w; w = np.zeros(len(v))
        for s in np.unique(s1): i = np.where(s1 == s)[0]; j = i[np.linspace(0, len(i) - 1, min(each, len(i))).astype(int)]; w[j] = v[j] * v[i].sum() / v[j].sum(); keep.append(j)
        keep = np.concatenate(keep); U, V1, w, s1 = U[keep], V1[keep], w[keep], s1[keep]
    none = (.5 / ndtr(V1[:, -1])) ** free if both else None  # chance that the leader driven out is below zero
    for below in ((0, 1) if both else (0,)):
        V0 = np.delete(V1, r, 1) if r >= 0 else V1; x = V1[:, r]; v = w; low = []
        if late: y = U[:, k1]; y, v = (y, w) if not both else (none * y, w * none) if below else (none + (1 - none) * y, w * (1 - none)); u = ndtri(ndtr(V1[:, -1]) * y ** (1 / free)); V0, x = (np.column_stack([V0, u]), x) if r >= 0 else (V0, u); low = [ndtri(ndtr(V0[:, -1]) * q) for q in U[:, k1 + 1:].T]
        new = low if not late else [x] + low if r < 0 else low[:slot] + [u] + low[slot:]; s0 = kind(V0)
        for a, b in np.unique(np.column_stack([s0, s1]), axis=0):
            i = np.where((s0 == a) & (s1 == b))[0]; f0 = functions(t, V0[i], [z[i] for z in low], a, K); f1 = np.zeros((len(i), 1)) if last else functions(t + 1, V1[i], [z[i] for z in new], b, K)
            for j in range(0, len(i), SIZE): pad = lambda y: np.concatenate([y[j:j + SIZE], np.zeros((SIZE - len(y[j:j + SIZE]), *y.shape[1:]))]); out.append((a, b, pad(f0), pad(x[i]), pad(f1), pad(v[i])))
    return out

@lru_cache(None)
def ways(t, K, N):
    """Every way into the groups after input t: child, parent, table and share of each, the tables, and per child the projection onto f and the weight of its nodes."""
    k0, k1 = min(t, K), min(t + 1, K); P = L.places(t + 1, k1)[0]; G0, G1 = len(L.places(t, k0)[0]), len(P); S1 = k1 + 1 if t == 9 else kinds(k1); pairs, tables, e = [], [], 1 if t == 9 else width(K); gram, total = np.zeros((S1, k1 + 1, e, e)), np.zeros((S1, k1 + 1))
    for r in range(-1 if t >= K else 0, k1):
        ch = np.where(P[:, r] == t if r >= 0 else ~(P == t).any(1))[0]; rest = np.delete(P[ch], r, 1) if r >= 0 else P[ch]; out = np.array([[d for d in range(t)[::-1] if d not in row] for row in rest]).T if r >= 0 and t >= K else [None]
        for slot, d in enumerate(out):
            par = L.find(t, k0, rest if d is None else np.column_stack([rest, d])) if k0 else 0 * ch
            for c1 in range(k1 + 1):
                for a, b, *q in nodes(t, K, r, slot, c1, N): gram[b, r + 1] += (q[2] * q[3][:, None]).T @ q[2] / len(out); total[b, r + 1] += q[3].sum() / len(out); pairs.append(np.column_stack([b * G1 + ch, a * G0 + par, 0 * ch + len(tables), 0 * ch + len(out)])); tables.append(q)
    Q = np.concatenate(pairs); rank = np.where((P == t).any(1), (P == t).argmax(1), -1) + 1; which = np.concatenate([s * (k1 + 1) + rank for s in range(S1)]); inverse = np.stack([np.linalg.pinv(g, rcond=1e-7, hermitian=True) for g in gram.reshape(-1, e, e)])
    return *(I(Q[:, i]) for i in range(3)), T(1 / Q[:, 3]), *(T(np.stack([q[i] for q in tables])) for i in range(4)), I(which), T(inverse), T(total.reshape(-1).clip(1e-12))

def units(E, a, par, i, f0, x):
    """At every node the mean of the units after the new input, the pieces that give their covariance, sum h_n h_n' rho^n / n! with the tail as one last term, and the correlations rho of what went into them."""
    B, s, rho = (q[:, par] for q in E); m, h, var = L.rectify((B @ f0[i].mT).mT.contiguous() + x[i][..., None] * a[:, None, None], s[:, :, None]); return m, (*h, (24 * (var - sum(c * c / math.factorial(j + 1) for j, c in enumerate(h)))).clamp(min=1e-12).sqrt()), rho
def carry(B, s, rho, a, par, i, f0, x, f1, w):
    m, h, rho = units((B, s, rho), a, par, i, f0, x); w = w[i][..., None]; C = (h[4] * w).mT @ h[4] * rho
    for j in (3, 2, 1, 0): C = (C + (h[j] * w).mT @ h[j]) * rho / (j + 1)
    return (m * w).mT @ f1[i], (m * w).mT @ m + C

def hazard(z): y = z.clamp(min=-20); return th.where(z < -20, -z, th.exp(-y * y / 2 - .9189385 - th.special.log_ndtr(y)))
def orthant(mu, C):
    """P(all coordinates of N(mu, C) above zero), tightest first, refitting a Gaussian to what is left."""
    p = th.ones(mu.shape[:-1], device=D); used = th.zeros_like(mu, dtype=th.bool)
    for _ in range(mu.shape[-1]):
        v = th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5); z = mu / v.sqrt(); i = th.where(used, th.inf, z).detach().argmin(-1, keepdim=True); used = used.scatter(-1, i, True); zi, vi = z.gather(-1, i), v.gather(-1, i); lam = hazard(zi)
        c = C.gather(-1, i[..., None].expand(*C.shape[:-1], 1))[..., 0]; e = (v * vi).sqrt(); c = th.minimum(th.maximum(c, -e), e); p = p * L.Phi(zi)[..., 0]; mu = mu + c * lam / vi.sqrt(); C = C - (lam * (lam + zi) / vi)[..., None] * c[..., None] * c[..., None, :]
    return p
def decide(B, s, rho, a, par, i, f0, x, w, o):
    """P(right) per way: score gaps o to the nine rivals at every node, four closest rivals jointly."""
    m, h, rho = units((B, s, rho), a, par, i, f0, x); b, p, n, _ = m.shape; g = m @ o.mT; C = h[4][..., None] * h[4][..., None, :] * rho[:, :, None]; gaps = lambda y: y @ o.mT
    for j in (3, 2, 1, 0): C = (C + h[j][..., None] * h[j][..., None, :]) * (rho[:, :, None] / (j + 1))
    C = gaps(gaps(C.reshape(b, p, n * 16, 16)).view(b, p, n, 16, 9).mT.reshape(b, p, n * 9, 16)).view(b, p, n, 9, 9)
    f = g / th.diagonal(C, dim1=-2, dim2=-1).clamp(min=1e-5).sqrt(); near = f.detach().topk(4, -1, largest=False).indices; far = L.Phi(f).scatter(-1, near, 1.).prod(-1); return ((orthant(g.gather(-1, near), C.gather(-2, near[..., None].expand(b, p, n, 4, 9)).gather(-1, near[..., None, :].expand(b, p, n, 4, 4))) * far) * w[i]).sum(-1)

def accuracy(W, K=4, N=512, last=1024, part=2e5):
    """Accuracy of networks, rows of 432 weights in the trainer's order. N nodes for every group, last for every group and number above zero at the last input."""
    keep = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if W.requires_grad else (lambda f, *a: f(*a)); b = len(W); a, R, O = W[:, :16], W[:, 16:272].reshape(b, 1, 16, 16), W[:, 272:].reshape(b, 10, 16); size = int(max(1, part // SIZE // b)); A, S = th.zeros(b, 1, 16, width(K), device=D), th.zeros(b, 1, 16, 16, device=D)
    for t in range(10):
        child, par, table, share, f0, x, f1, w, which, inverse, total = ways(t, K, last if t == 9 else N); Y = R @ S @ R.mT; s = th.diagonal(Y, dim1=-2, dim2=-1).clamp(min=1e-10).sqrt(); E = R @ A, s, (Y / (s[..., None] * s[..., None, :])).clamp(-1, 1); cut = [slice(i, i + size) for i in range(0, len(child), size)]
        if t == 9: break
        M1, M2 = th.zeros(b, len(which), 16, width(K), device=D), th.zeros(b, len(which), 16, 16, device=D)
        for i in cut: u, v = keep(carry, *E, a, par[i], table[i], f0, x, f1, w); q = share[i, None, None]; M1, M2 = M1.index_add(1, child[i], u * q), M2.index_add(1, child[i], v * q)
        A = M1 @ inverse[which]; S = (M2 - A @ M1.mT) / total[which][:, None, None]
    P = L.places(10, K)[0]; G = len(P); rivals = I([[j for j in range(10) if j != q] for q in range(10)]); gap = O[:, :, None] - O[:, rivals]; second = I(P[:, 1])[child % G]; weight = share * T([L.mass(10, K, c) / G for c in range(K + 1)])[child // G]
    return sum((keep(decide, *E, a, par[i], table[i], f0, x, w, gap[:, second[i]]) * weight[i]).sum(-1) for i in cut)
