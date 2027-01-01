"""Accuracy of second-argmax networks from their weights, one curve a group and nothing else. No input is run, nothing is fitted to a truth. Follows runs/0b1132909459b528/curve.py.

A group after n inputs knows the places, in order, of the K largest, how many of the first three are above zero and how close these are (14 kinds). The units are a curve in the input values, h = A f: 1, V and V_i V_j / |V| of the
first three, and z, z^2 / |(V, z)| and z above zero of every other input alone, first those of known place, then the rest, latest first. Every step starts from the curves of the groups. What they miss is dropped."""
import itertools, math, sys
from functools import lru_cache
import numpy as np, torch as th
from scipy.special import ndtr, ndtri
sys.path += [".", "runs/d7583415b3a6bbb9"]
import calc
D, L, T, I, KINDS, SIZE, SOFT, SETS = calc.D, calc.L, calc.T, calc.I, calc.kinds(3), 16, .02, 8  # SETS of points take turns over the groups of the last step, so that their errors average out
kinds = lambda n, K: calc.kinds(min(n, K, 3)); kind = lambda V: calc.kind(V[:, :3])
bends = lambda z, r: [z, z * z / np.hypot(z, r), np.maximum(z, 0)]
def raw(V): r = np.linalg.norm(V[:, :3], axis=1); return np.column_stack([calc.curve(V[:, :3])] + [f for i in range(3, V.shape[1]) for f in bends(V[:, i], r)])
@lru_cache(None)
def frame(n, K):
    """For every kind a map from the terms of known inputs to orthonormal ones, zero where they are dependent."""
    e = raw(np.ones((1, K))).shape[1]; G, m = np.zeros((kinds(n, K), e, e)), np.zeros(kinds(n, K))
    for c in range(K + 1):
        V = calc.leading(n, K, c, calc.spread(2**15, K, 1))[0]; Q, s = raw(V), kind(V)
        for a in np.unique(s): q = Q[s == a]; G[a] += q.T @ q; m[a] += len(q)
    for a in np.flatnonzero(m): g = G[a] / m[a]; d = np.sqrt(np.maximum(np.diag(g), 1e-12)); w, U = np.linalg.eigh(g / d[:, None] / d); G[a] = U * np.where(w > 1e-6, np.maximum(w, 1e-6) ** -.5, 0) / d[:, None]
    return G
def functions(n, V, low, s): f = np.einsum("mi,mij->mj", raw(V), frame(n, V.shape[1])[s]); r = np.linalg.norm(V[:, :3], axis=1); return np.column_stack([f] + [q for z in low for q in bends(z, r)])
def fill(n, K, r, slot, c, N, last, turn=0):
    """Tables of SIZE points for groups with c known inputs above zero, the new input being number r of them (-1: below). slot: where the input that the new one drives out goes. Gives kind of the parent and the child, f of the parent, new input, f of the child, weights."""
    K0, K1 = min(n - 1, K), min(n, K); old = n - K1 - (r < 0); U = calc.spread(N * (1 if last else 9 * max(1, 2 * (min(c, 3) > 1))), K1 + n - K1, hash((n, K, r, slot, c, turn)) % 2**32); V, w = calc.leading(n, K1, c, U[:, :K1], last); s = kind(V); u = U[:, K1:]
    if not last:  # as many points for every kind
        keep, v = [], w; w = np.zeros(len(v))
        for a in np.unique(s): i = np.flatnonzero(s == a); j = i[np.linspace(0, len(i) - 1, min(N, len(i))).astype(int)]; w[j] = v[j] * v[i].sum() / v[j].sum(); keep.append(j)
        keep = np.concatenate(keep); V, w, s, u = V[keep], w[keep], s[keep], u[keep]
    level = ndtr(V[:, -1]); x = V[:, r] if r >= 0 else ndtri(level * u[:, 0]); u = u[:, r < 0:]; out = []
    if slot is not None: level = level * u[:, 0] ** (1 / old); out = [ndtri(level)]; u = u[:, 1:]
    low = [ndtri(level * u[:, i]) for i in range(old - len(out))]; V0 = np.column_stack(([np.delete(V, r, 1)] if r >= 0 else [V]) + out) if n > 1 else np.zeros((len(w), 0)); new = ([x] if r < 0 else []) + (low if slot is None else low[:slot] + out + low[slot:])
    s0 = kind(V0) if n > 1 else 0 * s; f0 = functions(n - 1, V0, low, s0) if n > 1 else np.ones((len(w), 1)); f1 = np.zeros((len(w), 1)) if last else functions(n, V, new, s)
    for a, b in np.unique(np.column_stack([s0, s]), axis=0):
        i = np.flatnonzero((s0 == a) & (s == b))
        for j in range(0, len(i), SIZE): k = i[j:j + SIZE]; yield a, b, *(np.concatenate([y[k], np.zeros((SIZE - len(k), *y.shape[1:]))]) for y in (f0, x, f1, w))
@lru_cache(None)
def ways(n, K, N, salt=0):
    """Every way into the groups after n inputs: child, parent, table, the tables, and per child the projection onto f. After ten, N points for every number above zero, and the weights hold the law of the group. Every salt has points of its own."""
    last = n == 10; K0, K1 = min(n - 1, K), min(n, K); P = L.places(n, K1)[0]; G0, G1, new = len(L.places(n - 1, K0)[0]), len(P), n - 1; tables, rows, S1 = [], [], K1 + 1 if last else kinds(n, K)
    for r in range(-1 if n > K1 else 0, K1):
        ch = np.flatnonzero(P[:, r] == new if r >= 0 else ~(P == new).any(1)); rest = np.delete(P[ch], r, 1) if r >= 0 else P[ch]; slots = range(new - rest.shape[1]) if rest.shape[1] < K0 else [None]; free = np.array([[d for d in range(new)[::-1] if d not in row] for row in rest]).reshape(len(ch), -1); each = max(SIZE, math.ceil(N / len(slots) / SIZE) * SIZE)
        for slot in slots:
            par = L.find(n - 1, K0, rest if slot is None else np.column_stack([rest, free[:, slot]])) if K0 else 0 * ch
            for c, turn in itertools.product(range(K1 + 1), range(SETS if last else 1)):
                mine = slice(turn, None, SETS if last else 1)
                for a, b, *q in fill(n, K, r, slot, c, each, last, turn + SETS * salt): q[3] = q[3] / len(slots) * (L.mass(n, K1, c) / (G1 if last else 1)); rows.append((c if last else b, r + 1, a, len(tables), ch[mine], par[mine])); tables.append(q)
    f0, x, f1, w = (np.stack([q[i] for q in tables]) for i in range(4)); key = np.array([b * (K1 + 1) + r for b, r, *_ in rows]); e = f1.shape[2]; gram = np.zeros((S1 * (K1 + 1), e, e)); np.add.at(gram, key, np.einsum("mni,mn,mnj->mij", f1, w, f1))
    child, parent, table = (I(np.concatenate(q)) for q in zip(*[(b * G1 + ch, a * G0 + par, np.full(len(ch), t)) for b, _, a, t, ch, par in rows])); rank = np.where((P == new).any(1), (P == new).argmax(1), -1) + 1; which = I(np.concatenate([s * (K1 + 1) + rank for s in range(S1)]))
    return child, parent, table, T(f0), T(x), T(w[..., None] * f1), T(w), which, T(np.linalg.pinv(gram, rcond=1e-9, hermitian=True)), I(P[:, 1] if last else P[:, 0])
POINTS = {2: (128, 256), 3: (128, 256), 4: (128, 512)}
def parts(W): return W[:, None, :16, None], W[:, 16:272].reshape(-1, 1, 16, 16), W[:, 272:].reshape(-1, 1, 10, 16)
def curves(W, K=3, salt=0, part=5e7):
    """A of every group after nine inputs, (networks, kinds x places, 16, terms)."""
    a, R, _ = parts(W); A = th.zeros(len(W), 1, 16, 1, device=D)
    for n in range(1, 10):
        child, par, table, f0, x, wf1, _, which, inverse, _ = ways(n, K, POINTS[K][0], salt); B = R @ A; M = th.zeros(len(W), len(which), 16, wf1.shape[2], device=D)
        for i in th.arange(len(child), device=D).split(int(part // (256 * (f0.shape[2] + 2) * len(W)))): M = M.index_add(1, child[i], th.relu(B[:, par[i]] @ f0[table[i]].mT + a * x[table[i]][:, None]) @ wf1[table[i]])
        A = M @ inverse[which]
    return A
def blocks(K=3, size=40000, salt=0): return th.arange(len(ways(10, K, POINTS[K][1], salt)[0]), device=D).split(size)
def gaps(W, B, i, K=3, salt=0):
    """At a block of last points the gap of the right answer to all ten, and the spread of the scores. B = R A."""
    child, par, table, f0, x, _, w, _, _, second = ways(10, K, POINTS[K][1], salt); a, _, O = parts(W); s = O @ th.relu(B[:, par[i]] @ f0[table[i]].mT + a * x[table[i]][:, None]); k = second[child[i] % len(second)]; return s.gather(2, k[None, :, None, None].expand(len(W), -1, 1, s.shape[3])) - s, k, s.std(2), w[table[i]]
def step(u): return th.special.ndtr(u) + u * th.exp(-u * u / 2) * .1994711  # a smooth step that leaves straight and curved functions alone, and so no bias
def nearest(g, k): return g.scatter(2, k[None, :, None, None].expand(len(g), -1, 1, g.shape[3]), th.inf).amin(2)
def read(W, A, K=3, salt=0):
    """Accuracy, counting a gap by its sign, and by a step SOFT x the spread of the scores wide, which has slopes."""
    hard = soft = 0; B = parts(W)[1] @ A
    for i in blocks(K, int(1e5 // len(W)), salt): g, k, sd, w = gaps(W, B, i, K, salt); g = nearest(g, k); hard = hard + ((g > 0) * w).sum((1, 2)).double(); soft = soft + (step(g / (SOFT * sd.detach() + 1e-9)) * w).sum((1, 2))
    return hard, soft
