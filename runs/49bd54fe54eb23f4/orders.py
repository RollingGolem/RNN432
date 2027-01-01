"""The fine level, and the reading. No input is run, nothing is fitted to a truth.

A group of the fine level knows the complete arrival order of its inputs, how many are above zero, and a small cell for how close in size neighbouring values are and how deep the lowest lies. In a cell the units are straight lines in the
sorted values. It has one parent, the same order without the newest input. Orders share their points. Places (places.py) cover all groups, the fine level a fixed, evenly spread set of orders, and only its difference counts, taken at the same points."""
import math
import numpy as np, torch as th
from functools import lru_cache
import places
calc, D, L, T, I = places.calc, places.D, places.L, places.T, places.I
POOL, LEAST, N, LAST = 2**18, 48, 32, 128  # points that stand for a law, the fewest in a cell, points a cell, points for the commonest number above zero at the last step
@lru_cache(None)
def orders(full, shift=0):
    """All orders of the first full inputs, one each of nine. Per step the parent and rank of the newest input, and the places by falling value."""
    P, steps = np.zeros((1, 1), int), {}
    for n in range(2, 10):
        m = len(P)
        if n <= full: par, r = np.repeat(np.arange(m), n), np.tile(np.arange(n), m)
        else: par = np.arange(m); u, v = {6: (7, 11), 7: (3, 13), 8: (5, 17), 9: (2, 19)}[n]; r = ((par * (math.sqrt(u) % 1) + par * math.pi + shift * math.sqrt(v)) % 1 * n).astype(int)
        Q = np.zeros((len(par), n), int)
        for q in range(n): i = r == q; Q[np.ix_(i, [j for j in range(n) if j != q])] = P[par[i]]; Q[i, q] = n - 1
        steps[n] = par, r; P = Q
    return steps, P
shape = lambda n, B: (*(B[i] if i < len(B) - 1 else 1 for i in range(n - 1)), B[-1]) if n > 1 else (1,)  # bins for every pair of neighbours from the top, then for depth
cells = lambda n, B: math.prod(shape(n, B))
def rawcell(V, B):
    """Bins crowd where neighbours are nearly equal, for that is where answers turn."""
    n = V.shape[1]; out = np.zeros(len(V), int); size = abs(V)
    for i, b in enumerate(shape(n, B)):
        if b > 1: x = size[:, -1] / (size[:, -1] + size[:, 0] + 1e-12) if i == n - 1 else 1 - np.sqrt(1 - np.minimum(size[:, i], size[:, i + 1]) / np.maximum(np.maximum(size[:, i], size[:, i + 1]), 1e-12)); out = out * b + np.minimum((x * b).astype(int), b - 1)
    return out
@lru_cache(None)
def law(n, c): return calc.leading(n, n, c, calc.spread(POOL, n, 100 * n + c))[0]
@lru_cache(None)
def merged(n, c, B):
    """Cells with too few points join the nearest that has enough."""
    m = np.bincount(rawcell(law(n, c), B), minlength=cells(n, B)); good = np.flatnonzero(m >= LEAST); at = np.stack(np.unravel_index(np.arange(len(m)), shape(n, B)), 1); return np.concatenate([good[(abs(q[:, None] - at[good][None]).sum(2) - 1e-9 * m[good]).argmin(1)] for q in np.array_split(at, max(1, len(at) // 500))])
def cell(V, c, B): return merged(V.shape[1], c, B)[rawcell(V, B)]
@lru_cache(None)
def frame(n, c, B):
    """For every cell a map from the sorted values to orthonormal combinations."""
    V = law(n, c); s = cell(V, c, B); out = np.zeros((cells(n, B), n, n))
    for a in np.unique(s): q = V[s == a]; d = np.sqrt((q * q).mean(0)) + 1e-12; e, U = np.linalg.eigh((q / d).T @ (q / d) / len(q)); out[a] = U * np.where(e > 1e-6, np.maximum(e, 1e-6) ** -.5, 0) / d[:, None]
    return out
lines = lambda V, c, B, s: np.einsum("mi,mij->mj", V, frame(V.shape[1], c, B)[s])
@lru_cache(None)
def table(n, c, B):
    """N points in every cell, and the map from the units there to the cell's lines."""
    s = cell(law(n, c), c, B); keep = merged(n, c, B); pick = np.zeros((cells(n, B), N), int)
    for a in np.unique(keep): i = np.flatnonzero(s == a); pick[a] = i[np.linspace(0, len(i) - 1, N).astype(int)]
    V = law(n, c)[pick[keep]]; f = np.stack([lines(v, c, B, np.full(N, a)) for v, a in zip(V, keep)]); return V, T(np.stack([q @ np.linalg.pinv(q.T @ q, rcond=1e-9, hermitian=True) for q in f]))
@lru_cache(None)
def into(n, c, r, B):
    """For the points of class c with the newest input at rank r: cell of the parent, its values, the newest input."""
    V = table(n, c, B)[0]; U = np.delete(V, r, 2).reshape(-1, n - 1); c0 = c - (r < c); s = cell(U, c0, B); return I(s), T(lines(U, c0, B, s)), T(V[:, :, r].reshape(-1))
@lru_cache(None)
def final(c, r, B, turn):
    """Points of the last step, fewer for rare numbers above zero: their weights, and for the parent cell, values and newest input."""
    size = 2 ** round(math.log2(max(4, LAST * min(1, 4 * math.comb(10, c) / 2**10) ** .5))); V, v = calc.leading(10, 10, c, calc.spread(size, 10, 1000 + c + 100 * turn)); U = np.delete(V, r, 1); c0 = c - (r < c); s = cell(U, c0, B) if B else places.kind(U); return U, T(v * math.comb(10, c) / 2**10 / 10), I(s), T(lines(U, c0, B, s)) if B else None, T(V[:, r])
def turned(R, A):
    for c in range(A.shape[1]): A[:, c] = R @ A[:, c]
    return A
def fine(w, full, B, shift=0, part=1.2e8):
    """Lines of the kept orders after nine inputs, (orders, number above zero, cells, 16, 9)."""
    a, R = w[:16], w[16:272].reshape(16, 16); A = th.stack([th.relu(a * s)[None, :, None] * s / float(frame(1, c, B)[0, 0, 0]) for c, s in ((0, -1.), (1, 1.))], 1)[:, :, None]; steps, _ = orders(full, shift)
    for n in range(2, 10):
        par, r = steps[n]; m = cells(n, B); new = th.zeros(len(par), n + 1, m, 16, n, device=D); RA = turned(R, A)
        for c in range(n + 1):
            back = table(n, c, B)[1]
            for k in range(n):
                s, f0, x = into(n, c, k, B); i = np.flatnonzero(r == k)
                for j in np.array_split(i, math.ceil(len(i) * len(x) * 16 * (n + 2) / part) or 1): new[I(j), c] = th.relu(th.einsum("opiq,pq->oip", RA[I(par[j]), c - (k < c)][:, s], f0) + a[:, None] * x).view(len(j), 16, m, N).transpose(1, 2) @ back
        A = new; del new, RA
    return A
def share(w, full, curve, shift=0):
    """P(right) for every kept order, at the points of the last step. curve(orders, c, r, points) gives R h before the last input. Sets of points take turns over the orders."""
    a, O = w[:16], w[272:].reshape(10, 16); orders_ = I(orders(full, shift)[1]); out = th.zeros(len(orders_), device=D)
    for turn in range(places.SETS):
        mine = slice(turn, None, places.SETS); P = orders_[mine]
        for c in range(11):
            for r in range(10): U, v, s, f0, x = final(c, r, curve.B, turn + places.SETS * shift); second = P[:, 0] if r == 0 else 0 * P[:, 0] + 9 if r == 1 else P[:, 1]; out[mine] += ((O @ th.relu(curve(mine, c, r, U, s, f0) + a[:, None] * x)).argmax(1) == second[:, None]).float() @ v
    return out
def by_lines(w, full, B, shift=0):
    RA = turned(w[16:272].reshape(16, 16), fine(w, full, B, shift))
    def curve(mine, c, r, U, s, f0): return th.einsum("opiq,pq->oip", RA[mine, c - (r < c)][:, s], f0)
    curve.B = B; return share(w, full, curve, shift)
@lru_cache(None)
def group(full, shift, K):
    """For every kept order its group of K places, and where the terms of every rank are in that group's curve."""
    P = orders(full, shift)[1]; slot = (-P[:, K:]).argsort(1).argsort(1); known = 10 + 3 * (K - 3); return I(L.find(9, K, P[:, :K])), I(np.concatenate([np.tile(np.arange(known), (len(P), 1))] + [known + 3 * slot[:, [q]] + np.arange(3) for q in range(9 - K)], 1))
def by_places(w, full, A, K, shift=0):
    """The same share with the curves A of places.py."""
    g, column = group(full, shift, K); RA = (w[16:272].reshape(16, 16) @ A).view(places.KINDS, -1, 16, A.shape[-1])[:, g].gather(3, column[None, :, None].expand(places.KINDS, -1, 16, -1))
    def curve(mine, c, r, U, s, _): f = T(places.functions(9, U[:, :K], [U[:, q] for q in range(K, 9)], s.cpu().numpy())); return th.einsum("poiq,pq->oip", RA[:, mine][s], f)
    curve.B = None; return share(w, full, curve, shift)
MAIN, DEEP, THIRD = (8, 8, 1), (8, 8, 6), (8, 8, 3, 1)
@th.no_grad()
def reading(w, salt=0):
    """Accuracy of one network: four places over all groups, the step to small cells on 5,040 orders, and on 720 one more step for depth and one for the third ratio. Every salt has points and orders of its own, so that the mean over several errs less."""
    A = places.curves(w[None], 4, salt); steps = by_lines(w, 7, MAIN, salt) - by_places(w, 7, A[0], 4, salt); more = by_lines(w, 6, DEEP, salt) + by_lines(w, 6, THIRD, salt) - 2 * by_lines(w, 6, MAIN, salt); return places.read(w[None], A, 4, salt)[0].item() + steps.mean().item() + more.mean().item()
