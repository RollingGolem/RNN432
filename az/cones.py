"""Deduce second-argmax accuracy by propagating distributions over order cones.

X = e @ V in decreasing order, with positive spacings e. A reference law of independent exponentials makes
u = e/sum(e) uniform on a simplex. Only u matters. density() corrects its law for normal inputs.
The discrete order sum and the continuous law are both approximate. No input points or random numbers.
"""

import ctypes
from functools import cache, lru_cache
from itertools import permutations
from math import comb, lcm

import numpy as np
import torch as th
from scipy.integrate import cumulative_simpson, simpson
from scipy.special import ndtr

from az import native, reading

# G is the shortest leading spacing in exponential units, S the sum of the other nine.
# Under the reference law P(G > t S) = (1+t)^-9. Split off the first quartile.
FAR = 3 / 4
CUT = FAR ** (-1 / 9) - 1
# Match the near part's E[G/S]. Above CUT the change of coordinates is exact.
SCALES = ((1 - FAR * (1 + 9 * CUT)) / (1 - FAR), 1 + CUT)
LAW = np.dtype(
    [("v", "d", (10, 6)), ("whole", "d", (6, 6)), ("tail", "d", (6, 6)), ("cut", "d"), ("scale", "d", 2), ("mass", "d"), ("shift", "d", (2, 2))]
)


@cache
def chambers():
    """Mass and ten generators per order, by number of positives and which of the two leading gaps is smaller."""
    x = np.linspace(0, 10, 2049)

    def h(t):
        return np.sqrt(2 / np.pi) * np.exp(-0.5 * t * t)

    def integral(z):
        return simpson(z, x=x, axis=0)

    f, tail = h(x), 2 * ndtr(-x)
    F = 1 - tail
    # g[n][:,r] integrates C(n,r) (F(x)-F(y))^r F(y)^(n-r) dy from zero to x.
    # Dividing by F(x)^n gives the mean r-th spacing below x of n half normals less than x.
    g = [x[:, None]]
    for n in range(1, 11):
        slope = np.c_[F**n, n * f[:, None] * g[-1]]
        g.append(cumulative_simpson(slope, x=x, axis=0, initial=0))
    # Index 2c+k. k=0 opens first–second, k=1 second–third. With fewer than two positives use just k=0.
    p, V = np.zeros(22), np.zeros((22, 10, 10))
    a = x / np.sqrt(5)
    for c in range(11):
        weights = comb(10, c) / 1024
        A = np.tril(np.ones((10, 10)))
        A[c:] = -np.triu(np.ones((10, 10)))[c:]
        A[c:] *= g[10 - c][-1, 1:][::-1, None]
        if c < 2:
            A[:c] *= g[c][-1, 1:, None]
            p[2 * c], V[2 * c] = weights, A
            continue
        # P(M-S < S-T), T = max(third, 0), integrating out M and S.
        prob = c * (c - 1) * integral(F ** (c - 2) * h(a) * 2 * ndtr(-3 * a) / np.sqrt(5))
        for k, share in enumerate((prob, 1 - prob)):
            i, n = 2 * c + k, c - 2 - k
            p[i], V[i] = weights * share, A
            # On the face where that gap vanishes, density of the gap at zero and means of the other spacings.
            if n < 0:
                rate, means = 2 * f[0], np.array([f[0]])
            else:
                dens = c * (c - 1) * f * f * ((c - 2) * tail if k else 1)
                rate = integral(dens * F**n)
                means = integral(dens[:, None] * g[n]) / rate
                if k:
                    excess = c * (c - 1) * (c - 2) * integral(f * f * F**n * (f - x * tail)) / rate
                    means = np.r_[excess, means]
            V[i, 0] = (A[0] + A[1]) * (share / rate)
            V[i, 1] = A[1 - k]
            V[i, 1:c] *= means[:, None]
    return p, V


def density(V):
    """Approximate Q(u)^-5 by u' W u, Q = u' G u. Match the identities obtained by integrating
    div(Q^-4 (diag(u)-uu') grad(u_i u_j)) over the simplex. The boundary flux vanishes.
    Each monomial u_i u_j adds two phases to the Dirichlet law. Replace one redundant equation by unit mass.
    """
    G = V @ V.T
    i, j = np.triu_indices(10)
    a = 1 + np.eye(10)[i] + np.eye(10)[j]
    b = a @ G + G.diagonal()
    q = (b * a).sum(1, keepdims=True)
    first = a * (q + 2 * b)
    both = a[:, i] * (a[:, j] + (i == j))
    plus = b[:, i] + b[:, j] + G[i, j]
    mat = first[:, i] + first[:, j] + 2 * (i == j) * first[:, i] - both * (6 * (q + 2 * plus) / 15 + 8 * (plus + G[i, j]))
    mat[:, -1] = 1
    W = np.zeros((10, 10))
    W[i, j] = W[j, i] = 55 * np.linalg.solve(mat.T, np.eye(len(i))[-1])
    return W


@cache
def maps():
    """The 720 maps of PGL(2,9) take each ordered triple of ranks to every ordered triple of places once."""
    x = np.arange(10)
    i, j = x[:9, None], x[None, :9]
    # a+bi in the field of nine elements, i² = -1. Position 9 is infinity.
    add = (i % 3 + j % 3) % 3 + 3 * ((i // 3 + j // 3) % 3)
    mul = (i % 3 * (j % 3) - i // 3 * (j // 3)) % 3 + 3 * ((i % 3 * (j // 3) + i // 3 * (j % 3)) % 3)
    inv = np.r_[9, (mul[1:] == 1).argmax(1), 0]

    def affine(a, b, v):
        return np.where(v == 9, 9, add[mul[a, v % 9], b])

    return np.stack([affine(a, b, x if c == 9 else inv[affine(1, c, x)]) for c in range(10) for a in range(1, 9) for b in range(9)])


@cache
def orbits():
    group = maps().argsort(1)
    x = np.arange(10)
    # Even a sum over ten rotations integrates every one-rank marginal.
    for row in group:
        cycle = [0]
        while row[cycle[-1]] not in cycle:
            cycle.append(row[cycle[-1]])
        if len(cycle) == 10:
            break
    turns = np.array([np.roll(cycle, -k)[np.argsort(cycle)] for k in x])
    base = group[group[:, 0] == 0]
    # Minimize the squared imbalance in cyclic distances of rank pairs, weighted by inverse ranks.
    u = np.argsort(cycle)[base.argsort(1)]
    a, b = np.triu_indices(10, 1)
    dist = (u[:, a] - u[:, b]) % 10
    weight = lcm(*range(1, 11)) // (1 + x)
    H = (dist[:, None] == dist[None, :]) @ (weight[a] * weight[b])
    order, cost = [], np.zeros(len(base), np.int64)
    for _ in base:
        j = cost.argmin()
        order.append(j)
        cost += H[j]
        cost[j] = 10**14
    return base[order][:, turns], u[order], dist[order], weight[a] * weight[b]


def places(n):
    """Complete groups vary the remaining seven ranks. Exhaust the affine permutations of seven before varying the other five."""
    group = orbits()[0]
    out = []
    for tail in permutations(range(2, 7)):
        for stride in range(1, 7):
            for offset in range(7):
                order = np.r_[0, 1, 2, 3 + (stride * np.array([0, 1, *tail]) - offset) % 7]
                out.append(order[group[:n]])
                n -= len(out[-1])
                if not n:
                    return np.concatenate(out)
    raise ValueError("all orders exhausted")


def split(groups, n):
    # Nearest integer cumulative counts.
    edges = np.floor(n * groups.cumsum() / groups.sum() + 0.5).astype(int)
    return np.repeat(np.arange(len(groups)), np.diff(edges, prepend=0))


def classes(n):
    p = chambers()[0][4:].reshape(9, 2)
    k = split(p.sum(0), n)
    z = np.empty_like(k)
    for gap in (0, 1):
        keep = k == gap
        z[keep] = 4 + gap + 2 * split(p[:, gap], keep.sum())
    return z


def exchange(labels):
    """When we cover less than a group, balance pairs counting both orders of the leaders that can trade places."""
    group, u, dist, w = orbits()
    a, b = np.triu_indices(10, 1)
    basis = np.eye(10, dtype=np.int64)
    phi = []
    for k in (0, 1):
        v = u.copy()
        v[:, [k, k + 1]] = u[:, [k + 1, k]]
        phi.append(basis[dist] + basis[(v[:, a] - v[:, b]) % 10])
    cost, used = np.zeros((45, 10), np.int64), np.zeros(72, bool)
    out = []
    for label in labels:
        H = phi[label % 2]
        d = (H * (H + 2 * cost)).sum(2) @ w
        j = np.where(used, 2**60, d).argmin()
        used[j] = True
        out.append(group[j])
        cost += H[j]
    return np.stack(out)


def tilt(W, group, x):
    """Weights of the full cone or of its tail. Group rows whose exponential coefficients are identical."""
    H = np.eye(10) / (1 + x)
    H[0] += x / (1 + x)
    D = H.T @ W @ H
    a, b = np.triu_indices(10)
    B = np.zeros((6, 6))
    np.add.at(B, (group[b], group[a]), D[a, b] / (55 * (1 + x) ** 9))
    mass = B.sum()
    # Adding a phase chosen in proportion to multiplicity preserves the Dirichlet law. Eliminate the diagonal.
    m = np.bincount(group, minlength=6)
    t = B.diagonal() / (1 + m)
    B -= np.tril(np.outer(t, m) + np.outer(m, t), -1)
    np.fill_diagonal(B, 11 * t)
    return B, mass


@cache
def laws():
    p, V = chambers()
    data = np.zeros(22, LAW)
    ends = np.zeros((22, 6), np.int32)
    for i in np.nonzero(p)[0]:
        c, k = divmod(i, 2)
        # Retain each leading gap and the lowest spacing, condition the others on their sums within each sign.
        stop = np.unique([1, 2, 3, np.clip(c, 3, 9), 9, 10])
        group = np.searchsorted(stop, np.arange(1, 11))
        ends[i, : len(stop)] = stop
        U = data["v"][i]
        for j in range(len(stop)):
            U[:, j] = V[i, group == j].mean(0)
        W = density(V[i])
        data["whole"][i], _ = tilt(W, group, 0)
        data["tail"][i], data["mass"][i] = tilt(W, group, CUT)
        data["cut"][i], data["scale"][i] = CUT, SCALES
        if i >= 4 and i != 5:
            # Which tied rank arrived first fixes the shifts in the other two columns.
            for first in range(2):
                r = 1 + first if k else 2 - first
                data["shift"][i, first, 0] = r * U[1, 0] / U[0, 1]
                if k:
                    data["shift"][i, first, 1] = (2 - r) * U[1, 0] / U[2, 2]
    return ends, data


@cache
def subdivide():
    """Order the other nine exponential spacings. The 72 affine permutations put each pair at every pair of ranks."""
    _, V = chambers()
    order = maps()[-72:, :9]
    # The ordered exponentials are cumulative sums of exponential spacings of means 1/j.
    U = np.cumsum(V[4:, 1:][:, order], axis=2) / np.arange(1, 10)[None, None, :, None]
    volume = np.ones(U.shape[:2])
    # Rescale the rays to equal contributions to mean squared radius. Their product scales the volume.
    for _ in range(16):
        gram = U @ U.swapaxes(-1, -2)
        s = (gram.sum(-1) + gram.diagonal(axis1=-2, axis2=-1)) ** -0.5
        U *= s[..., None]
        volume *= s.prod(-1)
    # Use the mean quadratic along the gap. Integrate (C + 2 B t + A t²)^-5 from zero to infinity by parts.
    D = V[4:, 0]
    A, B, C = (D * D).sum(1)[:, None], (U.mean(2) * D[:, None]).sum(-1), 0.1
    det = A * C - B * B
    I = np.arccos(B / np.sqrt(A * C)) / np.sqrt(det)
    for j in range(2, 6):
        I = ((2 * j - 3) * A * I - B * C ** (1 - j)) / (2 * (j - 1) * det)
    # Normalize mass, then match the density at zero. Sum the new spacings in blocks between successive squares.
    volume *= I
    data = np.zeros(volume.shape, LAW)
    X = data["v"]
    X[:, :, :, 0] = D[:, None] * (9 * I * C**5)[..., None]
    for i in range(1, 4):
        X[:, :, :, i] = U[:, :, (i - 1) ** 2 : i * i].mean(2)
    data["cut"][:], data["scale"][:], data["mass"][:] = CUT, SCALES, FAR
    ends = np.broadcast_to([1, 2, 5, 10, 0, 0], (volume.size, 6)).astype(np.int32).copy()
    ends0, data0 = laws()
    return np.r_[ends0, ends], np.concatenate([data0, data.ravel()]), volume / volume.sum(1, keepdims=True)


def batches(count, paired):
    """Allocate the discrete sign and gap masses to ten-order orbits. Keep the rare cases with fewer than two positives separate."""
    p = chambers()[0]
    labels = classes(count)
    groups = exchange(labels) if count < 72 else places(count)
    # Preserve the total mass of each orbit when adding its swap.
    kinds = 2 * labels + (np.arange(count) < paired)
    for code in np.unique(kinds):
        i, pair = divmod(code, 2)
        use = kinds == code
        orders = groups[use].reshape(-1, 10)
        # At two positives the second gap goes to zero. Swapping ranks 2 and 3 changes sign.
        swap = pair and i != 5
        if pair and i == 5:
            t = np.arange(10)
            t[[1, 2]] = [2, 1]
            orders = np.vstack([orders, t[orders]])
        weight = p[4:].sum() * use.mean() / (len(orders) * (1 + swap))
        yield i, orders, weight, swap
    few = places(max(1, round(np.sqrt(count)))).reshape(-1, 10)
    for i in (0, 2):
        yield i, few, p[i] / len(few), False


def finer(count):
    p = chambers()[0]
    _, _, volume = subdivide()
    # Each kind gets at least one complete set of 72 orders of the background spacings.
    counts = 1 + np.diff(np.r_[0, np.rint(p[4:].cumsum() / p[4:].sum() * (count * 10 / 72)).astype(int)])
    order = places((72 * counts.sum() + 9) // 10).reshape(-1, 10)
    j = 0
    for i, m in enumerate(counts):
        prim = order[j : j + 72 * m]
        j += len(prim)
        swap = np.arange(10)
        k = i % 2
        swap[k], swap[k + 1] = k + 1, k
        ranks = np.vstack([prim, swap[prim]])
        ids = 22 + 72 * i + np.arange(len(ranks)) % 72
        yield ids, ranks, np.tile(volume[i] * p[i + 4] / (2 * m), 2 * m), False
    for i in (0, 2):
        yield i, order[:90], p[i] / 90, False


@lru_cache(8)
def paths(n, refine=False):
    """Sort by common prefix. Give the kernel the first step that changes and the one that introduces the gap."""
    if n < 1 or int(n) != n:
        raise ValueError("expected a positive integer size")
    units = max(1, round(n * 9 / 512))
    # Between one and two full triple covers, add swapped orders to the same set of orbits.
    count = 72 if 36 <= units < 72 else units
    paired = 2 * units - count
    rows, weights = [], []
    for i, ranks, weight, pair in finer(count) if refine else batches(count, paired):
        pos = ranks.argsort(1)
        if np.ndim(i) or i == 5:
            stop = pos[:, :2].min(1)
        elif i < 4:
            stop = np.full(len(pos), 10)
        else:
            k = i % 2
            stop = pos[:, k : k + 2].max(1)
        ids = np.broadcast_to(i, len(pos))
        rows.append(np.c_[ids, ranks, stop, np.full(len(pos), int(pair)), pos[:, 1]])
        weights.append(np.broadcast_to(weight, len(pos)))
    a = np.concatenate(rows)
    order = np.lexsort(a[:, :11].T[::-1])
    a = a[order]
    shared = np.zeros(len(a), int)
    shared[1:] = ((a[1:, :11] == a[:-1, :11]).cumprod(1).sum(1) - 1).clip(min=0)
    shared[1:] = np.minimum(shared[1:], np.minimum(a[1:, 11], a[:-1, 11]))
    return np.ascontiguousarray(np.c_[a, shared], np.int32), np.concatenate(weights)[order]


def accuracy(W, n=2048, salt=0):
    """Accuracy from the weights (networks, 432). Larger n includes more orders. Salt has no effect."""
    x = np.ascontiguousarray(W.detach().cpu().numpy(), np.float64).reshape(-1, 432)
    if not len(x):
        return th.empty(0, dtype=th.float64, device=W.device)
    run = native.kernel(
        __file__,
        "solve",
        (native.INT, native.F64, native.I32, native.F64, native.INT, native.I32, native.F64, native.F64, native.F64, native.I32, native.INT),
        "-fopenmp",
        "-march=native",
        result=ctypes.c_int64,
    )

    check = np.ascontiguousarray(orbits()[0][:2].reshape(20, 10), np.int32)

    def evaluate(batch, refine):
        a, w = paths(n, refine)
        ends, data = subdivide()[:2] if refine else laws()
        q, risk = np.empty((2, len(batch)))
        work = run(len(batch), batch, ends, data.view(float), len(a), a, w, q, risk, check, int(refine))
        reading.WORK.add_(work)
        return q, risk

    q, risk = evaluate(x, False)
    if (take := risk > 0).any():
        q[take] = evaluate(x[take], True)[0]
    return th.as_tensor(q, device=W.device)


accuracy.deterministic = True
