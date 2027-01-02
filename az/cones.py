"""Deduce second-argmax accuracy by propagating distributions over order cones.

The ordered inputs are e @ V for positive spacings e. Under independent exponentials,
u = e/sum(e) is uniform on a simplex. Only u matters. Use a quadratic weight for normal inputs.
A full group of 720 orders also resolves the order of the nine spacings behind the leader gap.
The discrete order sum and the continuous law are both approximate. No input points or random numbers.
"""

import ctypes
from functools import cache, lru_cache
from itertools import islice, permutations
from math import comb, lcm

import numpy as np
import torch as th
from scipy.integrate import cumulative_simpson, simpson
from scipy.special import ndtr

from az import native, reading

# The two leading gaps open together. In exponential units let G be the smaller gap, S the sum of the other nine spacings.
# Each law holds the input coefficients and the angular integral above each cut on G/S.
LAW = np.dtype(
    [
        ("v", "d", (10, 6)),
        ("angular", "d", (2, 6, 6)),
        ("radial", "d", (3, 3)),
        ("mass", "d", 3),
        ("cut", "d", 3),
        ("scale", "d", 3),
        ("shift", "d", (2, 2)),
    ]
)


def ranges(data, edges):
    """P(G > t S) = (1+t)^-9. Match each interval's conditional mean of G/S when projecting switches."""
    p = 1 - np.array([0, *edges, 1])
    cut = p[:-1] ** (-1 / 9) - 1
    moment = 9 * p ** (8 / 9) - 8 * p
    data["cut"][..., : len(cut)] = cut
    data["scale"][..., : len(cut)] = np.diff(moment) / np.diff(p) - 8 * cut
    return cut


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


def tails():
    """Permute seven remaining ranks, covering all pairs before changing the other five."""
    for tail in permutations(range(2, 7)):
        for stride in range(1, 7):
            for offset in range(7):
                yield (stride * np.array([0, 1, *tail]) - offset) % 7


def places(n):
    group = orbits()[0]
    out = []
    for tail in tails():
        out.append(np.r_[0, 1, 2, 3 + tail][group[:n]])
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
    cuts = ranges(data, [1 / 4])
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
        for j, cut in enumerate(cuts):
            data["angular"][i, j], data["mass"][i, j] = tilt(W, group, cut)
        data["mass"][i, 0] = 1
        if i >= 4 and i != 5:
            # Which tied rank arrived first fixes the shifts in the other two columns.
            for first in range(2):
                r = 1 + first if k else 2 - first
                data["shift"][i, first, 0] = r * U[1, 0] / U[0, 1]
                if k:
                    data["shift"][i, first, 1] = (2 - r) * U[1, 0] / U[2, 2]
    return ends, data


def compress(U):
    """Two gamma sums for nine ordered exponential spacings. Keep their mean and as much variance as fits in the order."""
    mu = U.mean(1)
    z = U - mu[:, None]

    def norm2(x):
        return (x * x).sum(-1)

    r = np.arange(1, 9)
    odds = r / (9 - r)
    # Split where the group means explain most variance. Then choose multiplicities to recover the total variance.
    v = z.cumsum(1)[:, :8] / r[:, None]
    i = np.arange(len(U))
    v = v[i, (norm2(v) * odds).argmax(1)]

    def gaps(x):
        return -np.c_[np.diff(np.maximum(x, 0), axis=1, append=0), np.diff(np.minimum(x, 0), axis=1, prepend=0)]

    # The first mean can move to mu+v. Limit the opposite movement by the first vanishing spacing.
    g = gaps(mu)
    rate = np.divide(gaps(mu + v) - g, g, out=np.zeros_like(g), where=g > 0).max(1)
    bound = 1 / np.maximum(1, rate[:, None] * odds)
    goal = norm2(z).mean(1) / norm2(v)
    energy = np.minimum(goal[:, None], odds * bound**2)
    j = energy.argmax(1)
    delta = v * np.sqrt(energy[i, j] / odds[j])[:, None]
    return mu + delta, mu - odds[j, None] * delta, r[j]


def subdivide(kind, order):
    """Within each order also separate the orders of the nine background spacings."""
    V = chambers()[1][kind]
    # Ordered exponentials have exponential spacings with means 1/j.
    U = np.cumsum(V[np.arange(len(V))[:, None], order + 1], axis=1) / np.arange(1, 10)[None, :, None]
    volume = np.ones(len(U))
    for _ in range(12):
        gram = U @ U.swapaxes(1, 2)
        s = (gram.sum(-1) + gram.diagonal(axis1=1, axis2=2)) ** -0.5
        U *= s[..., None]
        volume *= s.prod(-1)
    # Equal contributions to mean squared radius. Integrate (C + 2 B t + A t²)^-5 along the gap.
    D = V[:, 0]
    A, B, C = (D * D).sum(1), (U.mean(1) * D).sum(1), 0.1
    det = A * C - B * B
    I = np.arccos(B / np.sqrt(A * C)) / np.sqrt(det)
    for j in range(2, 6):
        I = ((2 * j - 3) * A * I - B * C ** (1 - j)) / (2 * (j - 1) * det)
    data = np.zeros(len(V), LAW)
    rays = data["v"]
    rays[:, :, 1], rays[:, :, 2], r = compress(U)
    ends = np.zeros((len(U), 6), np.int32)
    ends[:, 0], ends[:, 1], ends[:, 2] = 1, 1 + r, 10
    # Match density and slope at zero and total mass. For u = G/(G+S) the weight is 1 + K (10u - 55u²).
    scale = 9 * I * C**5
    rays[:, :, 0] = D * scale[:, None]
    K = 1 - B * scale / C
    for j, cut in enumerate(ranges(data, [1 / 8, 1 / 2])):
        s = 1 / (1 + cut)
        u = cut * s
        data["radial"][:, j] = np.c_[1 + K * u * (10 - 55 * u), K * (1 - 11 * u) * s, -K * s * s] * s**9
    data["mass"] = data["radial"].sum(-1)
    return ends, data, volume * I


def finer(count):
    """One full set of rotations for every sign count and gap. Within each rotation translate all nine background ranks."""
    p = chambers()[0]
    types = np.r_[4:22:2, 5:22:2]
    counts = 1 + np.bincount(split(p[types], count - len(types)), minlength=len(types))
    kind = np.repeat(types, 10 * counts)
    ranks = places(count).reshape(-1, 10)
    group = maps()[-72:, :9]
    block, slot = divmod(np.arange(len(kind)), 720)
    orbit, turn = divmod(slot, 10)
    affine = 9 * (orbit % 8) + (orbit // 8 + turn) % 9
    # Change the assignment at every new triple cover. Reuse laws shared by several orders.
    tail = np.array([np.r_[0, 1, 2 + t] for t in islice(tails(), int(block[-1]) + 1)])
    key, which = np.unique(np.c_[kind, block, affine], axis=0, return_inverse=True)
    label, b, f = key.T
    order = group[b[:, None] % 72, tail[b[:, None], group[f]]]
    ends, data, volume = subdivide(label, order)
    vol = volume[which]
    weight = p[kind] * vol / np.bincount(kind, vol)[kind]
    # Give each unordered pair its exact 1/45 share for this gap, half for each ordering.
    pos = ranks.argsort(1)
    k = kind % 2
    j = np.arange(len(k))
    a, b = pos[j, k], pos[j, k + 1]
    pair = 100 * k + 10 * np.minimum(a, b) + np.maximum(a, b)
    weight *= p[4:].reshape(-1, 2).sum(0)[k] / (90 * np.bincount(pair, weight)[pair])
    return ends, data, (kind, ranks, weight, True, 22 + which)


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
        weight = p[4:].sum() * use.mean() / (len(orders) * (1 + pair))
        yield i, orders, weight, bool(pair), i


@lru_cache(3)
def paths(units, refine):
    """Sort by common prefix. Give the kernel the first step that changes and the one that introduces the gap."""
    ends, data = laws()
    # As the budget grows from 360 to 720 paired orders, add swaps to the same 720 orders.
    count = units if refine or units < 36 else 72
    if refine:
        e, d, batch = finer(units)
        ends, data = np.r_[ends, e], np.r_[data, d]
        batches_here = [batch]
    else:
        batches_here = list(batches(count, 2 * units - count))
    rare = places(max(1, round(np.sqrt(count)))).reshape(-1, 10)
    for i in (0, 2):
        batches_here.append((i, rare, chambers()[0][i] / len(rare), False, i))
    rows, weights = [], []
    for kind, ranks, weight, pair, index in batches_here:
        ids, kinds, w = (np.broadcast_to(t, len(ranks)) for t in (index, kind, weight))
        pos = ranks.argsort(1)
        j = np.arange(len(pos))
        k = kinds % 2
        stop = np.maximum(pos[j, k], pos[j, k + 1])
        if refine:
            stop = np.where(k, pos[:, :3].min(1), pos[:, :2].min(1))
        else:
            stop = np.where(kinds == 5, pos[:, :2].min(1), stop)
        stop = np.where(kinds < 4, 10, stop)
        row = np.c_[ids, kinds, ranks, stop, pair & (kinds != 5), pos[:, 1]]
        rows.append(row)
        weights.append(w)
        # At two positives swapping second and third also changes sign. Give the swap its own prefix.
        special = (kinds == 5) & pair
        if special.any():
            other = row[special].copy()
            v = np.r_[0, 2, 1, 3:10]
            other[:, 2:12] = v[ranks[special]]
            other[:, 12] = pos[special, :3].min(1) if refine else pos[special][:, [0, 2]].min(1)
            other[:, 14] = pos[special, 2]
            rows.append(other)
            weights.append(w[special])
    a = np.concatenate(rows)
    order = np.lexsort(a[:, :12].T[::-1])
    a = a[order]
    shared = np.zeros(len(a), int)
    shared[1:] = ((a[1:, :12] == a[:-1, :12]).cumprod(1).sum(1) - 2).clip(min=0)
    shared[1:] = np.minimum(shared[1:], np.minimum(a[1:, 12], a[:-1, 12]))
    paths = np.ascontiguousarray(np.c_[a, shared], np.int32)
    return ends, data, paths, np.concatenate(weights)[order]


def accuracy(W, n=1024, salt=0):
    """Accuracy from (networks, 432) weights. Every 512 units of n buys nine ten-order orbits. Salt has no effect."""
    if n < 1 or int(n) != n:
        raise ValueError("expected a positive integer size")
    units = max(1, round(n * 9 / 512))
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
        ends, data, a, w = paths(max(72, units) if refine else units, refine)
        q, risk = np.empty((2, len(batch)))
        work = run(len(batch), batch, ends, data.view(float), len(a), a, w, q, risk, check, int(refine))
        reading.WORK.add_(work)
        return q, risk

    # Once we can cover all triples, subdivide every network and skip the sensitivity check.
    q, risk = evaluate(x, units >= 72)
    if (take := risk > 0).any():
        q[take] = evaluate(x[take], True)[0]
    return th.as_tensor(q, device=W.device)


accuracy.deterministic = True
