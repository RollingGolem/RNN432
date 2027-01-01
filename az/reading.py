"""Accuracy of a second-argmax network from its weights alone, in 0.08 s on a GPU. No input is run, nothing is fitted to a truth.

The calculation of the study pure-note (runs/49bd54fe54eb23f4, places.py and orders.py), within 2e-5 of its readings. What it means is in
research/angles/note.md. Inputs are grouped, by the places of the K largest (curves) or by their whole arrival order (by_lines). In a group the units
are curves in the input values, and every step starts from the curves of the groups. Everything about inputs is the same for all networks and laid out
once, as tables of points. Two kernels (reading.cu) carry networks through them, one for an input and one for the last. A new variant of the
calculation needs new tables, rarely a new kernel.

Curves are kept multiplied by the recurrent weights, as [group][term][unit]. python -m az.reading repeats registered readings.
"""
import itertools
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch as th
import cupy as cp  # after torch, which loads the CUDA libraries CuPy needs
from scipy.stats import qmc

D, F64 = "cuda", dict(dtype=th.float64, device="cuda")
SETS = 8  # sets of points take turns over the groups of the last step, so that their errors average out
pointer = lambda t: np.uint64(t.data_ptr())
weights = lambda W: W.detach().float().reshape(-1, 432).contiguous()
long = lambda x: th.as_tensor(np.ascontiguousarray(x), device=D)
kept = lru_cache(128)  # for what differs by salt, a few MB each on the GPU
WORK = [0]  # multiply-adds of the kernels so far


def counted(f, *a):
    """What f gives, and its work in forward passes of the network, 2,880 multiply-adds each. Torch's counters do not see the kernels.

    Each product counts, on both sides of a derivative. The tables are the same for all networks and do not."""
    before = WORK[0]
    out = f(*a)
    return out, (WORK[0] - before) / 2880


@lru_cache(None)
def kernel(name):
    return cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text(), options=("-std=c++17",), name_expressions=[name]).get_function(name)


# ---- Points that stand for the inputs

_sobol = lru_cache(None)(lambda d: qmc.Sobol(d, scramble=False)._sv.astype(np.int64))  # direction numbers


def spreads(n, d, seeds):
    """Scrambled Sobol points, a set of n rounded up to a power of two for every seed. The numbers of scipy's qmc.Sobol(d, rng=seed)."""
    m, bit = math.ceil(math.log2(n)), np.arange(29, -1, -1)

    def draw(seed):
        g = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))  # as scipy does
        return g.integers(2, size=(d, 30), dtype=np.uint32), g.integers(2, size=(d, 30, 30), dtype=np.uint32)[:, :, :m]

    flip, mix = (np.stack(x) for x in zip(*map(draw, seeds)))
    step = (np.tril(mix, -1) + np.eye(30, m)).astype("f") @ (_sobol(d)[:, None, :m] >> bit[:m, None] & 1).astype("f")
    step = ((step.astype(int) & 1).transpose(0, 1, 3, 2) @ (1 << bit)).astype(np.int32)
    step[..., 1:] ^= step[..., :-1]  # what the next half of the points adds to the points so far
    x = (flip @ (1 << bit[::-1])).astype(np.int32)[:, None]
    for b in range(min(m, 12)):
        x = np.concatenate([x, x ^ step[:, None, :, b]], 1)
    x = long(x)
    for b in range(12, m):
        x = th.cat([x, x ^ long(step[:, None, :, b])], 1)
    return (x.double() / 2**30).clamp(1e-9, 1 - 1e-9)


@lru_cache(None)
def _smallest(n, k):
    E = np.linspace(0, 20, 200001)
    p = np.exp(-E) / 2
    c = np.cumsum(p**k * (1 - p) ** (n - k))
    return th.as_tensor(c / c[-1], device=D), th.as_tensor(E, device=D)


def leading(n, k, c, U, ties=False):
    """The k largest of n normals in falling order, given that exactly c of them are above zero, and weights that sum to one in each set.

    U holds uniform numbers (..., points, columns). ties crowds points where the first three nearly tie."""
    w, up, down, col = th.ones_like(U[..., 0]), [], [], iter(U.unbind(-1))

    def gap(fine):
        nonlocal w
        u = next(col)
        if ties and fine:
            w = w * 2 * u
            u = u * u
        return -th.log1p(-u)

    if c == k < n:
        at, E = _smallest(n, k)
        u = next(col).contiguous()
        i = th.searchsorted(at, u, right=True).clamp(1, len(at) - 1)
        up.append(E[i - 1] + (u - at[i - 1]) / (at[i] - at[i - 1]) * (E[i] - E[i - 1]))
    for i in range(c - len(up), 0, -1):
        up.append((up[-1] if up else 0) + gap(i < 3) / i)
    for i in range(k - c):
        down.append((down[-1] if down else 0) + gap(c + i in (1, 2)) / (n - c - i))
    size = lambda e: -th.special.ndtri(th.exp(-e) / 2)
    return th.stack([size(e) for e in reversed(up)] + [-size(e) for e in down], -1), w / w.sum(-1, keepdim=True)


def orthonormal(Q, s, kinds):
    """For every kind s of point a map from the columns of Q to orthonormal ones, zero where they are dependent."""
    n = Q.shape[-1]
    G = Q.new_zeros(kinds, n * n).index_add_(0, s, (Q[:, :, None] * Q[:, None]).flatten(1)).view(kinds, n, n) / th.bincount(s, minlength=kinds).clamp(min=1)[:, None, None]
    d = G.diagonal(dim1=1, dim2=2).sqrt().clamp(min=1e-12)
    e, U = th.linalg.eigh(G / (d[:, :, None] * d[:, None]))
    return U * th.where(e > 1e-6, e.clamp(min=1e-6) ** -0.5, 0)[:, None] / d[:, :, None]


def table(f0, x, more, s, d, first):
    """Points as the kernels read them, sorted by first, then by group after d and group before s."""
    i = (first << 48 | d << 24 | s).argsort(stable=True)
    f = th.cat([th.cat([f0, x[:, None], more], 1)[i].float(), th.stack([s, d], 1)[i].int().view(th.float32)], 1)
    return th.nn.functional.pad(f, (0, -f.shape[1] % 4)).contiguous()


def run(name, work, grid, threads, *arrays):
    """Launch a kernel that does so many multiply-adds. Tensors go in as pointers, numbers as they are."""
    WORK[0] += work
    kernel(name)(grid, (threads,), tuple(pointer(x) if isinstance(x, th.Tensor) else x for x in arrays))


class Step(NamedTuple):
    """One more input for all groups, laid out for the kernels."""
    ways: th.Tensor  # group after and group before, at the last input the group before and the right answer if that input ranks first, second or lower
    items: th.Tensor  # first way, first point and number of points of every block
    points: th.Tensor
    before: int  # terms of a curve before and after
    after: int
    groups: int  # groups after
    lanes: int  # ways a lane works on, a block has two halves
    add: bool  # whether several ways lead to a group
    pairs: int  # points in all ways
    runs: int  # curves that blocks hand over


def step(ways, items, points, before, after=1, groups=0, lanes=0, add=False, unit=64):
    """A step from arrays. Work is cut until it fills the card, unit is the fewest points that may stand alone."""
    size = max(unit, math.ceil(items[:, 2].sum() / 4096 / unit) * unit)
    n = -(-items[:, 2] // size)
    i, j = np.repeat(np.arange(len(items)), n), np.arange(n.sum()) - np.repeat(n.cumsum() - n, n)
    items = np.column_stack([items[i, 0], items[i, 1] + j * size, np.minimum(size, items[i, 2] - j * size)])
    pairs, runs = items[:, 2].sum(), 0
    if lanes:
        d = points[:, before + after + 2].view(th.int32).cpu().numpy()
        new = np.cumsum(np.diff(d, prepend=-1) != 0)
        here = (ways[:, 0] >= 0).reshape(-1, 2 * lanes).sum(1)[items[:, 0] // (2 * lanes)]
        pairs, runs = items[:, 2] @ here, (new[items[:, 1] + items[:, 2] - 1] - new[items[:, 1]] + 1) @ here
    return Step(*(long(x.astype(np.int32)) for x in (ways, items)), points, before, after, groups, lanes, add, int(pairs), int(runs))


def _push(W, A, s):
    """Curves of all groups after one more input, for every network W (networks, 432)."""
    B = (th.zeros if s.add else th.empty)(len(W), s.groups, s.after, 16, device=D)
    run(f"push<{s.before},{s.after},{s.lanes},{str(s.add).lower()}>", len(W) * (s.pairs * 16 * (s.before + s.after + 1) + s.runs * s.after * 256),
        (len(s.items), len(W)), 32, W, A, np.uint64(A[0].numel()), B, np.uint64(B[0].numel()), s.ways, s.items, s.points)
    return B


def _last(W, A, s, smooth=False):
    """Weight of right answers in every way, by sign and by a smooth step, (networks, ways, 2)."""
    out = th.zeros(len(W), len(s.ways), 2, device=D)
    run(f"last<{s.before},{str(smooth).lower()}>", len(W) * s.pairs * (16 * (s.before + 1) + 160 + 30 * smooth),
        (len(s.items), len(W)), 64, W, A, np.uint64(A[0].numel()), s.ways, s.items, s.points, out, np.int32(len(s.ways)))
    return out


def _chunks(ways, size):
    """Ways in full blocks, the gaps filled by ways that lead nowhere."""
    gap = -len(ways) % size
    return np.concatenate([ways, np.column_stack([np.full(gap, -1), np.full(gap, ways[0, 1])])]) if gap else ways


# ---- Groups by the places of the K largest

kinds = lambda k: 1 + sum(3**j for j in range(k))  # of k inputs
CUTS = 0.5, 0.8
POINTS = {2: (128, 256), 3: (128, 256), 4: (128, 512)}  # for every way into a group, and for every way and number above zero at the last input


@lru_cache(None)
def _kinds(k):
    """Number of a kind by how many are above zero and the bin of every ratio of neighbours. Ratios below zero do not count."""
    out = np.zeros((k + 1,) + (3,) * (k - 1), int)
    for at in np.ndindex(out.shape):
        q = 0
        for i in at[1:max(at[0], 1)]:
            q = 3 * q + i
        out[at] = (kinds(at[0] - 1) if at[0] else 0) + q
    return long(out.ravel())


def kind(V):
    """How many of the first three are above zero, and between which cuts the ratios of neighbours lie."""
    V = V[..., :3]
    q, k = (V > 0).sum(-1), V.shape[-1]
    for i in range(k - 1):
        q = 3 * q + (V[..., i + 1, None] > V[..., i, None] * th.tensor(CUTS, **F64)).sum(-1)
    return _kinds(k)[q]


def bends(z, r):
    """Three bends of every column of z."""
    return th.stack([z, z * z / th.hypot(z, r[..., None]), z.clamp(min=0)], -1).flatten(-2)


def raw(V):
    """Terms of known inputs: 1, V and V_i V_j / |V| of the first three, and three bends of every other one alone."""
    L = V[..., :3]
    r, (i, j) = L.norm(dim=-1), th.triu_indices(L.shape[-1], L.shape[-1], device=D)
    return th.cat([th.ones_like(r)[..., None], L, L[..., i] * L[..., j] / r.clamp(min=1e-9)[..., None], bends(V[..., 3:], r)], -1)


@lru_cache(None)
def _frame(n, K):
    V = th.cat([leading(n, K, c, spreads(2**15, K, [1])[0])[0] for c in range(K + 1)])
    return orthonormal(raw(V), kind(V), kinds(min(n, K, 3)))


def terms(n, V, low, s):
    """Every term of a group after n inputs with known inputs V and the others low, latest first."""
    return th.cat([(raw(V)[..., None, :] @ _frame(n, V.shape[-1])[s])[..., 0, :], bends(low, V[..., :3].norm(dim=-1))], -1)


@lru_cache(None)
def places(n, k):
    P = np.array(list(itertools.permutations(range(n), k)), int).reshape(math.perm(n, k), k)
    code = np.full(11**k, -1)
    code[P @ 11 ** np.arange(k)] = np.arange(len(P))
    return P, code


find = lambda n, k, P: places(n, k)[1][P @ 11 ** np.arange(k)]
mass = lambda n, k, c: (math.comb(n, c) if c < k else sum(math.comb(n, j) for j in range(k, n + 1))) / 2**n


def _even(s, v, N, groups):
    """At most N evenly spaced points of every group, with the weight of all."""
    i, m = s.argsort(stable=True), th.bincount(s, minlength=groups)
    q, t = m.clamp(max=N)[:, None], th.arange(N, device=D)
    at = th.where(t == q - 1, m[:, None] - 1, (t * ((m[:, None] - 1).double() / (q - 1).clamp(min=1))).long())
    ok = t < q
    j = i[((m.cumsum(0) - m)[:, None] + at).clamp(max=len(s) - 1)]
    w = v[j] * ok
    return j[ok], (w * (v.new_zeros(groups).index_add_(0, s, v)[:, None] / w.sum(1, keepdim=True)))[ok]


def _points(n, K, r, c, N, slots, turns):
    """Points for groups with c known inputs above zero, the new input being number r of them (-1: below), for every slot that the input driven out goes to
    and every turn. Gives the set of each point, kind before and after, terms before, new input, terms after, weights."""
    last, K1 = n == 10, min(n, K)
    old, sets = n - K1 - (r < 0), len(slots) * len(turns)
    U = spreads(N if last else N * 9 * max(1, 2 * (min(c, 3) > 1)), n, [hash((n, K, r, slot, c, turn)) % 2**32 for slot in slots for turn in turns])
    V, w = leading(n, K1, c, U[..., :K1], last)
    at, s = th.arange(sets, device=D)[:, None].expand(w.shape).flatten(), kind(V).flatten()
    V, w, u = V.flatten(0, 1), w.flatten(), U[..., K1:].flatten(0, 1)
    if not last:  # as many points for every kind
        keep, w = _even(at * kinds(min(n, K, 3)) + s, w, N, sets * kinds(min(n, K, 3)))
        V, s, u, at = V[keep], s[keep], u[keep], at[keep]
    level = th.special.ndtr(V[:, -1])
    x = V[:, r] if r >= 0 else th.special.ndtri(level * u[:, 0])
    u = u[:, int(r < 0):]
    first = None
    if slots[0] is not None:
        level = level * u[:, 0] ** (1 / old)
        first, u = th.special.ndtri(level)[:, None], u[:, 1:]
    low = th.special.ndtri(level[:, None] * u[:, :old - (first is not None)])
    if n == 1:
        s0, f0 = 0 * s, th.ones(len(w), 1, **F64)
    else:
        V0 = th.cat([V if r < 0 else V[:, [i for i in range(K1) if i != r]]] + ([first] if first is not None else []), 1)
        s0 = kind(V0)
        f0 = terms(n - 1, V0, low, s0)
    if last:
        return at, s0, s, f0, x, None, w
    if first is None:
        new = th.cat([x[:, None], low], 1) if r < 0 else low
    else:  # the input driven out joins the others at its slot
        slot, q = long(np.array(slots))[at // len(turns)][:, None], th.arange(old, device=D)
        new = th.cat([first, low], 1).gather(1, th.where(q < slot, q + 1, th.where(q == slot, 0, q)))
    return at, s0, s, f0, x, terms(n, V, new, s), w


@kept
def _ways(n, K, N, salt=0):
    """Every way into the groups after n inputs, laid out for the kernels."""
    last = n == 10
    K0, K1, new = min(n - 1, K), min(n, K), n - 1
    P = places(n, K1)[0]
    G0, G1, S1 = len(places(n - 1, K0)[0]), len(P), kinds(min(n, K, 3))
    ways, items, tables, count, size = [], [], [], 0, 0
    for r in range(-1 if n > K1 else 0, K1):
        ch = np.flatnonzero(P[:, r] == new if r >= 0 else ~(P == new).any(1))
        rest = np.delete(P[ch], r, 1) if r >= 0 else P[ch]
        slots = list(range(new - rest.shape[1])) if rest.shape[1] < K0 else [None]
        turns = [t + SETS * salt for t in range(SETS if last else 1)]
        free = np.array([[d for d in range(new)[::-1] if d not in row] for row in rest]).reshape(len(ch), -1)
        each = max(16, math.ceil(N / len(slots) / 16) * 16)
        got = [_points(n, K, r, c, each, slots, turns) for c in range(K1 + 1)]
        w = th.cat([g[6] * mass(n, K1, c) / len(slots) / (G1 if last else 1) for c, g in enumerate(got)])
        at, s0, s, f0, x = (th.cat([g[i] for g in got]) for i in range(5))
        if last:
            more, d = w[:, None], 0 * s
        else:
            f1 = th.cat([g[5] for g in got])
            e = f1.shape[1]
            gram = f1.new_zeros(S1, e * e).index_add_(0, s, ((w[:, None] * f1)[:, :, None] * f1[:, None]).flatten(1)).view(S1, e, e)
            more, d = ((w[:, None] * f1)[:, None] @ th.linalg.pinv(gram, rtol=1e-9, hermitian=True)[s])[:, 0], s * G1
        tables.append(table(f0, x, more, s0 * G0, d, at))
        sizes = np.bincount(at.cpu().numpy(), minlength=len(slots) * len(turns))
        for j, slot in enumerate(slots):
            par = find(n - 1, K0, rest if slot is None else np.column_stack([rest, free[:, slot]])) if K0 else 0 * ch
            for t in range(len(turns)):
                k = j * len(turns) + t
                mine = slice(t, None, len(turns))
                start = size + sizes[:k].sum()
                if last:
                    ways.append(np.column_stack([par[mine]] + [P[ch[mine], 1]] * 3))
                    items.append(np.column_stack([count + np.arange(len(ways[-1])), np.tile([start, sizes[k]], (len(ways[-1]), 1))]))
                else:
                    ways.append(_chunks(np.column_stack([ch, par]), 4))
                    first = count + np.arange(0, len(ways[-1]), 4)
                    items.append(np.column_stack([first, np.full(len(first), start), np.full(len(first), sizes[k])]))
                count += len(ways[-1])
        size += sizes.sum()
    ways, items, points = np.concatenate(ways), np.concatenate(items), th.cat(tables)
    return step(ways, items, points, f0.shape[1]) if last else step(ways, items, points, f0.shape[1], e, S1 * G1, 2, True, 16)


def curves(W, K=3, salt=0):
    """Curves of every group of every network after nine inputs, (networks, kinds x places, terms, 16)."""
    W = weights(W)
    A = th.zeros(len(W), 1, 1, 16, device=D)
    for n in range(1, 10):
        A = _push(W, A, _ways(n, K, POINTS[K][0], salt))
    return A


def read(W, A, K=3, salt=0):
    """Accuracy of networks from their curves, counting a gap by its sign, and by a step .02 x the spread of the scores wide, which has slopes."""
    return _last(weights(W), A, _ways(10, K, POINTS[K][1], salt), True).double().sum(1).unbind(1)


def slopes(W, K=3, salt=0):
    """Accuracy of networks by the smooth step, and its slopes in all weights."""
    out = []
    for w in weights(W).split(4 ** (5 - K)):  # some GB at a time
        R, plain = w[:, 16:272].view(-1, 16, 16), w.clone()
        plain[:, 16:272] = th.eye(16, device=D).flatten()
        steps = [_ways(n, K, POINTS[K][n == 10], salt) for n in range(1, 11)]
        B, A = [th.zeros(len(w), 1, 1, 16, device=D)], [None]
        for k in steps[:9]:
            A.append(_push(plain, B[-1], k))
            B.append((A[-1].flatten(1, 2) @ R.mT).view(A[-1].shape))
        k, v, g, back = steps[9], th.zeros(len(w), device=D), th.zeros_like(w), th.zeros_like(B[9])
        run(f"tail<{k.before}>", len(w) * k.pairs * (32 * (k.before + 1) + 400), (len(k.items), len(w)), 32, w, B[9], np.uint64(back[0].numel()), back, g, k.ways, k.items, k.points, v)
        for n in range(9, 0, -1):
            k = steps[n - 1]
            WORK[0] += 3 * 16 * A[n].numel()
            g[:, 16:272] += (back.flatten(1, 2).mT @ A[n].flatten(1, 2)).flatten(1)
            after, back = (back.flatten(1, 2) @ R).contiguous(), th.zeros_like(B[n - 1])
            run(f"pull<{k.before},{k.after}>", len(w) * k.pairs * 16 * (2 * k.before + k.after + 2), (len(k.items), len(w)), 64,
                w, B[n - 1], np.uint64(back[0].numel()), after, np.uint64(after[0].numel()), back, g, k.ways, k.items, k.points)
        out.append((v.double(), g.double()))
    return [th.cat(x) for x in zip(*out)]


# ---- The fine level: whole arrival orders, straight lines in small cells

POOL, LEAST, N, LAST = 2**18, 48, 32, 128  # points that stand for a law, the fewest in a cell, points a cell, points for the commonest number above zero at the last step
MAIN, DEEP, THIRD = (8, 8, 1), (8, 8, 6), (8, 8, 3, 1)
shape = lambda n, B: (*(B[i] if i < len(B) - 1 else 1 for i in range(n - 1)), B[-1]) if n > 1 else (1,)  # bins for every pair of neighbours from the top, then for depth
cells = lambda n, B: math.prod(shape(n, B))


@kept
def orders(full, shift=0):
    """All orders of the first full inputs, one each of nine. Per step the parent and rank of the newest input, and the places by falling value."""
    P, steps = np.zeros((1, 1), int), {}
    for n in range(2, 10):
        m = len(P)
        if n <= full:
            par, r = np.repeat(np.arange(m), n), np.tile(np.arange(n), m)
        else:
            par, (u, v) = np.arange(m), {6: (7, 11), 7: (3, 13), 8: (5, 17), 9: (2, 19)}[n]
            r = ((par * (math.sqrt(u) % 1) + par * math.pi + shift * math.sqrt(v)) % 1 * n).astype(int)
        Q = np.zeros((len(par), n), int)
        for q in range(n):
            i = r == q
            Q[np.ix_(i, [j for j in range(n) if j != q])] = P[par[i]]
            Q[i, q] = n - 1
        steps[n] = par, r
        P = Q
    return steps, P


def _cell(V, B):
    """Bins crowd where neighbours are nearly equal, for that is where answers turn."""
    n, size = V.shape[-1], V.abs()
    out = th.zeros(V.shape[:-1], dtype=th.long, device=D)
    for i, b in enumerate(shape(n, B)):
        if b > 1:
            if i == n - 1:
                x = size[..., -1] / (size[..., -1] + size[..., 0] + 1e-12)
            else:
                a, c = size[..., i], size[..., i + 1]
                x = 1 - (1 - th.minimum(a, c) / th.maximum(a, c).clamp(min=1e-12)).sqrt()
            out = out * b + (x * b).long().clamp(max=b - 1)
    return out


@lru_cache(None)
def _law(n, c):
    return leading(n, n, c, spreads(POOL, n, [100 * n + c])[0])[0]


@lru_cache(None)
def _cells(n, B):
    """For every number above zero the cell that stands for each bin, those with too few points joining the nearest that has enough, and the map from
    sorted values to orthonormal lines there."""
    join, frame = [], []
    for c in range(n + 1):
        V = _law(n, c)
        s = _cell(V, B)
        m = np.bincount(s.cpu().numpy(), minlength=cells(n, B))
        good, at = np.flatnonzero(m >= LEAST), np.stack(np.unravel_index(np.arange(len(m)), shape(n, B)), 1)
        join.append(long(good[(abs(at[:, None] - at[good][None]).sum(2) - 1e-9 * m[good]).argmin(1)]))
        frame.append(orthonormal(V, join[-1][s], len(m)))
    return th.stack(join), th.stack(frame)


_others = lru_cache(None)(lambda n: long(np.array([[j for j in range(n) if j != k] for k in range(n)])))  # all places but each


def _lines(U, c, B):
    """Cells of sorted values U of which c are above zero, and their lines there."""
    join, frame = _cells(U.shape[-1], B)
    s = join[c, _cell(U, B)]
    return s, (U[..., None, :] @ frame[c, s])[..., 0, :]


@lru_cache(None)
def _fine(n, B):
    """Tables for every number c above zero after n inputs and every rank k of the newest, N points a cell."""
    out, (join, frame), M = [], _cells(n, B), cells(n, B)
    for c in range(n + 1):
        V = _law(n, c)
        s = join[c][_cell(V, B)]
        i, m = s.argsort(stable=True), th.bincount(s, minlength=M)
        t, k = th.arange(N, device=D), th.arange(n, device=D)
        last = (m[join[c]] - 1)[:, None]
        pick = th.where(t == N - 1, last, (t * (last.double() / (N - 1))).long()) + (m.cumsum(0) - m)[join[c]][:, None]
        V = V[i[pick]]
        f = V @ frame[c][join[c]]
        back = (f @ th.linalg.pinv(f.mT @ f, rtol=1e-9, hermitian=True)).flatten(0, 1)
        s0, f0 = _lines(V.flatten(0, 1)[:, _others(n)], c - (k < c).long(), B)
        d = th.arange(M, device=D).repeat_interleave(N)
        out.append(table(*(x.transpose(0, 1).flatten(0, 1) for x in (f0, V.flatten(0, 1), back[:, None].expand(-1, n, -1), s0, d[:, None].expand(-1, n), k.expand(len(d), -1)))))
    return th.cat(out)


@kept
def _tree(full, B, shift=0):
    """Every step but the last."""
    out = {}
    for n, (par, r) in orders(full, shift)[0].items():
        m0, m1, ways, items, count = cells(n - 1, B), cells(n, B), [], [], 0
        for k in range(n):
            i = np.flatnonzero(r == k)
            if len(i):
                for c in range(n + 1):
                    ways.append(_chunks(np.column_stack([(i * (n + 1) + c) * m1, (par[i] * n + c - (k < c)) * m0]), 8))
                    first = count + np.arange(0, len(ways[-1]), 8)
                    items.append(np.column_stack([first, np.full(len(first), (c * n + k) * m1 * N), np.full(len(first), m1 * N)]))
                    count += len(ways[-1])
        out[n] = step(np.concatenate(ways), np.concatenate(items), _fine(n, B), n - 1, n, len(par) * (n + 1) * m1, 4, unit=N)
    return list(out.values())


@kept
def _ends(shift):
    """Sorted values of the last step for every set of points, how many are above zero, and weights. Fewer points for rare numbers above zero."""
    V, v, c = [], [], []
    for k in range(11):
        size = 2 ** round(math.log2(max(4, LAST * min(1, 4 * math.comb(10, k) / 2**10) ** 0.5)))
        a, b = leading(10, 10, k, spreads(size, 10, [1000 + k + 100 * (t + SETS * shift) for t in range(SETS)]))
        V.append(a)
        v.append(b * math.comb(10, k) / 2**10 / 10)
        c += [k] * a.shape[1]
    return th.cat(V, 1), th.cat(v, 1), long(np.array(c))


@kept
def _final(B, shift):
    """Points of the last step for lines in the cells B, or for the curves of K places if B is a number."""
    V, v, c = _ends(shift)
    r, at = th.arange(10, device=D), th.arange(SETS, device=D)[:, None, None]
    U, c0 = V[..., _others(10)], c[:, None] - (r < c[:, None]).long()  # sets, points, ranks of the last input
    if isinstance(B, int):
        s = kind(U)
        f = terms(9, U[..., :B], U[..., B:], s)
    else:
        s, f = _lines(U, c0, B)
        s = s + c0 * cells(9, B)
    full = lambda x: x.expand(s.shape).flatten()
    return table(f.flatten(0, 2), V.flatten(), full(v[..., None])[:, None], s.flatten(), full(r.clamp(max=2)), full(at)), f.shape[-1]


@kept
def _share(full, B, shift, size):
    """The last step for every kept order, of size groups. Sets of points take turns over the orders."""
    points, e = _final(B, shift)
    P, each = orders(full, shift)[1], len(points) // SETS
    i = np.arange(len(P))
    return step(np.column_stack([i * size, P[:, 0], 0 * i + 9, P[:, 1]]), np.column_stack([i, i % SETS * each, 0 * i + each]), points, e)


def by_lines(w, full, B, shift=0):
    """P(right) for every kept order, by lines in the cells B."""
    W = weights(w)
    a, R = W[0, :16], W[0, 16:272].view(16, 16)
    A = th.stack([(R * th.relu(a * s) * s).sum(1) / _cells(1, B)[1][c, 0, 0, 0].float() for c, s in ((0, -1), (1, 1))])[None, :, None]
    for s in _tree(full, B, shift):
        A = _push(W, A, s)
    return _last(W, A, _share(full, B, shift, 10 * cells(9, B)))[0, :, 0]


@kept
def _column(full, shift, K):
    """For every kept order where the terms of each rank lie among those of its group of K places."""
    P = orders(full, shift)[1]
    slot, known = (-P[:, K:]).argsort(1).argsort(1), 10 + 3 * (K - 3)
    e = np.concatenate([np.tile(np.arange(known), (len(P), 1))] + [known + 3 * slot[:, [q]] + np.arange(3) for q in range(9 - K)], 1)
    return long(find(9, K, P[:, :K])[:, None] * e.shape[1] + e)


def by_places(w, full, A, K, shift=0):
    """The same with the curves A of K known places."""
    column = _column(full, shift, K)
    A = A.view(kinds(3), -1, 16)[:, column].transpose(0, 1).flatten(0, 1)[None].contiguous()
    return _last(weights(w), A, _share(full, K, shift, kinds(3)))[0, :, 0]


@th.no_grad()
def reading(w, salt=0):
    """Accuracy of one network: four places over all groups, the step to small cells on 5,040 orders, and on 720 one more step for depth and one for the
    third ratio. Every salt has points and orders of its own, so that the mean over several errs less."""
    A = curves(w[None], 4, salt)
    steps = by_lines(w, 7, MAIN, salt) - by_places(w, 7, A[0], 4, salt)
    more = by_lines(w, 6, DEEP, salt) + by_lines(w, 6, THIRD, salt) - 2 * by_lines(w, 6, MAIN, salt)
    return read(w[None], A, 4, salt)[0].item() + steps.mean().item() + more.mean().item()


if __name__ == "__main__":
    import time

    from az import model

    for name, was in zip(model.NAMES, (0.95338, 0.91039, 0.87865, 0.94885, 0.93243, 0.88915)):
        t, w = time.time(), th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]), device=D)
        now, work = counted(reading, w)
        print(f"{name:8s} {now:.5f}, registered {was:.5f}, {work:.2e} passes, {time.time() - t:.2f}s")
        assert abs(now - was) < 3e-5
