"""Accuracy of a second-argmax network from its weights alone, in 0.14 s on a GPU. No input is run, nothing is fitted to a truth.

Nine inputs arrive in some order of their values, c of them above zero. In such a group most of the network's 144 switches are settled. Its scores after the
tenth input follow from a formula in the nine sorted values that holds the others as bends max(t, 0). What it means is in research/angles/note.md.
The kernels (reading.cu) carry the formulas of all groups from input to input.

1. POINTS stand for the sorted values. A switch that is off at all of them leaves the formula, one that is on becomes its argument. Both are exact.
2. Of the undecided ones BENDS stay, those whose news is worth most: what lines and earlier bends leave open about them, by what it moves later on. The
   others become lines and earlier bends, by regression on the points, in a way that NOISE on the weights leaves standing.
3. The last input meets the formula at points of its own.

Copies of a network take its choices over and follow by algebra alone, backwards for slopes. python -m az.reading repeats registered readings.
"""
import itertools
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch as th
import cupy as cp  # after torch, which loads the CUDA libraries CuPy needs
from scipy.stats import qmc

D, F64 = "cuda", dict(dtype=th.float64, device="cuda")
BENDS, POINTS, SETS, NEWS, NOISE = 32, 128, 1024, 1e-5, 0.002  # bends and points of a group, sets of last points, news of a bend that counts as none, noise on the weights
FORM, CHOICE, SPARE = 16 * 12 + 16 * BENDS + BENDS * 12 + BENDS**2 + 4, (BENDS + 35) // 16 * 16, 16 * (12 + BENDS) + 16  # sizes of the kernels' records
WORK = th.zeros(1, dtype=th.int64, device=D)  # multiply-adds so far, the kernels count as they run
pointer = lambda t: np.uint64(t.data_ptr())
weights = lambda W: W.detach().float().reshape(-1, 432).contiguous()
whole = lambda x: th.as_tensor(np.ascontiguousarray(x, np.int32), device=D)
parts = lambda W: (W[:, :16], W[:, 16:272].view(-1, 16, 16), W[:, 272:].view(-1, 10, 16))


def counted(f, *a):
    """What f gives, and its work in forward passes of the network, 2,880 multiply-adds each. Torch's counters do not see the kernels.

    Each product counts, on both sides of a derivative. The tables are the same for all networks and do not."""
    before = WORK.item()
    out = f(*a)
    return out, (WORK.item() - before) / 2880


@lru_cache(None)
def kernel(name):
    return cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text(), options=("-std=c++17",), name_expressions=[name]).get_function(name)


def run(name, grid, *arrays):
    """Launch a kernel. Tensors go in as pointers, None as no pointer, numbers as they are."""
    kernel(name)(grid, (32,), (*(pointer(x) if isinstance(x, th.Tensor) else np.uint64(0) if x is None else np.int32(x) if isinstance(x, int) else x for x in arrays), pointer(WORK)))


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
    x = whole((flip @ (1 << bit[::-1])).astype(np.int32)[:, None])
    for b in range(m):
        x = th.cat([x, x ^ whole(step[:, None, :, b])], 1)
    return (x.double() / 2**30).clamp(1e-9, 1 - 1e-9)


def falling(n, c, U):
    """n normals in falling order of which c are above zero, from uniform numbers (points, n or more). They crowd where the first three nearly tie, by the weights."""
    w, up, down, col = th.ones_like(U[:, 0]), [], [], iter(U.unbind(1))

    def gap(fine):
        nonlocal w
        u = next(col)
        if fine:
            w = w * 2 * u
            u = u * u
        return -th.log1p(-u)

    for i in range(c, 0, -1):
        up.append((up[-1] if up else 0) + gap(i < 3) / i)
    for i in range(n - c):
        down.append((down[-1] if down else 0) + gap(c + i in (1, 2)) / (n - c - i))
    size = lambda e: -th.special.ndtri(th.exp(-e) / 2)
    return th.stack([size(e) for e in reversed(up)] + [-size(e) for e in down], 1), w / w.sum()


@lru_cache(64)
def inner(m, n, salt):
    """n points for every class of m sorted values, as the kernel grow reads them."""
    wide, rows = (m + 3) // 4 * 4, []
    for c in range(m + 1):
        V = falling(m, c, spreads(n, m, [7919 * salt + 100 * m + c])[0])[0]
        T = th.linalg.solve_triangular(th.linalg.cholesky(V.T @ V / len(V)), th.eye(m, **F64), upper=False).T
        rows.append((th.nn.functional.pad(V, (0, wide - m)), th.nn.functional.pad(V @ T, (0, wide - m)), th.nn.functional.pad(T, (0, 12 - m, 0, 12 - m))))
    V, Q, T = (th.cat(x).float().contiguous() for x in zip(*rows))
    return whole(np.arange(m + 1) * len(V) // (m + 1)), whole(np.full(m + 1, len(V) // (m + 1) // 32)), V, Q, T


@lru_cache(64)
def outer(n, x, salt):
    """Points for the last input: for every set and class of nine values, n for the commonest, and x last inputs to each. The sets of a class are runs of one
    sequence, so that one and all are spread evenly. Weights of a set add up to one."""
    size = [max(32, 2 ** round(math.log2(n * min(1, 4 * math.comb(9, c) / 512) ** 0.5))) for c in range(10)]
    V, X, w = [], [], []
    for c, k in enumerate(size):
        U = spreads(k * SETS, 10, [104729 * salt + c + 77])[0]
        v, u = falling(9, c, U)
        V.append(th.nn.functional.pad(v, (0, 3)).view(SETS, k, 12))
        X.append(th.special.ndtri(((th.arange(x, **F64) + U[:, 9:]) / x).clamp(1e-9, 1 - 1e-9)).view(SETS, k, x))
        w.append((u.view(SETS, k) / u.view(SETS, k).sum() * SETS * math.comb(9, c) / 512 / x)[:, :, None])
    first = np.append(0, np.cumsum(np.tile(size, SETS)))[:-1]
    return whole(first), whole(np.tile(size, SETS) // 32), *(th.cat(y, 1).flatten(0, 1).float().contiguous() for y in (V, X, w))


# ---- Arrival orders

COSETS = """045632817 210376584 263817504 123406785 104875623 823541760 870563241 475036218 452638170 657830412 283104765 463102785 862145730 732501846 852041736
608271453 215376408 081462753 160842537 156802734 673284105 564820137 518364270 164807253 518732046 614807523 705461283 563410287 308476512 026138475""".split()


@lru_cache(None)
def maps():
    """The 504 maps (a x + b) / (c x + d) of the projective line over the field of eight. Any three of its nine points go to any three, in order, exactly once."""

    def times(a, b):
        r = 0
        for i in range(3):
            r ^= (b >> i & 1) * a << i
        for i in (4, 3):
            r ^= (r >> i & 1) * 11 << i - 3
        return r

    over = {(times(a, b), a): b for a in range(1, 8) for b in range(8)}
    image = lambda a, b, c, d: tuple(8 if m == 0 else over[n, m] for x in range(9) for n, m in [(a, c) if x == 8 else (times(a, x) ^ b, times(c, x) ^ d)])
    return np.array(sorted({image(*q) for q in itertools.product(range(8), repeat=4) if times(q[0], q[3]) != times(q[1], q[2])}))


@lru_cache(None)
def orders(cosets):
    """Places by falling value of nine inputs, 504 orders a coset. One has any three places at any three ranks exactly once, the first six any four at the four
    largest, all thirty any five. Also every step's orders with the newest input: the order without it, and its rank."""
    P = Q = np.concatenate([maps()[:, [int(i) for i in p]] for p in COSETS[:cosets]])
    steps = {}
    for m in range(9, 1, -1):
        rank = (Q == m - 1).argmax(1)
        Q, before = np.unique(Q[Q != m - 1].reshape(-1, m - 1), axis=0, return_inverse=True)
        steps[m] = np.column_stack([before.ravel(), rank])
    return P, steps


# ---- The calculation

def ahead(W):
    """What a miss in two units at once is worth after every step: what it moves in the scores, all later switches taken as half open."""
    _, R, O = parts(W.double())
    O, half, out = O - O.mean(1, keepdim=True), 0.25 + 0.25 * th.eye(16, **F64), {}
    M = O.mT @ O * half
    for m in range(9, 1, -1):
        M = R.mT @ (M / M.diagonal(dim1=1, dim2=2).sum(1)[:, None, None]) @ R
        out[m], M = M.float().flatten(1).contiguous(), M * half
    WORK.add_(len(W) * (11 * 256 + 8 * (2 * 4096 + 3 * 256)))
    return out


def first(W, on):
    """Formulas after one input: on are the units that an input below zero and one above it turn on."""
    a, R, _ = parts(W)
    F = th.zeros(len(W), 2, FORM, device=D)
    F[:, :, :192:12] = th.einsum("nij,nj,kj->nki", R, a, on)
    WORK.add_(len(W) * 768)
    return F


def choose(W, cosets, points, salt, kept=None):
    """The formula of every group of every network after nine inputs. kept gets the choices by step, of one network."""
    F, worth = th.cat([first(w, th.stack([w[0, :16] < 0, w[0, :16] > 0]).float()) for w in W.split(1)]), ahead(W)
    for m in range(2, 10):
        tree = whole(orders(cosets)[1][m])
        groups, own = len(tree) * (m + 1), (None, None)
        if kept is not None:
            own = th.empty(groups, CHOICE, dtype=th.uint8, device=D), th.empty(groups, SPARE, device=D)
            kept[m] = own
        G = th.empty(len(W), groups, FORM, device=D)
        run(f"grow<{BENDS},{m}>", (groups, len(W)), W, worth[m], F, F.shape[1], G, groups, tree, *inner(m, points, salt), np.float32(NEWS), np.float32(NOISE**2), *own)
        F = G
    return F


def paths(order, kind, weight, cosets):
    """For the kernels: places of the two largest, set of last points and weight of every path, which is an order and how many of the nine are above zero."""
    return th.stack([*whole(orders(cosets)[0][order][..., :2]).unbind(-1), whole(order % SETS * 10 + kind), th.as_tensor(weight, dtype=th.float32, device=D).view(th.int32)], -1).contiguous()


def last(W, F, ends, n, x, salt, which=None, slopes=None):
    """Share of right answers on every path, by sign and by a narrow step. With slopes, which gets those in the weights, also the slopes of the step's sum in the formulas."""
    out, back = th.empty(len(W), ends.shape[1], 2, device=D), None if slopes is None else th.empty_like(F)
    run(f"finish<{BENDS},{x}>", (ends.shape[1], len(W)), W, which, ends, ends.shape[1], F, *outer(n, x, salt), out, back, slopes)
    return out, back


@lru_cache(4)
def every(cosets):
    """All groups of all orders."""
    n = 504 * cosets
    return paths(np.repeat(np.arange(n), 10)[None], np.tile(np.arange(10), n)[None], np.full((1, 10 * n), 1 / n), cosets)


def reading(W, cosets=30, points=POINTS, salt=0):
    """Accuracy of networks (networks, 432). Fewer cosets are cheaper, ever more points converge. Another salt changes all points."""
    return th.cat([last(w, choose(w, cosets, points, salt), every(cosets), 64, 8, salt)[0][:, :, 0].double().sum(1) / (504 * cosets) for w in weights(W).split(max(1, 90 // cosets))])


class Copies:
    """Copies W + d of a network by algebra alone: which bends are settled, kept or replaced is the network's choice, how they move is the copy's.

    A copy sees the 504 orders of one coset, each with one number above zero, drawn in proportion to its mass, and counts its change from the network there."""

    def __init__(self, W, cosets=30, draws=2):
        self.W, self.kept = weights(W), {}
        self.level = (last(self.W, choose(self.W, cosets, POINTS, 0, self.kept), every(cosets), 64, 8, 0)[0][0, :, 0].double().sum() / (504 * cosets)).item()
        self.on = th.stack([self.W[0, :16] < 0, self.W[0, :16] > 0]).float()
        P, steps = orders(cosets)
        share = np.array([math.comb(9, c) for c in range(10)]) / 512 * 504
        many = np.maximum(1, np.floor(share)).astype(int)
        many[4] += 504 - many.sum()
        order, kind = [], []
        for draw, k in itertools.product(range(draws), range(cosets)):
            mine = k * 504 + np.lexsort(P[k * 504:(k + 1) * 504, 2::-1].T)  # near ones in the places of the largest get different numbers above zero
            u = (np.arange(504) * (5**0.5 - 1) / 2 + np.random.default_rng([draw, k]).random()) % 1
            order.append(mine)
            kind.append(np.repeat(np.arange(10), many)[u.argsort().argsort()])
        order, kind = np.stack(order), np.stack(kind)
        self.ends, self.rank, self.tree, now = paths(order, kind, 1 / many[kind], cosets), {m: whole(s[:, 1]) for m, s in steps.items()}, {}, order * 10 + kind
        for m in range(9, 1, -1):  # every group on the way, by its number among the network's, and the group before it
            o, k = now // (m + 1), now % (m + 1)
            up = steps[m][o, 0] * m + k - (steps[m][o, 1] < k)
            new = [np.unique(x[x >= 0]) for x in np.where(now < 0, -1, up)]
            at = np.stack([np.searchsorted(x, y) for x, y in zip(new, up)]) if m > 2 else up
            self.tree[m] = whole(np.stack([now, at], -1))
            now = np.stack([np.pad(x, (0, max(map(len, new)) - len(x)), constant_values=-1) for x in new])
        self.zero = self._some(self.W.repeat(len(order), 1), np.arange(len(order)), False)[0]

    def __call__(self, d, which, slopes=True):
        """Change of accuracy of the copies W + d (copies, 432), each on one of the lists of paths, and its slopes in all weights."""
        out = [self._some(self.W + e.float(), i, slopes) for e, i in zip(d.split(64), np.split(which, range(64, len(d), 64)))]
        v, g = (th.cat(x) if x[0] is not None else None for x in zip(*out))
        return v - self.zero[th.as_tensor(which, device=D)], g

    def _some(self, W, which, slopes):
        n, which, (a, R, _) = len(W), whole(which), parts(W)
        F, X = {1: first(W, self.on)}, {}
        for m in range(2, 10):
            tree = self.tree[m]
            groups = tree.shape[1]
            F[m], X[m] = th.empty(n, groups, FORM, device=D), th.empty(n, groups, BENDS + 16, 12 + BENDS, device=D) if slopes else None
            run(f"follow<{BENDS},{m}>", (groups, n), W, which, tree, groups, self.rank[m], F[m - 1], F[m - 1].shape[1], F[m], *self.kept[m], X[m])
        g = th.zeros(n, 432, device=D) if slopes else None
        out, G = last(W, F[9], self.ends, 32, 4, 0, which, g)
        v = (out[:, :, 1].double() * self.ends[which.long(), :, 3].contiguous().view(th.float32)).sum(1)
        WORK.add_(out[:, :, 1].numel())
        if not slopes:
            return v, None
        for m in range(9, 1, -1):
            tree, H = self.tree[m], th.zeros_like(F[m - 1])
            run(f"back<{BENDS},{m}>", (tree.shape[1], n), W, which, tree, tree.shape[1], self.rank[m], F[m - 1], H.shape[1], G, H, g, *self.kept[m], X[m])
            G = H
            del F[m], X[m]
        A = G[:, :, :192:12]
        g[:, 16:272] += th.einsum("nki,nj,kj->nij", A, a, self.on).flatten(1)
        g[:, :16] += th.einsum("nki,nij,kj->nj", A, R, self.on)
        WORK.add_(n * 1088)
        return v, g.double()


if __name__ == "__main__":
    from az import model

    seen = dict(example=(0.95311, 0.95312), s0=(0.91002, 0.90999), s1=(0.88038, 0.88021), s2=(0.94859, 0.94851), s3=(0.93208, 0.93208), s4=(0.88958, 0.88963))
    for name, (registered, true) in seen.items():
        W = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]), device=D)
        got, work = counted(lambda: reading(W).item())
        print(f"{name}: {got:.5f} by the calculation, registered {registered:.5f}, true {true:.5f}, {work:.2e} passes")
