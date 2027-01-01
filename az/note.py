"""A note of at most 1,728 bytes on a network W that gives the accuracy of its noisy copies W + d for about two forward passes, written in 0.6 s.

The note of the study pure-note (runs/49bd54fe54eb23f4, advice.py, folds.py and pack.py), described in research/angles/note.md. It comes from the
weights alone, no input is run and nothing is fitted to a truth. python -m az.note NAME writes one for ARC's network NAME and grades it.

1. Slopes of the calculation (reading.py) with two and three known places at noisy copies show the DIRECTIONS along which a copy's weights matter.
2. Runs with three places along them give a response for any numbers y a copy has in them. Steps to the fine level along the first two tilt it.
3. Folds and a curvature for every direction are fitted to what it says at SAMPLES copies, rounded to whole numbers and coded.
4. The level is that of other copies, all weights, fine level and smallest cells included.

The response runs on the GPU. The fit needs double precision, which the CPU does faster.
"""
import ctypes
from functools import lru_cache

import numpy as np
import scipy.linalg
import torch as th

from az import reading as R
from az.native import F64, I32, INT, kernel

D = R.D
DIRECTIONS, FOLDS, PATTERNS, BYTES, SAMPLES, PAIRED, BEND, POINTS, FINE = 24, 24, 10, 1728, 1024, 4, 2.3, 25000, 2.0
AXES, ROUGH, PROBES = (0, 1, 2), (6, 6, 1), ((2, 192, 1.0), (3, 8, 3**0.5))
dd = dict(dtype=th.double, device=D)
FLAGS = "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-fopenmp"


def cloud(n, seed):
    """Noise on all weights, every draw with its opposite."""
    d = th.randn(n // 2, 432, generator=th.Generator(device=D).manual_seed(seed), device=D)
    return th.cat([d, -d]).double()


def explore(W, sd):
    """The DIRECTIONS in the recurrent and output weights along which a copy matters most, from many slopes with two places and a few with three."""
    g = [R.slopes(W + sd * cloud(n, seed), K)[1][:, 16:] * weight for seed, (K, n, weight) in enumerate(PROBES)]
    return th.as_tensor(np.linalg.svd(th.cat(g).cpu().numpy(), full_matrices=False)[2][:DIRECTIONS], **dd)


# ---- The response to any numbers y along the directions

def terms(y):
    i, j = th.tril_indices(PAIRED, PAIRED, -1)
    return th.cat([th.ones_like(y[:, :1]), y, y * y, y[:, i] * y[:, j]], 1)


def grid():
    """Where the calculation is run: at no noise, BEND sd up and down every direction, and up two of the first PAIRED at once. As many points as terms."""
    E = BEND * th.eye(DIRECTIONS, **dd)
    i, j = th.tril_indices(PAIRED, PAIRED, -1)
    return th.cat([0 * E[:1], E, -E, E[i] + E[j]])


@lru_cache(None)
def _pairs(K):
    """Every point of the last step in every way: its group and place in the table, and the right answer."""
    ways, items, points, e, *_ = R._ways(10, K, R.POINTS[K][1])
    n = items[:, 2].long()
    at = th.repeat_interleave(items[:, 1] - (n.cumsum(0) - n), n) + th.arange(int(n.sum()), device=D)
    way = ways[th.repeat_interleave(items[:, 0], n).long()]
    point = points.view(-1, points.shape[-1])[at]
    at = th.stack([way[:, 0] + point[:, e + 2].view(th.int32), at], 1).int().contiguous()
    keep = point[:, e + 1] > 0
    return at[keep], way[keep, 1].contiguous(), point[keep, e], point[keep, e + 1], points, e


def _blend(C, at, points, e, x, a):
    """Values before the ReLU of every curve of C at points, the input counted in the first, (curves, points, 16)."""
    S = th.empty(len(C), len(at), 16, device=D)
    R.run(f"blend<{e}>", len(C) * len(at) * 16 * (e + 1), (-(-len(at) // 64), len(C)), 32, C, np.uint64(C[0].numel()), at, np.int32(len(at)), points, S)
    S[0] += x[:, None] * a
    return S


def response(W, sd, X, B, y, parts=16):
    """Three-place accuracy and its slopes at many y, for the copies W + sd y X. B are the curves of the runs at grid().

    After nine inputs the curves are polynomials in y that go through the runs. The last step is exact, at POINTS points drawn by weight and by how
    easily their answer turns, other ones for each part of the y, and counts the change from y = 0."""
    q, W = len(X), W.float()
    C = (th.linalg.inv(terms(grid())).float() @ B.flatten(1)).view(B.shape)
    R.WORK[0] += len(B) * B.numel()
    a, O = W[:16], th.cat([W[272:][None], sd * X[:, 256:].float()]).view(-1, 10, 16)
    at, right, x, w, points, e = _pairs(3)
    i, j = th.tril_indices(PAIRED, PAIRED, -1, device=D)
    rare, base = [], 0
    for m in th.arange(len(at), device=D).split(2**17):
        S = _blend(C[:1 + q], at[m], points, e, x[m], a)
        h, k = S[0].relu(), right[m].long()
        s = h @ O[0].T
        gap, rival = (s.gather(1, k[:, None]) - s).scatter(1, k[:, None], th.inf).min(1)
        turn = th.einsum("pu,ipu->ip", (O[0, k] - O[0, rival]) * (h > 0), S[1:]) + th.einsum("ipu,pu->ip", O[1:, k] - O[1:, rival], h)
        R.WORK[0] += S.numel() + len(m) * (300 + 16 * 2 * q)
        rare.append(w[m] * th.exp(-(gap / (turn.norm(dim=0) + 1e-9)).pow(2) / 4).clamp(min=0.05))
        u = gap / (0.02 * s.std(1) + 1e-9)
        base = base + ((th.special.ndtr(u) + u * th.exp(-u * u / 2) * 0.1994711) @ w[m]).double()
    rare = th.cat(rare)
    cum = rare.double().cumsum(0)
    each, v, g = cum[-1] / POINTS, th.zeros(len(y), **dd), th.zeros(y.shape, **dd)
    for part, shift in enumerate(np.random.default_rng(0).random(parts)):
        p = th.searchsorted(cum, (shift + th.arange(POINTS, **dd)) * each).clamp(max=len(cum) - 1)
        S = _blend(C, at[p], points, e, x[p], a).flatten(1)
        z = th.cat([0 * y[:1], y[part::parts]])
        T, Y = terms(z).float(), th.cat([th.ones_like(z[:, :1]), z], 1).float() @ O.flatten(1)
        Z, gO, out = T @ S, th.zeros_like(Y), th.zeros(len(z), device=D)
        R.run("answer", len(z) * POINTS * 400, (-(-POINTS // 64), len(z)), 32, Z, np.int32(POINTS), Y, right[p], (w[p] * (each / rare[p])).float(), gO, out)
        R.WORK[0] += 2 * len(z) * S.numel() + len(z) * O.numel()
        v[part::parts] = out[1:].double() - out[0].double()
        _, one, two, pair = (Z @ S.T).double().split([1, q, q, len(C) - 1 - 2 * q], 1)
        slope = one + 2 * z * two + (gO @ O[1:].flatten(1).T).double()
        slope.index_add_(1, i, pair * z[:, j]).index_add_(1, j, pair * z[:, i])
        g[part::parts] = slope[1:]
    return v + base, g


# ---- F(y) = level + slope . y - 1/2 sum curve_k y_k^2 - sum_j height_j (sqrt(1 + (fold_j . y + place_j)^2) - sqrt(1 + place_j^2))

def answer(p, y):
    w, b, a, s, h, c = p
    t = y @ w.T + b
    r = (1 + t * t) ** 0.5
    return c + y @ s - y * y @ h / 2 - (r - (1 + b * b) ** 0.5) @ a, s - y * h - (a * t / r) @ w


def normal(z, F, y, v, g, H):
    """Half the squared miss, its gradient and its Gauss-Newton matrix (left in H) in all parameters z, mean over samples."""
    (n, q), d = y.shape, np.empty(len(z))
    f = kernel(__file__, "note_normal", (INT, INT, INT, F64, F64, F64, F64, F64, F64), *FLAGS, result=ctypes.c_double)(F, q, n, z, y, v, g, d, H)
    columns = 5 * F + 2 * q + 1
    R.WORK[0] += n * (F * (F + 1) * q * (q + 1) // 4 + (2 * F * q + columns) * columns)
    return f, d


PRIOR = 1e-4, 1e-4, 1e-2, 1e-9, 1e-3, 1e-9  # a small cost on size keeps far folds from going wild


def fitted(p, y, v, g, moving, steps):
    """Damped Gauss-Newton steps on the parts of p that are moving."""
    sizes, z, damp = [x.size for x in p], np.concatenate([x.ravel() for x in p]), 0.01
    free = np.flatnonzero(np.concatenate([np.full(n, i in moving) for i, n in enumerate(sizes)]))
    prior, all_, some = np.concatenate([np.full(n, q * q) for n, q in zip(sizes, PRIOR)]), np.diag_indices(len(z)), np.diag_indices(len(free))
    y, v, g = (np.ascontiguousarray(x) for x in (y, v, g))
    H, spare, K = np.empty((len(z), len(z))), np.empty((len(z), len(z))), np.empty((len(free), len(free)), order="F")  # kept, for fresh memory is slow

    def at(z, H):
        f, d = normal(z, len(p[1]), y, v, g, H)
        H[all_] += prior
        return f + (prior * z) @ z, d + prior * z

    f, d = at(z, H)
    for _ in range(steps):
        part = H if len(free) == len(z) else H[np.ix_(free, free)]
        scale = part.diagonal().copy()
        while damp < 1e9:
            K[:] = part
            K[some] = scale * (1 + damp) + 1e-10 * scale.max()
            R.WORK[0] += len(free) ** 3 // 6 + len(free) ** 2
            new = z.copy()
            new[free] -= scipy.linalg.lapack.dposv(K, d[free], overwrite_a=True)[1]
            got = at(new, spare)
            if got[0] < f:
                break
            damp *= 4
        else:
            break
        done = got[0] > (1 - 1e-4) * f
        z, (f, d), H, spare, damp = new, got, spare, H, max(damp / 3, 1e-9)
        if done:
            break
    return [x.reshape(q.shape) for x, q in zip(np.split(z, np.cumsum(sizes)[:-1]), p)]


# ---- A range coder. Every number follows a two-sided geometric law whose width is a sum of one part for each place along the axes named

TOP, WIDE, FAR = 1 << 16, 46, 1 << 15


def _law(width):
    s = 2 ** (width / 4 - 2)
    M = min(6000, int(12 * s) + 2)
    p = np.exp(-abs(np.arange(-M, M + 1)) / s)
    c = np.maximum(1, np.floor(p / p.sum() * (TOP - 2 * M - 1))).astype(int)
    c[M] += TOP - c.sum()
    return M, np.concatenate([[0], np.cumsum(c)])


LAWS = [_law(w) for w in range(WIDE)]
COST = np.full((WIDE, FAR), 1e6)  # bits of a number by its size, under every width
for _w, (_M, _c) in enumerate(LAWS):
    COST[_w, :_M + 1] = np.log2(TOP / np.diff(_c))[_M:]
_three = lambda z, axes: (np.array([*z.shape, *(1,) * (3 - z.ndim)], np.int32), np.array([a in axes for a in range(3)], np.int32))


def widths(z, axes):
    """The width of every number, and its parts."""
    n, use = _three(z, axes)
    base, part = np.zeros(1, np.int32), np.zeros(n.sum(), np.int32)
    kernel(__file__, "note_widths", (I32, I32, I32, F64, I32, I32), *FLAGS)(np.minimum(abs(z), FAR - 1).astype(np.int32).copy(), n, use, COST, base, part)
    parts = np.split(part, np.cumsum(n)[:-1])
    w = sum(p.reshape([-1 if b == a else 1 for b in range(3)]) for a, p in enumerate(parts)) + base[0]
    return np.clip(w, 0, WIDE - 1).reshape(z.shape), int(base[0]), [parts[a] for a in axes]


def items(z, axes):
    w, base, parts = widths(z, axes)
    return [(None, base, WIDE), *(x for p in parts for x in items(p, ())), (w, z)]


def bits(z, axes):
    return sum(np.log2(i[2]) if i[0] is None else COST[i[0], np.minimum(abs(i[1]), FAR - 1)].sum() for i in items(z, axes))


def near(x, axes, worth=0.12):
    """Whole numbers near x, a cheaper one where it is nearly as near."""
    out = np.zeros(x.size, np.int32)
    kernel(__file__, "note_near", (F64, I32, I32, F64, ctypes.c_double, I32), *FLAGS)(np.ascontiguousarray(x, float), *_three(x, axes), COST, worth, out)
    return out.reshape(x.shape).astype(int)


def encode(parts):
    """parts: arrays with the axes along which widths vary, or (None, number, limit)."""
    low, size, n = 0, 1 << 48, 0
    for i in (x for p in parts for x in ([p] if p[0] is None else items(*p))):
        for a, b, total in ([(int(i[1]), int(i[1]) + 1, i[2])] if i[0] is None else
                            [(int(LAWS[w][1][x + LAWS[w][0]]), int(LAWS[w][1][x + LAWS[w][0] + 1]), TOP) for w, x in zip(i[0].flat, i[1].flat)]):
            r = size // total
            low, size = low + a * r, (b - a) * r
            while size < 1 << 32:
                low, size, n = low << 8, size << 8, n + 1
    cut = size.bit_length() - 1
    return ((low + size - 1 >> cut) << cut).to_bytes(6 + n, "big").rstrip(b"\0")


class Reader:
    def __init__(self, data):
        self.data, self.at, self.code, self.size = data + bytes(8), 6, int.from_bytes((data + bytes(8))[:6], "big"), 1 << 48

    def take(self, cum, total):
        r = self.size // total
        i = int(np.searchsorted(cum, min(self.code // r, total - 1), side="right")) - 1
        self.code -= int(cum[i]) * r
        self.size = int(cum[i + 1] - cum[i]) * r
        while self.size < 1 << 32:
            self.code = self.code << 8 | (self.data[self.at] if self.at < len(self.data) else 0)
            self.size <<= 8
            self.at += 1
        return i

    def number(self, limit):
        return self.take(np.arange(limit + 1), limit)

    def array(self, shape, axes=()):
        w = self.number(WIDE) + sum(self.array(shape[a]).reshape([-1 if b == a else 1 for b in range(len(shape))]) for a in axes)
        shape = np.atleast_1d(shape)
        return np.array([self.take(LAWS[w][1], TOP) - LAWS[w][0] for w in np.broadcast_to(np.clip(w, 0, WIDE - 1), shape).flat]).reshape(shape)


# ---- The note

worth = lambda n: 2 ** (-n / 32 - 8)  # the step of accuracy that every rounding stands for


def directions(Z, Q):
    B = (Z @ (Q / 63).T).reshape(len(Z), -1)
    return B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)


def units(n, m):
    """Heights of the folds, and what a whole number stands for in their vectors and places, in curvatures and in slopes."""
    a = np.where(m < 64, 1.0, -1.0) * 2 ** (-(m % 64) / 4)
    return a, FINE * worth(n) / abs(a), FINE * worth(n)


def coded(n, Q, Z, m, w, b, h, s, level):
    return encode([(None, n, 512), (Q, ()), (Z, AXES), *((None, x, 128) for x in m), (w, AXES[:2]), (b, ()), (h, ()), (s, ()),
                   (None, round(level * 2**15), 1 << 16)])


def decoded(data):
    r = Reader(data)
    n, Q, Z, m = r.number(512), r.array((16, PATTERNS)), r.array((DIRECTIONS, 26, PATTERNS), AXES), np.array([r.number(128) for _ in range(FOLDS)])
    a, fold, step = units(n, m)
    w, b, h, s = r.array((FOLDS, DIRECTIONS), AXES[:2]) * fold[:, None], r.array(FOLDS) * fold, r.array(DIRECTIONS) * step, r.array(DIRECTIONS) * step
    return directions(Z, Q), [w, b, a, s, h, r.number(1 << 16) / 2**15], int((Z != 0).sum())


def read(data, d):
    """Accuracy of the copies W + sd d, from the bytes."""
    B, p, _ = decoded(data)
    return answer([th.as_tensor(np.atleast_1d(x), **dd) for x in p], d[:, 16:].double() @ th.as_tensor(B, **dd).T)[0]


def cost(data):
    """Forward passes an answer."""
    return (416 * PATTERNS + decoded(data)[2] + FOLDS * (DIRECTIONS + 2) + 3 * DIRECTIONS) / 2880


def shape(d, v, s, X):
    """The note but for its level, everything as whole numbers, from values v and slopes s at copies d.

    Directions are the principal axes of the slopes, as long as the slopes along them are large. Every number is rounded in steps worth the same
    accuracy, as small as the room allows."""
    d, v, s, X = (x.cpu().numpy() for x in (d, v, s, X))
    S, V = np.linalg.svd(s / SAMPLES**0.5, full_matrices=False)[1:]
    Y = (S[:, None] * (V @ X)).reshape(-1, 26, 16)
    Qi = np.rint(np.linalg.eigh(np.einsum("qij,qil->jl", Y, Y))[1][:, -PATTERNS:][:, ::-1] * 63).astype(int)
    Y, g = Y @ (Qi / 63) @ np.linalg.inv((Qi / 63).T @ (Qi / 63)), s @ X

    def data(Z):
        B = directions(Z, Qi)
        return d @ B.T, v, g @ B.T @ np.linalg.pinv(B @ B.T, hermitian=True)

    def start(y, s):
        z = y - y.mean(0)
        H = np.linalg.solve(z.T @ z + 1e-3 * SAMPLES * np.eye(DIRECTIONS), z.T @ (s - s.mean(0)))
        e, E = np.linalg.eigh((H + H.T) / 2)
        r, k = np.random.default_rng(0), min(FOLDS, DIRECTIONS)
        w, b, a = 0.1 * r.standard_normal((FOLDS, DIRECTIONS)), 0.1 * r.standard_normal(FOLDS), np.full(FOLDS, 1e-3)
        w[:k] += 0.5 * E.T[:k]
        a[:k] = np.maximum(-e[:k], 1e-6) * 2
        return [w, b, a, s.mean(0), 0 * e, v.max()[None]]

    height = lambda a: np.clip(np.rint(-4 * np.log2(np.maximum(abs(a), 1e-9))), 0, 63).astype(int) + 64 * (a < 0)

    def size(n, Z, p):
        m = height(p[2])
        _, fold, step = units(n, m)
        rest = np.rint(p[1] / fold), np.rint(p[4] / step), np.rint(p[3] / step)
        return (25 + 7 * FOLDS + bits(Qi, ()) + bits(Z, AXES) + bits(near(p[0] / fold[:, None], AXES[:2]), AXES[:2]) + sum(bits(x.astype(int), ()) for x in rest)) / 8

    x = data(np.rint(Y / worth(300)).astype(int))
    p = fitted(start(x[0], x[2]), *x, range(6), 30)
    for _ in range(3):
        low, high = 0, 511  # the finest step that fits
        while low < high:
            n = (low + high + 1) // 2
            low, high = (n, high) if size(n, near(Y / worth(n), AXES), p) <= BYTES - 2 else (low, n - 1)
        n = low
        Z = near(Y / worth(n), AXES)
        p = fitted(p, *data(Z), range(6), 8)
    while True:  # round one kind after another, what is not yet rounded makes up for it
        x, m = data(Z), height(p[2])
        a, fold, step = units(n, m)
        r = fitted([*p[:2], a, *p[3:]], *x, (0, 1, 3, 4, 5), 8)
        w = near(r[0] / fold[:, None], AXES[:2])
        r[0] = w * fold[:, None]
        r = fitted(r, *x, (1, 3, 4, 5), 8)
        b = np.rint(r[1] / fold).astype(int)
        r[1] = b * fold
        r = fitted(r, *x, (3, 4, 5), 4)
        h = np.rint(r[4] / step).astype(int)
        r[4] = h * step
        r = fitted(r, *x, (3, 5), 4)
        s = np.rint(r[3] / step).astype(int)
        r[3] = s * step
        r = fitted(r, *x, (5,), 4)
        if len(coded(n, Qi, Z, m, w, b, h, s, 0.5)) <= BYTES:
            return [n, Qi, Z, m, w, b, h, s], r[5].item()
        n -= 1
        Z = near(Y / worth(n), AXES)


def step(w, A, shift=0, B=R.MAIN):
    """From three places to the fine level."""
    return (R.by_lines(w, 6, B, shift) - R.by_places(w, 6, A, 3, shift)).mean().item()


def tilt(runs, B):
    """The step along the two strongest directions, as lines and squares: what it adds at any y, and its slopes."""
    zero, up, down = (th.tensor([step(runs[i], B[i], B=ROUGH) for i in k], **dd) for k in ((0,), (1, 2), (1 + DIRECTIONS, 2 + DIRECTIONS)))
    L, H = (up - down) / 2 / BEND, (up + down - 2 * zero) / BEND**2
    return lambda y: (y[:, :2] @ L + y[:, :2] ** 2 @ H / 2, th.nn.functional.pad(L + y[:, :2] * H, (0, y.shape[1] - 2)))


def level(W, sd, e, v, u):
    """What copies e have on average beyond the response v and the tilt u there: all weights instead of some directions, the fine level, and its smaller
    cells on a few orders. Every copy has its own orders and points."""
    up, steps, finer = [], [], []
    for k, w in enumerate((W + sd * e).float()):
        A = R.curves(w)
        up.append((R.read(w, A, salt=k)[0] - v[k]).item())
        if k % 12 < 3:
            steps.append(step(w, A[0], k) - u[k].item())
        if k % 12 < 2:
            lines = lambda B: R.by_lines(w, 5, B, k).mean().item()
            finer.append(lines(R.DEEP) + lines(R.THIRD) - 2 * lines(R.MAIN))
    return np.mean(up) + np.mean(steps) + np.mean(finer)


@th.no_grad()
def write(W, sd):
    X = explore(W, sd)
    runs = (W + sd * th.nn.functional.pad(grid() @ X, (16, 0))).float()
    B, d, e = R.curves(runs), cloud(SAMPLES, 3)[:, 16:], cloud(24, 9)
    y = th.cat([d, e[:, 16:].repeat_interleave(4, 0)]) @ X.T
    v, g = response(W, sd, X, B, y)
    u, h = tilt(runs, B)(y)
    rest, c = shape(d, (v + u)[:SAMPLES], (g + h)[:SAMPLES], X)
    return coded(*rest, c + level(W, sd, e, v[SAMPLES:].view(24, 4).mean(1), u[SAMPLES::4]))


def grade(data, W, sd, seed=0, copies=1024, n=2**22):
    """Bias, spread left and worth in sampled inputs of a note on fresh copies, against their true accuracy on n inputs."""
    from az import herd

    d = th.randn(copies, 432, generator=th.Generator(device=D).manual_seed(seed), device=D)
    y = th.as_tensor(herd.accuracy(W + sd * d, n, seed), **dd)
    e = read(data, d) - y
    return e.mean().item(), e.std().item(), ((y * (1 - y)).mean() / (e * e).mean()).item()


if __name__ == "__main__":
    import sys
    import time

    from az import model

    for name in sys.argv[1:] or ["example"]:
        W, t = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]), **dd).float(), time.time()
        data, work = R.counted(write, W, 0.002)
        t = time.time() - t
        print("%s: %d bytes for %.2e passes in %.1fs, %.2f passes an answer, bias %+.4f, spread left %.4f, worth %.0f inputs" % (name, len(data), work, t, cost(data), *grade(data, W, 0.002)))
