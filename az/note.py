"""A note of at most 1,728 bytes on a network W that gives the accuracy of W + d for any small change d in 2.4 forward passes, written in 3 s.

It comes from the weights alone, no input is run and nothing is fitted to a truth. Changes of the 16 input weights hardly matter and are ignored. What it says
and how well it holds is in research/angles/note.md.
python -m az.note NAME writes one for ARC's network NAME and grades it at four noise levels.

1. The calculation (reading.py) gives the accuracy of COPIES noisy copies and its slopes in all weights, at noise levels from LOW to HIGH.
2. The principal axes of the slopes are the DIRECTIONS along which a copy's weights matter. d has the numbers y along them.
3. Folds and curvatures are fitted to values and slopes, rounded to whole numbers and coded:

   accuracy = .1 + 1 / (2 sqrt(-F))
   F = level + slope . y - sum_k curve_k y_k^2 / 2 - sum_j height_j (sqrt(1 + (fold_j . y + place_j)^2) - sqrt(1 + place_j^2)) - rest_1 m / 2 - rest_2 (sqrt(1 + m) - 1)

with m = mean(d^2), for what lies outside the directions.

Damage adds up in F, and accuracy falls to chance as it grows. Near .9 a step of F is a step of accuracy.
"""
import ctypes

import numpy as np
import scipy.linalg
import torch as th

from az import reading as R
from az.native import F64, I32, INT, kernel

D = R.D
COPIES, LOW, HIGH, UNIT, CLEAN = 2048, 4e-4, 4.8e-3, 0.002, 64  # changes count in UNITs, and W itself as CLEAN copies
DIRECTIONS, FOLDS, PATTERNS, FINE = 16, 32, 10, 4.0
BYTES, ANSWER, BUDGET, FITTING = 1728, 2.5, 1.45e8, 1e4  # room, and passes to answer, to write and to fit a copy. A dear network gets fewer copies
AXES = 0, 1, 2
FLAGS = "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-fopenmp"


# ---- F in the numbers y, and its fit. Parameters are folds, places, heights, slope, curve, rest and level, one after another

SIZES = FOLDS * DIRECTIONS, FOLDS, FOLDS, DIRECTIONS, DIRECTIONS, 2, 1
ENDS = np.cumsum((0, *SIZES))
PRIOR = np.repeat((1e-8, 1e-8, 1e-6, 0, 0, 0, 0), SIZES)  # a small cost on size keeps far folds from going wild
FOLD, PLACE, HEIGHT, SLOPE, CURVE, REST, LEVEL = (slice(*x) for x in zip(ENDS, ENDS[1:]))
rest = lambda d, stack: stack([(d * d).mean(1), 2 * (1 + (d * d).mean(1)) ** 0.5 - 2], 1)
accuracy = lambda F: 0.1 + 0.5 * (-F.clip(max=-0.3087)) ** -0.5


def normal(z, data, H):
    """The squared miss, half its gradient and its Gauss-Newton matrix (left in H) in all parameters z, means over samples."""
    F, q, n, d, up = FOLDS, DIRECTIONS, len(data[0]), np.empty(len(z)), lambda x, k: -(-x // k) * k  # products run in tiles of 8 x 24
    one, two = 2 * F + 2 * q + 3, 3 * F + q + 1
    R.WORK.add_(n * (up(F * (F + 1) // 2, 8) * up(q * (q + 1) // 2, 24) + (up(F * q, 8) + up(one, 8)) * up(one, 24) + (up(F * q, 8) + up(two, 8)) * up(two, 24)
                     + 9 * F * q + 3 * F * (F + 1) + q * q + 30 * F + 10 * q) + 4 * len(z) ** 2)
    return kernel(__file__, "note_normal", (INT, INT, INT, INT, *(F64,) * 9), *FLAGS, result=ctypes.c_double)(F, q, 2, n, z, *data, d, H), d


def fitted(z, data, moving, steps, least=0, enough=1e-4):
    """Damped Gauss-Newton steps on the slices of z that are moving."""
    free, every = np.concatenate([np.arange(len(z))[i] for i in moving]), np.diag_indices(len(z))
    H, spare, K, some = np.empty((len(z),) * 2), np.empty((len(z),) * 2), np.empty((len(free),) * 2, order="F"), np.diag_indices(len(free))  # kept, for fresh memory is slow

    def at(z, H):
        f, d = normal(z, data, H)
        H[every] += PRIOR
        return f + (PRIOR * z) @ z, d + PRIOR * z

    (f, d), damp = at(z, H), 1e-2
    for step in range(steps):
        part = H if len(free) == len(z) else H[np.ix_(free, free)]
        scale = part.diagonal().copy()
        while damp < 1e8:
            K[:] = part
            K[some] += damp * scale + 1e-12 * scale.max()
            R.WORK.add_(len(free) ** 3 // 6 + len(free) ** 2)
            new = z.copy()
            new[free] -= scipy.linalg.lapack.dposv(K, d[free], overwrite_a=True)[1]
            got = at(new, spare)
            if got[0] < f:
                break
            damp *= 4
        else:
            break
        done = step >= least and got[0] > (1 - enough) * f
        z, (f, d), H, spare, damp = new, got, spare, H, max(damp / 4, 1e-9)
        if done:
            break
    return z


def start(y, _, v, s, one, two):
    """Two folds along every axis of the curvature that the slopes show, a sharp one and a wide one, a little off each."""
    r, long = np.random.default_rng(0), (y * y).mean() ** 0.5
    R.WORK.add_(2 * y.size * DIRECTIONS + 20 * DIRECTIONS**3)
    G = (two[:, None] * y).T @ y
    H = np.linalg.solve(G + 1e-3 * G.trace() / DIRECTIONS * np.eye(DIRECTIONS), (two[:, None] * y).T @ s)
    e, E = np.linalg.eigh((H + H.T) / 2)
    w = np.concatenate([1.5 * E.T, 0.5 * E.T]) / long + 0.3 / DIRECTIONS**0.5 / long * r.standard_normal((FOLDS, DIRECTIONS))
    a = np.concatenate([-e, -e / 2]) * long**2
    return np.concatenate([w.ravel(), 0.1 * r.standard_normal(FOLDS), a.clip(1e-5, 0.3), two @ s / two.sum(), 0 * e, [0, 0, v.max()]])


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
    """Whole numbers near x, a cheaper one where it is nearly as near, within what the laws reach."""
    out = np.zeros(x.size, np.int32)
    R.WORK.add_(12 * x.size)
    kernel(__file__, "note_near", (F64, I32, I32, F64, ctypes.c_double, I32), *FLAGS)(np.ascontiguousarray(x, float).clip(-6000, 6000), *_three(x, axes), COST, worth, out)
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

grain = lambda n: 2 ** (-n / 32 - 4)  # the step of F that every rounding stands for
most = lambda x: np.clip(np.rint(x), -6000, 6000).astype(int)
coarse = lambda a: np.clip(np.rint(-4 * np.log2(np.maximum(abs(a), 1e-9) / 16)), 0, 63).astype(int) + 64 * (a < 0)


def directions(Z, Q):
    B = (Z @ (Q / 63).T).reshape(len(Z), -1)
    return B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)


def units(n, m):
    """Heights of the folds, and what a whole number stands for in their vectors and places, and in slopes and curvatures."""
    a = np.where(m < 64, 1.0, -1.0) * 2 ** (4 - m % 64 / 4)
    return a, FINE * grain(n) / abs(a), FINE * grain(n)


def coded(n, Q, Z, m, w, b, h, s, level):
    return encode([(None, n, 1024), (Q, ()), (Z, AXES), *((None, x, 128) for x in m), (w, AXES[:2]), (b >> 6, ()), *((None, x & 63, 64) for x in b),
                   (h, ()), (s, ()), (None, round(level * 2**16), 1 << 16)])


def decoded(data):
    """Directions, parameters and the whole numbers of the directions."""
    r = Reader(data)
    n, Q, Z, m = r.number(1024), r.array((16, PATTERNS)), r.array((DIRECTIONS, 26, PATTERNS), AXES), np.array([r.number(128) for _ in range(FOLDS)])
    a, fold, step = units(n, m)
    w, b = r.array((FOLDS, DIRECTIONS), AXES[:2]) * fold[:, None], r.array(FOLDS) * 64
    b = (b + [r.number(64) for _ in range(FOLDS)]) * fold
    h, s, level = r.array(DIRECTIONS + 2) * step, r.array(DIRECTIONS) * step, r.number(1 << 16) / 2**16
    return directions(Z, Q), np.concatenate([w.ravel(), b, a, s, h, [-0.25 / (level - 0.1) ** 2]]), Z


def read(data, d):
    """Accuracy of the copies W + d (copies, 432), from the bytes."""
    B, z, _ = decoded(data)
    d, B, z = d[:, 16:].double() / UNIT, th.as_tensor(B, device=d.device), th.as_tensor(z, device=d.device)
    y, b = d @ B.T, z[PLACE]
    t = y @ z[FOLD].view(FOLDS, -1).T + b
    return accuracy(z[LEVEL] + y @ z[SLOPE] - y * y @ z[CURVE] / 2 - rest(d, th.stack) @ z[REST] / 2 - ((1 + t * t).sqrt() - (1 + b * b).sqrt()) @ z[HEIGHT])


answering = lambda Z: (416 * PATTERNS + np.count_nonzero(Z) + FOLDS * (DIRECTIONS + 3) + 3 * DIRECTIONS + 416 + 8) / 2880  # passes


def cost(data):
    """Forward passes an answer."""
    return answering(decoded(data)[2])


def shape(d, v, s, sd, level):
    """The bytes, from values v and slopes s at copies d with noise sd, all in UNITs.

    Directions are the principal axes of the slopes, as long as the slopes along them are large. Every number is rounded in steps worth the same F, as
    small as the room allows."""
    octave, near_, at = np.log2(sd), np.arange(-2, 2), np.append(np.arange(len(d)), 0)
    spread = [v[abs(octave - k) <= 0.5].var() for k in near_]
    weight = 3 ** np.maximum(1 - abs(octave), 0) / np.exp(np.interp(octave, near_, np.log(spread)))  # each noise level counts by the spread of its values, UNIT three times
    weight = np.append(weight, CLEAN * weight[octave < -1.7].mean()) / weight.mean()
    real = np.append(np.ones(len(d)), 0)[:, None]
    d, v, s = d[at] * real, np.append(v, level).clip(0.15, 0.999), s[at] * real
    steep = 0.5 * (v - 0.1) ** -3  # of F in the accuracy
    F, s, one = -0.25 * (v - 0.1) ** -2, s * steep[:, None], weight / steep**2
    two = one * np.append(sd, 0) ** 2
    e, V = np.linalg.eigh((s * two[:, None]).T @ s / len(d))
    Y = (e[:-DIRECTIONS - 1:-1, None] ** 0.5 * V[:, :-DIRECTIONS - 1:-1].T).reshape(-1, 26, 16)
    Q = np.rint(np.linalg.eigh(np.einsum("qij,qil->jl", Y, Y))[1][:, -PATTERNS:][:, ::-1] * 63).astype(int)
    Y = Y @ (Q / 63) @ np.linalg.inv((Q / 63).T @ (Q / 63))
    R.WORK.add_(len(d) * (416 * 416 + 4 * 416) + 10 * 416**3 + 10 * 16**3 + DIRECTIONS * 416 * (16 + 2 * PATTERNS))

    def data(Z):
        B = directions(Z, Q)
        R.WORK.add_(2 * len(d) * 416 * DIRECTIONS + len(d) * DIRECTIONS**2)
        return [np.ascontiguousarray(x) for x in (d @ B.T, rest(d, np.stack), F, s @ B.T @ np.linalg.pinv(B @ B.T, hermitian=True), one, two)]

    def size(n, Z, z):
        _, fold, step = units(n, coarse(z[HEIGHT]))
        w = near(z[FOLD].reshape(FOLDS, -1) / fold[:, None], AXES[:2])
        return (26 + 13 * FOLDS + bits(Q, ()) + bits(Z, AXES) + bits(w, AXES[:2]) + sum(bits(x, ()) for x in (most(z[PLACE] / fold / 64), most(z[CURVE.start:REST.stop] / step), most(z[SLOPE] / step)))) / 8

    every = FOLD, PLACE, HEIGHT, SLOPE, CURVE, REST, LEVEL
    x = data(np.rint(Y / grain(400)).astype(int))
    z = fitted(start(*x), x, every, 40, 10, 3e-4)
    for _ in range(2):
        low, high = 0, 1023  # the finest step that fits
        while low < high:
            n = (low + high + 1) // 2
            low, high = (n, high) if size(n, near(Y / grain(n), AXES), z) <= BYTES - 3 else (low, n - 1)
        n = low
        Z = near(Y / grain(n), AXES)
        z = fitted(z, data(Z), every, 8)
    while True:  # round one kind after another, what is not yet rounded makes up for it
        x, m, r = data(Z), coarse(z[HEIGHT]), z.copy()
        r[HEIGHT], fold, step = units(n, m)
        r = fitted(r, x, (FOLD, PLACE, SLOPE, CURVE, REST, LEVEL), 8)
        w = near(r[FOLD].reshape(FOLDS, -1) / fold[:, None], AXES[:2])
        r[FOLD] = (w * fold[:, None]).ravel()
        r = fitted(r, x, (PLACE, SLOPE, CURVE, REST, LEVEL), 6)
        b = np.rint(r[PLACE] / fold).clip(-384000, 383999).astype(int)
        r[PLACE] = b * fold
        r = fitted(r, x, (SLOPE, CURVE, REST, LEVEL), 4)
        h = most(r[CURVE.start:REST.stop] / step)
        r[CURVE.start:REST.stop] = h * step
        r = fitted(r, x, (SLOPE, LEVEL), 3)
        slope = most(r[SLOPE] / step)
        r[SLOPE] = slope * step
        r = fitted(r, x, (LEVEL,), 3)
        out = coded(n, Q, Z, m, w, b, h, slope, accuracy(r[LEVEL])[0])
        if len(out) <= BYTES and answering(Z) <= ANSWER:
            return out
        n -= 2
        Z = near(Y / grain(n), AXES)


@th.no_grad()
def write(W):
    C, start = R.counted(R.Copies, W)
    sd = LOW * (HIGH / LOW) ** ((th.arange(COPIES, device=D) * (5**0.5 - 1) / 2) % 1)
    d = th.randn(COPIES, 432, generator=th.Generator(device=D).manual_seed(0), device=D) * sd[:, None]
    d[:, :16] = 0  # the input weights hardly matter
    which, few = np.random.default_rng(0).permutation(COPIES) % len(C.ends), 64
    some, work = R.counted(C, d[:few], which[:few])
    n = min(COPIES, int((BUDGET - start) / (work / few + FITTING)))
    v, s = (th.cat(x) for x in zip(some, C(d[few:n], which[few:n])))
    R.WORK.add_(4 * d.numel())
    return shape(*(x.double().cpu().numpy() for x in (d[:n, 16:] / UNIT, C.level + v, s[:, 16:] * UNIT, sd[:n] / UNIT)), C.level)


def grade(data, W, sd, seed=0, copies=1024, n=2**22):
    """Bias, spread left and worth in sampled inputs of a note on fresh copies, against their true accuracy on n inputs."""
    from az import herd

    d = th.randn(copies, 432, generator=th.Generator(device=D).manual_seed(seed), device=D) * sd
    y = th.as_tensor(herd.accuracy(W + d, n, seed), dtype=th.double, device=D)
    e = read(data, d) - y
    return e.mean().item(), e.std().item(), ((y * (1 - y)).mean() / (e * e).mean()).item()


if __name__ == "__main__":
    import sys
    import time

    from az import model

    for name in sys.argv[1:] or ["example"]:
        W, t = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]), device=D).float(), time.time()
        data, work = R.counted(write, W)
        print(f"{name}: {len(data)} bytes for {work:.2e} passes in {time.time() - t:.1f} s, {cost(data):.2f} passes an answer")
        for sd in (0.0005, 0.001, 0.002, 0.004):
            print("  noise %.4f: bias %+.5f, spread left %.5f, worth %.0f inputs" % (sd, *grade(data, W, sd)))
