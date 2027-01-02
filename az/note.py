"""A note of at most 1,728 bytes on a network W that gives the accuracy of W + d for any small change d of its 432 weights with 16 directions and 32 folds.

The comparison here runs changed copies. az.advice uses the same code for a note without runs. What it says and how well it holds is in notes/advice.md.

1. The calculation (reading.py) gives the accuracy of COPIES noisy copies and its slopes in all weights, at noise levels from LOW to HIGH. Each sees one of SETS sets of
   LINES and counts its change from W there.
2. The principal axes of the slopes are the DIRECTIONS along which a copy's weights matter. d has the numbers y along them. A direction says for each of 26 receivers, the
   units and the answers, how much of every one of PATTERNS patterns of its senders it takes. Senders are the units one input before and, for a unit, the input itself.
3. Folds and curvatures are fitted to values and slopes, rounded to whole numbers and coded:

   accuracy = .1 + 1 / (2 sqrt(-F))
   F = level + slope . y - sum_k curve_k y_k^2 / 2 - sum_j height_j (sqrt(1 + (fold_j . y + place_j)^2) - sqrt(1 + place_j^2))
       - rest_1 m / 2 - rest_2 (sqrt(1 + m) - 1) - rest_3 (sqrt(1 + 16 m) - 1) / 16 + grow_1 g + grow_2 g^2 / 2 + lean . a

g is how far d only makes the recurrent weights of W grow, and m the size of what else it does to them, for what lies outside the directions. Both are taken in the
patterns. a are the changes of the 16 input weights. grow and lean are what directions and folds, made for noise on all weights, miss along these two at W itself. A
network has no constants, so a gain of its input weights changes nothing and is taken out of d first.

Damage adds up in F, and accuracy falls to chance as it grows. Near .9 a step of F is a step of accuracy.
"""
import ctypes

import numpy as np
import scipy.linalg
import torch as th

from az import reading as R
from az.native import F64, I32, INT, kernel

D = R.D
COPIES, SETS, LINES, LOW, HIGH, UNIT, CLEAN = 4096, 128, 2**12, 3.3e-4, 4.8e-3, 0.002, 1024  # changes count in UNITs, and W itself as CLEAN copies
DIRECTIONS, FOLDS, PATTERNS, FINE, GROW, LEAN = 16, 32, 10, 4.0, 2.0 ** -np.array([17, 20]), 2.0**-17  # GROW and LEAN are the steps of grow and lean
GROWN = np.array([10.0, -10.0])  # how far along themselves the recurrent weights of W go for two readings, in UNITs
BYTES, ANSWER, BUDGET, FITTING = 1728, 2.5, 1.45e8, 7e3  # room, and passes to answer, to write and to fit a copy. A dear network gets fewer copies
AXES = 0, 1, 2
_grid = np.block([[np.arange(16, 272).reshape(16, 16), np.arange(16)[:, None]], [np.arange(272, 432).reshape(10, 16), np.full((10, 1), -1)]]).ravel()  # weights by receiver and sender
KEEP = np.flatnonzero(_grid >= 0)  # an answer has no input
ORDER = _grid[KEEP]
INPUT, UNITS = np.flatnonzero(KEEP % 17 == 16), np.flatnonzero((KEEP < 16 * 17) & (KEEP % 17 < 16))  # weights from the input, and from unit to unit
INPUT_SCALE = 4.0  # input weights matter less and are kept finer
SCALE = np.where(KEEP % 17 == 16, INPUT_SCALE, 1.0)
FLAGS = "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-fopenmp"


# ---- F in the numbers y, and its fit. Parameters are folds, places, heights, slope, curve, rest and level, one after another

SIZES = FOLDS * DIRECTIONS, FOLDS, FOLDS, DIRECTIONS, DIRECTIONS, 3, 1
ENDS = np.cumsum((0, *SIZES))
PRIOR = np.repeat((1e-8, 1e-8, 1e-6, 0, 0, 0, 0), SIZES)  # a small cost on size keeps far folds from going wild
FOLD, PLACE, HEIGHT, SLOPE, CURVE, REST, LEVEL = (slice(*x) for x in zip(ENDS, ENDS[1:]))
accuracy = lambda F: 0.1 + 0.5 * (-F.clip(max=-0.3087)) ** -0.5
sizes = lambda m: (np.stack if isinstance(m, np.ndarray) else th.stack)([m, 2 * (1 + m) ** 0.5 - 2, (1 + 16 * m) ** 0.5 / 8 - 1 / 8], 1)


def normal(z, data, H):
    """The squared miss, half its gradient and its Gauss-Newton matrix (left in H) in all parameters z, means over samples."""
    F, q, n, d, up = FOLDS, DIRECTIONS, len(data[0]), np.empty(len(z)), lambda x, k: -(-x // k) * k  # products run in tiles of 8 x 24
    one, two = 2 * F + 2 * q + 4, 3 * F + q + 1
    R.WORK.add_(n * (up(F * (F + 1) // 2, 8) * up(q * (q + 1) // 2, 24) + (up(F * q, 8) + up(one, 8)) * up(one, 24) + (up(F * q, 8) + up(two, 8)) * up(two, 24)
                     + 9 * F * q + 5 * F * (F + 1) // 2 + q * (q + 1) // 2 + 22 * F + 14 * q + 22) + 3 * len(z) ** 2)
    return kernel(__file__, "note_normal", (INT, INT, INT, INT, *(F64,) * 9), *FLAGS, result=ctypes.c_double)(F, q, 3, n, z, *data, d, H), d


def fitted(z, data, moving, tries, least=0, enough=1e-4):
    """Damped Gauss-Newton steps on the slices of z that are moving, for a number of evaluations at most."""
    free = np.concatenate([np.arange(len(z))[i] for i in moving])
    H, spare, K = (np.empty((n, n), order="F") for n in (len(z), len(z), len(free)))  # kept, for fresh memory is slow

    def at(z, H):
        f, d = normal(z, data, H.T)
        H[np.diag_indices(len(z))] += PRIOR
        return f + (PRIOR * z) @ z, d + PRIOR * z

    (f, d), damp, rise = at(z, H), 1e-2, 2
    for step in range(tries - 1):
        K[:] = H if len(free) == len(z) else H[np.ix_(free, free)]
        pull = damp * K.diagonal() + 1e-12 * K.diagonal().max()
        K[np.diag_indices(len(free))] += pull
        R.WORK.add_(len(free) ** 3 // 6 + len(free) ** 2)
        move, new = -scipy.linalg.lapack.dposv(K, d[free], overwrite_a=True)[1], z.copy()
        new[free] += move
        got = at(new, spare)
        gain = (f - got[0]) / (move @ (pull * move - d[free]))  # over what the matrix promised
        if gain > 0:
            done = step >= least and got[0] > (1 - enough) * f
            z, (f, d), H, spare, damp, rise = new, got, spare, H, damp * max(1 / 3, 1 - (2 * gain - 1) ** 3), 2
            if done:
                break
        else:
            damp, rise = damp * rise, 2 * rise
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
    return np.concatenate([w.ravel(), 0.1 * r.standard_normal(FOLDS), a.clip(1e-5, 0.3), two @ s / two.sum(), 0 * e, [0, 0, 0, v.max()]])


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
        i = min(self.code // r, total - 1)
        if cum is None:
            self.code -= i * r
            self.size = r
        else:
            i = int(np.searchsorted(cum, i, side="right")) - 1
            self.code -= int(cum[i]) * r
            self.size = int(cum[i + 1] - cum[i]) * r
        while self.size < 1 << 32:
            self.code = self.code << 8 | (self.data[self.at] if self.at < len(self.data) else 0)
            self.size <<= 8
            self.at += 1
        return i

    def number(self, limit):
        return self.take(None, limit)

    def array(self, shape, axes=()):
        w = self.number(WIDE) + sum(self.array(shape[a]).reshape([-1 if b == a else 1 for b in range(len(shape))]) for a in axes)
        shape = np.atleast_1d(shape)
        return np.array([self.take(LAWS[w][1], TOP) - LAWS[w][0] for w in np.broadcast_to(np.clip(w, 0, WIDE - 1), shape).flat]).reshape(shape)


# ---- The note

grain = lambda n: 2 ** (-n / 32 - 4)  # the step of F that every rounding stands for
most = lambda x: np.clip(np.rint(x), -6000, 6000).astype(int)
coarse = lambda a: np.clip(np.rint(-4 * np.log2(np.maximum(abs(a), 1e-9) / 16)), 0, 63).astype(int) + 64 * (a < 0)


def directions(Z, Q):
    B = (Z @ (Q / 63).T).reshape(len(Z), -1)[:, KEEP] / SCALE
    return B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)


def settled(d, W):
    """Changes d without the gain of the input weights."""
    a = W[INPUT] / (W[INPUT] ** 2).sum() ** 0.5
    d = d + 0
    d[:, INPUT] -= (d[:, INPUT] @ a)[:, None] * a
    return d


def growth(d, W, Q):
    """g and m of changes d. W and Q are arrays like d, here in numpy and in torch."""
    w, x = W[UNITS].reshape(16, 16) @ Q[:16], d[:, UNITS].reshape(-1, 16, 16) @ Q[:16]
    return gain_and_size(w, x)


def gain_and_size(w, x):
    g = (x * w).sum((1, 2)) / (w * w).sum() ** 0.5
    return g, ((x * x).sum((1, 2)) - g * g) / 256


def units(n, m):
    """Heights of the folds, and what a whole number stands for in their vectors and places, and in slopes and curvatures."""
    a = np.where(m < 64, 1.0, -1.0) * 2 ** (4 - m % 64 / 4)
    return a, FINE * grain(n) / abs(a), FINE * grain(n)


def coded(n, Q, Z, m, w, b, h, s, grow, lean, level):
    return encode([(None, n, 1024), (Q, ()), (Z, AXES), *((None, x, 128) for x in m), (w, AXES[:2]), (b >> 6, ()), *((None, x & 63, 64) for x in b),
                   (h, ()), (s, ()), *((x[None], ()) for x in grow), (lean, ()), (None, round(level * 2**16), 1 << 16)])


def decoded(data):
    """Patterns, directions in their whole numbers, parameters, grow and lean."""
    r = Reader(data)
    n, Q, Z, m = r.number(1024), r.array((17, PATTERNS)), r.array((DIRECTIONS, 26, PATTERNS), AXES), np.array([r.number(128) for _ in range(FOLDS)])
    a, fold, step = units(n, m)
    w, b = r.array((FOLDS, DIRECTIONS), AXES[:2]) * fold[:, None], r.array(FOLDS) * 64
    b = (b + [r.number(64) for _ in range(FOLDS)]) * fold
    h, s, grow, lean, level = r.array(DIRECTIONS + 3) * step, r.array(DIRECTIONS) * step, np.concatenate([r.array(1), r.array(1)]) * GROW, r.array(16) * LEAN, r.number(1 << 16) / 2**16
    return Q, Z, np.concatenate([w.ravel(), b, a, s, h, [-0.25 / (level - 0.1) ** 2]]), grow, lean


def projection(Z, Q):
    """Nonzero coefficients of each direction, normalized in the original weight space using the Gram matrix of the patterns."""
    row, col = np.nonzero(Z.reshape(-1, PATTERNS))
    k, sender = row // 26, (row % 26) * PATTERNS + col
    z = Z.reshape(-1, PATTERNS)[row, col]
    gram = (Q[:16].T @ Q[:16])[col]
    units = row % 26 < 16
    gram[units] += (np.outer(Q[16], Q[16]) / INPUT_SCALE**2)[col[units]]
    product = np.zeros((26 * DIRECTIONS, PATTERNS))
    np.add.at(product, row, z[:, None] * gram)
    norm = np.sqrt(np.bincount(k, z * product[row, col], minlength=DIRECTIONS).clip(min=1e-18))
    return k, sender, z / norm[k]


def read(data, W, d, level=None):
    """Accuracy after each change d (changes, 432). Only the nonzero coefficients of the advice act on the changes."""
    Q, Z, z, grow, lean = decoded(data)
    if level is not None:
        z[LEVEL] = -0.25 / (level - 0.1) ** 2
    Q = Q / 63
    k, sender, coeff, Q, z, lean = (th.as_tensor(x, device=d.device) for x in (*projection(Z, Q), Q, z, lean))
    W, d = W.reshape(-1).double(), d.double()
    a = W[:16] / W[:16].norm()
    x = d[:, :16] / UNIT
    x -= (x @ a)[:, None] * a
    drives = d[:, 16:].reshape(-1, 26, 16) @ (Q[:16] / UNIT)
    g, m = gain_and_size(W[16:272].reshape(16, 16) @ Q[:16], drives[:, :16])
    drives[:, :16] += x[:, :, None] * (Q[16] / INPUT_SCALE)
    y = d.new_zeros(len(d), DIRECTIONS).index_add_(1, k, drives.flatten(1)[:, sender] * coeff)
    b = z[PLACE]
    t = y @ z[FOLD].view(FOLDS, -1).T + b
    # Range decoding, Gram matrix, norms, recurrent drive of W and the projection of each change.
    R.WORK.add_(4 * 5500 + 18 * PATTERNS**2 + (PATTERNS + 2) * len(k) + 272 * PATTERNS + 2400 + len(d) * products(len(k)))
    return accuracy(z[LEVEL] + y @ z[SLOPE] - y * y @ z[CURVE] / 2 - sizes(m) @ z[REST] / 2 - ((1 + t * t).sqrt() - (1 + b * b).sqrt()) @ z[HEIGHT] + (grow[0] + grow[1] * g / 2) * g + x @ lean)


def products(nonzero):
    return 48 + 432 * PATTERNS + 32 * PATTERNS + 3 + nonzero + FOLDS * (DIRECTIONS + 3) + 3 * DIRECTIONS + 32


def answering(Z):
    return products(np.count_nonzero(Z)) / 2880


def cost(data):
    """Passes a change after decoding."""
    return answering(decoded(data)[1])


def shape(W, d, v, s, sd, level, local, grown, room=BYTES):
    """The bytes, from values v and slopes s at copies d of W with noise sd, level and slopes at W itself, and values where its recurrent weights have GROWN, all in UNITs,
    weights in ORDER.

    Directions are the principal axes of the slopes, as long as the slopes along them are large. Every number is rounded in steps worth the same F, as
    small as the room allows."""
    octave, near_, at = np.log2(sd), np.arange(-2, 2), np.append(np.arange(len(d)), 0)
    spread = [v[abs(octave - k) <= 0.5].var() for k in near_]
    weight = 4 ** np.maximum(1 - abs(octave), 0) / np.exp(np.interp(octave, near_, np.log(spread)))  # each noise level counts by the spread of its values, UNIT four times
    weight = np.append(weight, CLEAN * weight[octave < -1.7].mean()) / weight.mean()
    real = np.append(np.ones(len(d)), 0)[:, None]
    d, v, s = settled(d, W)[at] * real, np.append(v, level).clip(0.15, 0.999), s[at] * real
    steep = 0.5 * (v - 0.1) ** -3  # of F in the accuracy
    F, s, one = -0.25 * (v - 0.1) ** -2, s * steep[:, None], weight / steep**2
    two = one * np.append(sd, 0) ** 2
    e, V = np.linalg.eigh((s * two[:, None]).T @ s / len(d) * SCALE[:, None] * SCALE)
    Y = np.zeros((DIRECTIONS, 26 * 17))
    Y[:, KEEP] = e[:-DIRECTIONS - 1:-1, None] ** 0.5 * V[:, :-DIRECTIONS - 1:-1].T
    Y = Y.reshape(-1, 26, 17)
    Q = np.rint(np.linalg.eigh(np.einsum("qij,qil->jl", Y, Y))[1][:, -PATTERNS:][:, ::-1] * 63).astype(int)
    Y = np.concatenate([y @ np.linalg.pinv(q / 63).T for y, q in ((Y[:, :16], Q), (Y[:, 16:, :16], Q[:16]))], 1)
    g, m = growth(d, W, Q / 63)
    along = np.zeros(432)  # the slope of g in d
    along[UNITS] = (lambda w: w / np.linalg.norm(w) @ (Q[:16] / 63).T)(W[UNITS].reshape(16, 16) @ Q[:16]).ravel()
    gain = np.where(np.isin(np.arange(432), UNITS), W, 0) / np.linalg.norm(W[UNITS])
    R.WORK.add_(len(d) * (432 * 432 + 4 * 432 + 272 * PATTERNS + 64 + 32 * PATTERNS) + 12 * 432**3 + 30 * 17**3 + DIRECTIONS * 432 * (17 + 2 * PATTERNS) + 544 * PATTERNS)

    def data(Z):
        """What the fit sees with these directions, less the slope along g that they leave, by g."""
        B = directions(Z, Q)
        back = np.linalg.pinv(B @ B.T, hermitian=True)
        out = along - along @ B.T @ back @ B
        line = np.stack([np.ones(len(d)), g], 1)
        grow = np.linalg.solve((line * two[:, None]).T @ line, (line * two[:, None]).T @ (s @ out) / (out @ out))
        slope, rise = line @ grow, line @ (grow / (1, 2)) * g
        R.WORK.add_(2 * len(d) * 432 * DIRECTIONS + len(d) * (DIRECTIONS**2 + 450 + DIRECTIONS) + 4 * 432 * DIRECTIONS + 20 * DIRECTIONS**3)
        return [np.ascontiguousarray(x) for x in (d @ B.T, sizes(m), F - rise, (s @ B.T - slope[:, None] * (along @ B.T)) @ back, one, two)]

    def here(Z, z):
        """What directions, folds and curvatures miss at W itself: the slopes in the input weights, and slope and curvature as the recurrent weights grow."""
        B, w, a, b, f = directions(Z, Q), z[FOLD].reshape(FOLDS, -1), z[HEIGHT], z[PLACE], lambda v: -0.25 * (np.clip(v, 0.15, 0.999) - 0.1) ** -2
        y, t = np.outer(GROWN, B @ gain), np.sqrt(1 + b * b)
        own = y @ z[SLOPE] - y * y @ z[CURVE] / 2 - (np.sqrt(1 + (y @ w.T + b) ** 2) - t) @ a
        left, g = f(grown) - f(level) - own, GROWN[0] * growth(gain[None], W, Q / 63)[0][0]
        R.WORK.add_(DIRECTIONS * 432 * (PATTERNS + 5) + 4 * FOLDS * (DIRECTIONS + 4) + 1000)
        lean = settled((local * 0.5 * (level - 0.1) ** -3 - (z[SLOPE] - a * b / t @ w) @ B)[None], W)[0, INPUT]
        return most(lean / LEAN), np.rint(np.array([left[0] - left[1], 2 * left.sum() / g]) / (2 * g) / GROW).astype(int)

    def size(n, Z, z):
        _, fold, step = units(n, coarse(z[HEIGHT]))
        w = near(z[FOLD].reshape(FOLDS, -1) / fold[:, None], AXES[:2])
        return (60 + 13 * FOLDS + more + bits(Q, ()) + bits(Z, AXES) + bits(w, AXES[:2]) + sum(bits(x, ()) for x in (most(z[PLACE] / fold / 64), most(z[CURVE.start:REST.stop] / step), most(z[SLOPE] / step)))) / 8

    every = FOLD, PLACE, HEIGHT, SLOPE, CURVE, REST, LEVEL
    Z = np.rint(Y / grain(400)).astype(int)
    some = lambda x, k: [np.ascontiguousarray(a[::-k]) for a in x]  # every k-th copy, W itself is the last. Few lead near
    x = some(data(Z), 4)
    z = fitted(start(*x), x, every, 50, 10, 3e-4)
    for _ in range(2):
        low, high, more = 0, 1023, bits(here(Z, z)[0], ())  # the finest step that fits
        while low < high:
            n = (low + high + 1) // 2
            Z = near(Y / grain(n), AXES)
            low, high = (n, high) if size(n, Z, z) <= room - 3 and answering(Z) <= ANSWER else (low, n - 1)
        n = low
        Z = near(Y / grain(n), AXES)
        z = fitted(z, some(data(Z), 2), every, 8)
    while True:  # round one kind after another, what is not yet rounded makes up for it
        x, high, r = data(Z), coarse(z[HEIGHT]), z.copy()
        r[HEIGHT], fold, step = units(n, high)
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
        lean, grow = here(Z, r)
        out = coded(n, Q, Z, high, w, b, h, slope, grow, lean, accuracy(r[LEVEL])[0])
        if len(out) <= room:
            return out
        n -= 2
        Z = near(Y / grain(n), AXES)


@th.no_grad()
def write(W):
    def start():
        sets, some, grown = R.ties(LINES, SETS), R.ties(R.LINES // 4), W.repeat(2, 1)
        grown[:, 16:272] *= 1 + th.as_tensor(GROWN * UNIT, device=D)[:, None] / W[16:272].norm()
        return sets, R.follow(W.repeat(SETS, 1), sets, np.arange(SETS))[0], R.reading(W), *R.follow(W, some, slopes=True), R.follow(grown, some)[0]

    (sets, zero, level, near, local, grown), begun = R.counted(start)
    sd = LOW * (HIGH / LOW) ** ((th.arange(COPIES, device=D) * (5**0.5 - 1) / 2) % 1)
    d = th.randn(COPIES, 432, generator=th.Generator(device=D).manual_seed(0), device=D) * sd[:, None]
    which, few = th.as_tensor(np.random.default_rng(0).permutation(COPIES) % SETS, device=D), 64
    some, work = R.counted(R.follow, W + d[:few], sets, which[:few], True)
    n = min(COPIES, int((BUDGET - begun) / (work / few + FITTING)))
    v, s = (th.cat(x) for x in zip(some, R.follow(W + d[few:n], sets, which[few:n], True)))
    R.WORK.add_(4 * d.numel())
    return shape(*(x.double().cpu().numpy() for x in (W.view(-1)[ORDER], d[:n, ORDER] / UNIT, level + v - zero[which[:n]], s[:, ORDER] * UNIT, sd[:n] / UNIT, level[0], local[0, ORDER] * UNIT, level + grown - near)))
