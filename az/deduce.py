"""Accuracy of a second-argmax network from its weights alone. Nothing is fitted to a truth or to a noisy copy, and no input is run but for the end of 5. What it means is in research/angles/races.md.

1. CELLS. An input belongs to an arrival order, the number c of its values above zero and its closest leading tie, first with second (k = 0) or second with third (k = 1). Open the
   gap g of this tie by moving the first rank by 2 g and the second by g. At a fixed gap, as a share of the other gaps, the inputs of an order are a cone with nine edges, the nine
   other gaps between neighbours among the values and zero. Splits halve the longest edge, so a cell is always a simplex with nine vertices.
2. LAW. Only directions count, for a network without constants is homogeneous. Points of a cell are sums of its vertices with independent exponentials, and a Gaussian gives the
   direction of x the weight |x|^-10. Both are exact.
3. LINES. The kernel (deduce.cu) carries every unit as a line through the vertices. Most switches are settled in a whole cell, any other gets the line closest to its ReLU from a
   race of exponentials, in closed form.
4. The chance of a wrong answer in a cell follows from the lines of the ten scores.
5. THE GAP LEFT FREE (along). The gap decides most answers, so a cell at one gap tells little. Here a tie stands for all its gaps. Until the later leader comes a unit is a line over all
   inputs in the tie's order, and the few whose bend tells later units enough keep it. From there on the network is followed at the tie itself, for three steps on average, so this part is
   not free of runs as the rest is. For the same work it has a sixth of the squared error.

More and smaller cells converge, and more ties. python -m az.deduce reads ARC's networks.
"""
import math
from functools import lru_cache

import cupy as cp  # after torch (az.reading), which loads the CUDA libraries CuPy needs
import numpy as np
import torch as th

from az import reading as R

D, F64, TEN = R.D, R.F64, math.factorial(10)
CLASSES = [(k, c) for c in range(11) for k in (0, 1) if c != k + 1]  # the two that tie have one sign
OPEN, POINTS, SETS = 1 / 8, 8, 2**14  # a switch is settled when its smaller side has at most this share of the larger. Points for the last integral, and sets of them
WORTH = 7.4  # passes a cell


@lru_cache(None)
def kernel(name):
    return cp.RawModule(code=(R.Path(__file__).with_suffix(".cu")).read_text(), options=("-std=c++17",)).get_function(name)


pointer = lambda t: np.uint64(0 if t is None else t.data_ptr())
exponentials = lambda u: -th.log(u)


@lru_cache(None)
def edges(k, c):
    """Vertices of an order's cone in sorted values (9, 10), and the edge that opens the gap. Scales are the mean gaps of ten normals of which c are above zero."""
    x = th.linspace(0, 9, 90001, **F64)
    tail = 2 * th.special.ndtr(-x)
    mean = lambda n: [th.trapezoid(sum(math.comb(n, j) * tail**j * (1 - tail) ** (n - j) for j in range(r, n + 1)), x).item() for r in range(1, n + 1)]  # of the sizes of n values, falling
    up, down = mean(c) + [0.0], mean(10 - c) + [0.0]
    V = th.zeros(10, 10, **F64)
    for i in range(c):
        V[i, : i + 1] = up[i] - up[i + 1]
    for i in range(10 - c):
        V[9 - i, 9 - i :] = down[i + 1] - down[i]
    return V[[i for i in range(10) if i != k + (k >= c)]].float(), th.tensor([2.0, 1.0] + [0.0] * 8, device=D)


@lru_cache(None)
def law(grid=4096):
    """For every class its share of the cells, and on a grid of gaps the chance to draw less and what |x|^-10 counts for a draw. Small gaps are drawn more often, as errors are there. How much more
    was learned from other networks. It changes how far a reading spreads and not what it converges to."""
    u = (th.arange(grid, device=D) + 0.5) / grid
    gap, e = 0.25 * u / (1 - u), exponentials(R.sobol(2**12, 9, 1).float())
    means, volume = [], []
    for k, c in CLASSES:
        V, out = edges(k, c)
        x = e @ V / e.sum(1, keepdim=True)
        size = (x * x).sum(1)[:, None] + 2 * (x @ out)[:, None] * gap / 9 + 5 * (gap / 9) ** 2
        means.append((size**-5).mean(0))
        volume.append(V.double().abs().amax(1).log().sum().exp())
    volume = th.stack(volume)[:, None] * 2**4 * 24 / (2 * math.pi) ** 5 / 9 / math.factorial(8) * TEN * (0.25 + gap) ** 2 / 0.25
    often = (0.4 + 2.4 * th.exp(-gap / 0.075)) * th.tensor([1.6 if c < 2 else 1.0 for _, c in CLASSES], device=D)[:, None]
    drawn = volume * th.stack(means) * often
    return drawn.mean(1) / drawn.mean(), drawn.cumsum(1) / drawn.sum(1, keepdim=True), (volume / drawn).float()


@lru_cache(6)
def cells(n, splits, salt=0):
    """n cells from one Sobol sequence, (n, 92) as the kernel takes them. They are the same for all networks."""
    share, below, over = law()
    grid, rows = below.shape[1], below + 2 * th.arange(len(CLASSES), device=D)[:, None]
    corner, out = (th.stack([edges(k, c)[i] for k, c in CLASSES]) for i in (0, 1))
    table = th.empty(n, 92, device=D)
    for u, to in zip(R.sobol(n, 20, 7000 + salt).split(2**17), table.split(2**17)):
        row = th.arange(len(u), device=D)
        j = th.searchsorted(share.cumsum(0).double() / len(CLASSES), u[:, 0].contiguous()).clamp(max=len(CLASSES) - 1)
        v = u[:, 1].float()
        at = (th.searchsorted(rows.flatten(), v + 2 * j) - j * grid).clamp(0, grid - 1)
        low = th.where(at > 0, below[j, (at - 1).clamp(min=0)], 0.0)
        v = (at + ((v - low) / (below[j, at] - low).clamp(min=1e-12)).clamp(0, 1)) / grid
        gap = (0.25 * v / (1 - v).clamp(min=1e-4)).float()
        free, place = th.ones(len(u), 10, dtype=th.bool, device=D), th.empty(len(u), 10, dtype=th.long, device=D)
        for r in range(10):  # every rank takes one of the places that are left
            x = (u[:, 2 + r] * (10 - r)).long().clamp(max=9 - r)
            place[:, r] = (free.cumsum(1) == x[:, None] + 1).int().argmax(1)
            free[row, place[:, r]] = False
        V = corner[j] + out[j][:, None] * (gap / 9)[:, None, None]
        V = th.empty_like(V).scatter_(2, place[:, None].expand(-1, 9, -1), V)
        side = u[:, 12:].clone()
        for s in range(splits):
            far = (V[:, :, None] - V[:, None]).square().sum(3).flatten(1).argmax(1)
            a, b = far // 9, far % 9
            x = side[:, s % 8] * 2
            side[:, s % 8] = x % 1
            V[row, th.where(x >= 1, a, b)] = (V[row, a] + V[row, b]) / 2
        to[:, 91] = over[j, at] * heavy(V)
        to[:, :90] = (V / V.mean(1).norm(dim=1)[:, None, None] * 10**0.5).flatten(1)
        to.view(th.int32)[:, 90] = place[:, 1].int()
    table[:, 91] /= table[:, 91].sum()
    return table[th.randperm(n, generator=th.Generator(device=D).manual_seed(salt), device=D)]  # so that no set of points goes with a place


def heavy(V, n=128):
    """Mean of |x|^-10 over cells with vertices V."""
    e = exponentials(R.sobol(n, 9, 2).float())
    return th.cat([((e / e.sum(1, keepdim=True)) @ v).square().sum(2).pow(-5).mean(1) for v in V.split(2**14)])


@lru_cache(None)
def points():
    """SETS of POINTS points of a simplex, as independent exponentials, runs of one Sobol sequence."""
    return exponentials(R.sobol(SETS * POINTS, 9, 3)).float().contiguous()


def errors(W, table):
    """Chance of a wrong answer of networks (networks, 432), a sum over the cells of a table, and how many of a cell's 160 switches are open."""
    W = W.detach().float().reshape(-1, 432).contiguous()
    wrong, opened = (th.zeros(len(W), dtype=th.int64, device=D) for _ in range(2))
    for part in table.split(2**17):
        kernel("chance")((-(-len(part) // 128), len(W)), (128,), (*map(pointer, (W, part)), np.int32(len(part)), pointer(points()), np.int32(SETS), np.int32(POINTS), np.float32(OPEN), *map(pointer, (wrong, opened, None, R.WORK))))
    return wrong.double() / 2**52, opened.double() / len(table)


def halvings(n):
    """Cells get smaller as there are more of them. What lines miss goes with the square of a cell's edge, so two halvings for a doubling would keep it at the same share of the spread."""
    return max(0, 3 * (int(math.log2(n)) - 6))


def accuracy(W, n=2**17, salt=0):
    """Accuracy of networks (networks, 432) from n cells, a power of two, WORTH passes each."""
    return 1 - errors(W, cells(n, halvings(n), salt))[0]


@lru_cache(4)
def families(n, salt=0):
    """The ties of a reading (az/reading.py) and for every place before the later leader the mean of the value that has this rank, among ties with as many values there and as many above zero."""

    def seen(ties):
        x, place = ties[:, :10].double(), ties.view(th.int32)[:, 14].long()
        x = x.masked_fill(th.arange(10, device=D) >= place[:, None], -th.inf)
        return x, 11 * place + (x > 0).sum(1)

    x, kind = seen(R.ties(2**20, 1, 99)[0])
    mean = th.zeros(110, 10, **F64).index_add_(0, kind, x.sort(1, descending=True).values.nan_to_num(neginf=0)) / th.bincount(kind, minlength=110).clamp(min=1)[:, None]
    ties = R.ties(n, 1, salt)
    x, kind = seen(ties[0])
    return ties, mean[kind].gather(1, (-x).argsort(1).argsort(1)).abs().float().contiguous()


def held(w, ties, means, tau, bends=48):
    """What the units of a network hold when the later leader of every tie comes (ties, 16), as a form over all inputs in the tie's order, and how many bends were kept. A bend that tells the next
    step less than tau is left out, in units of the input, and so are all after so many."""
    out, kept = th.empty(len(ties), 16, device=D), th.zeros(1, dtype=th.int64, device=D)
    tells = w[16:272].view(16, 16).norm(dim=0) / w[:16].norm()
    R.WORK.add_(272)
    kernel("held")((-(-len(ties) // 128),), (128,), (*map(pointer, (w, tells, ties, means)), np.int32(len(ties)), np.float32(tau), np.int32(bends), *map(pointer, (out, kept, R.WORK))))
    return out, kept.item()


def along(W, n=2**13, salt=0):
    """Accuracy of networks (networks, 432) with the gap left free, from n ties, a power of two. Up to the later leader nothing is run, from there on the kernel of az/reading.py follows the
    boundary along the gap. More ties keep more bends, as their spread falls."""
    ties, means = families(n, salt)
    return th.cat([R.follow(w, ties, given=held(w, ties[0], means, 1.5 / n**0.5)[0])[0] for w in W.detach().float().reshape(-1, 432)])


def leads(W, table, e):
    """By how much the right answer leads its best rival at a point e (cells, 9) of every cell, for one network."""
    out, opened = th.empty(len(table), device=D), th.zeros(1, dtype=th.int64, device=D)
    for i in range(0, len(table), 2**17):
        n = min(2**17, len(table) - i)
        kernel("chance")((-(-n // 128), 1), (128,), (*map(pointer, (W, table[i:])), np.int32(n), pointer(e[i:]), np.int32(1), np.int32(1), np.float32(OPEN), *map(pointer, (None, opened, out[i:], R.WORK))))
    return out


def slopes(W, table, e, way, rivals=3):
    """At a point of every cell the leads over the strongest rivals (cells, rivals), their slopes in the weights (cells, rivals, 432) and half their second derivative along way (cells, 432)."""
    n = len(table)
    lead, slope, second = th.empty(n, rivals, device=D), th.empty(n, rivals, 432, device=D), th.empty(n, rivals, device=D)
    for i in range(0, n, 2**15):
        m = min(2**15, n - i)
        kernel("slopes")((-(-m // 128),), (128,), (*map(pointer, (W, table[i:])), np.int32(m), *map(pointer, (e[i:], way[i:])), np.int32(rivals), np.float32(OPEN), *map(pointer, (lead[i:], slope[i:], second[i:], R.WORK))))
    return lead, slope, second


if __name__ == "__main__":
    from az import model

    true = dict(example=0.95312, s0=0.90999, s1=0.88021, s2=0.94851, s3=0.93208, s4=0.88963)
    for name, t in true.items():
        W = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]), device=D).float()
        for read, n in ((accuracy, 2**10), (accuracy, 2**17), (along, 2**13)):
            got, work = R.counted(lambda: read(W, n).item())
            print(f"{name}: {got:.5f} by {read.__name__}, n {n}, true {t:.5f}, {work:.2e} passes")
