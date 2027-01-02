"""Advice of at most 1,728 bytes on a network W, deduced from W alone. With it accuracy after any small change d of the 432 weights costs 2.5 forward passes, or as much work as you like.

No input is run, no changed network is ever calculated to write it, and nothing is fitted to a truth. What it says and how well it holds is in research/angles/races.md.
python -m az.advice NAME writes advice on ARC's network NAME and grades it at four noise levels.

1. At a point of each of many cells (deduce.py) W gives the leads of the right answer over its three strongest rivals, their slopes in all weights and how they bend. Cells where the lead is small count, others are kept by chance.
2. So the loss at any d is known, without W + d. It is the share of points where some lead has gone. A lead moves by its slope times d and by a bend the size of |d|^2, which is taken along one
   direction drawn for each cell and never counts for more than the slope.
3. That response, a formula in d, is projected on the form of a note (note.py) at nodes d of the law of noise, by values and slopes, and coded as a note.
4. The level is W's own accuracy. A gain of the recurrent weights is the same as inputs that shrink with their place, so W itself tells it, under another law of inputs.
"""
import math

import numpy as np
import torch as th

from az import deduce as Q, note as N, reading as R

D = R.D
CELLS, LEVEL, HALVED = 2**19, 2**22, 30  # cells read for leads and for a gain, cells for the level, and how often they are halved
NEAR, REACH, WIDE = 2e-3, 4.0, 0.4  # leads below NEAR are all kept. A node sees leads up to REACH of its noise, through a step WIDE of it
NODES, TOGETHER, PAIRS = 4096, 32, 2**13  # nodes of d, how many share their points, and about how many points count for each
PARTS, DOUBT = 16, 2.0**-9  # the cells of an answer come in PARTS and have their spread. The first byte of the advice is the share of a loss that its form misses, in steps of DOUBT
read = lambda data, W, d: N.read(data[1:], W, d)


def pool(W):
    """Points of cells that matter, in random order: leads over three rivals, their slopes, half their second derivatives along directions of their own, and shares of all inputs."""
    g, table, (e, weight) = th.Generator(device=D).manual_seed(0), Q.cells(CELLS, HALVED), points()
    lead = Q.leads(W, table, e)
    few = Q.slopes(W, table[:1024], e[:1024], th.zeros(1024, 432, device=D))[1][:, 0].norm(dim=1).median()
    chance = (NEAR * few / lead.abs()).clamp(max=1)
    keep = (th.rand(CELLS, generator=g, device=D) < chance).nonzero()[:, 0]
    return *Q.slopes(W, table[keep], e[keep].contiguous(), th.randn(len(keep), 432, generator=g, device=D)), weight[keep] / chance[keep]


@Q.lru_cache(None)
def points():
    """A point in each of the CELLS, and its share of all inputs. The same for all networks."""
    table = Q.cells(CELLS, HALVED)
    e, V = Q.exponentials(th.rand(CELLS, 9, generator=th.Generator(device=D).manual_seed(1), device=D).clamp(min=1e-7)).contiguous(), table[:, :90].view(-1, 9, 10)
    return e, table[:, 91] * ((e / e.sum(1, keepdim=True))[:, None] @ V)[:, 0].square().sum(1).pow(-5) / Q.heavy(V)


def response(pool, d, wide=None):
    """Loss of accuracy at changes d (nodes, 432) and its slopes, from leads at W alone. The step keeps cubics as they are."""
    lead, slope, second, weight = pool
    size, r = slope.norm(dim=2), d.norm(dim=1) / 432**0.5
    far = lead / size  # in units of noise
    low, right = far.amin(1), (lead.amin(1) > 0).float()
    loss, slopes, start = th.empty(len(d), device=D), th.empty(len(d), 432, device=D), 0
    for some in r.argsort().split(TOGETHER):
        x, s = d[some].T, r[some]
        reach = REACH * (wide or s.max().item())
        part = len(lead) if wide else min(len(lead), int(PAIRS / (low[:2**14].abs() < reach).float().mean().clamp(min=1e-3)))
        start = 0 if start + part > len(lead) else start
        near = start + (low[start : start + part].abs() < reach).nonzero()[:, 0]
        start += part
        point, rival = (far[near] < reach).nonzero().T  # the leads that may go
        i = near[point]
        g, l, two = slope[i, rival], lead[i, rival, None], second[i, rival, None]
        first, more = g @ x, two * s**2
        capped = more.abs() > first.abs()
        u = l + first + th.where(capped, first.abs() * more.sign(), more)
        least = th.full((len(near), len(some)), th.inf, device=D).scatter_reduce_(0, point[:, None].expand_as(u), u, "amin")
        w = WIDE * size[i, rival, None] * (wide or s)
        t = u / w
        bell, a = th.exp(-t * t / 2) / (2 * math.pi) ** 0.5, weight[i, None] * (u == least[point]) * (len(lead) / part)
        loss[some] = (a * (right[i, None] - th.special.ndtr(t) - t * bell / 2)).sum(0)
        c = a * bell * (3 - t * t) / (2 * w)
        slopes[some] = -(c * (1 + capped * first.sign() * more.sign())).T @ g - ((c * ~capped * two).sum(0) / 216 * x).T
    return loss, slopes


def grown(W):
    """Loss when the recurrent weights go GROWN units along themselves. (1 + e) R answers as R does to inputs that shrink by 1 + e with every place."""
    table, out = Q.cells(CELLS, HALVED), []
    for x in (0.0, *N.GROWN):
        moved = table.clone()
        moved[:, :90] = (moved[:, :90].view(-1, 9, 10) * (1 + x * N.UNIT / W[16:272].norm()) ** -th.arange(10, device=D)).flatten(1)
        out.append(Q.errors(W, moved)[0][0])
    return th.stack(out[1:]) - out[0]


@th.no_grad()
def write(W):
    W = W.view(-1).float().contiguous()
    level = 1 - Q.errors(W, Q.cells(LEVEL, HALVED))[0].item()
    seen = pool(W)
    sd = N.LOW * (N.HIGH / N.LOW) ** ((th.arange(NODES, device=D) * (5**0.5 - 1) / 2) % 1)
    d = th.randn(NODES, 432, generator=th.Generator(device=D).manual_seed(0), device=D) * sd[:, None]
    loss, slopes = response(seen, d)
    local = response(seen, 0 * d[:1], 2e-4)[1]
    f = lambda x: x.double().cpu().numpy()
    loss = f(loss)
    data = N.shape(f(W)[N.ORDER], f(d)[:, N.ORDER] / N.UNIT, level - loss, -f(slopes)[:, N.ORDER] * N.UNIT, f(sd) / N.UNIT, level, -f(local)[0, N.ORDER] * N.UNIT, level - f(grown(W)), N.BYTES - 1)
    missed = np.linalg.norm(level - loss - f(N.read(data, W, d))) / np.linalg.norm(loss)
    return bytes([int(min(255, 1 + missed / DOUBT))]) + data


@th.no_grad()
def estimate(W, data, d, passes=0):
    """Accuracy of each W + d (changes, 432) from the advice, and for passes more than that from cells in which W + d and W itself are calculated. Each counts by the error it knows of,
    the advice by the share of a loss that its form misses, the cells by the spread of their parts, the level by the number of its cells."""
    told, level, n = read(data, W, d), read(data, W, 0 * d[:1]), 2 ** int(math.log2(max(1, passes / Q.WORTH / 2)))
    if n < 2**9:
        return told
    wrong = th.stack([Q.errors(th.cat([W.view(1, -1).float(), W + d]), t)[0] for t in Q.cells(n, Q.halvings(n)).chunk(PARTS)])
    gone, here = wrong[:, 1:] - wrong[:, :1], (LEVEL * level + n * (1 - wrong[:, 0].sum())) / (LEVEL + n)
    doubt, spread = (data[0] * DOUBT * (level - told)) ** 2, PARTS * gone.var(0) + 1 / n**2
    return told + doubt / (doubt + spread) * (here - gone.sum(0) - told)


if __name__ == "__main__":
    import sys
    import time

    from az import model

    for name in sys.argv[1:] or ["example"]:
        W, t = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]), device=D).float(), time.time()
        data, work = R.counted(write, W)
        print(f"{name}: {len(data)} bytes for {work:.2e} passes of the kernels in {time.time() - t:.1f} s, {N.cost(data[1:]):.2f} passes an answer")
        for sd in (0.0005, 0.001, 0.002, 0.004):
            print("  noise %.4f: bias %+.5f, spread left %.5f, worth %.0f inputs" % (sd, *N.grade(data[1:], W, sd)))
