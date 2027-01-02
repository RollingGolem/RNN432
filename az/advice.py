"""Advice of at most 1,728 bytes on a network W, deduced from W alone. Read a short prediction, then refine it on as many bands as the budget allows.

No input is run, no changed network is ever calculated to write it, and nothing is fitted to a truth. What it says and how well it holds is in notes/advice.md.

1. At a point of each of many cells (deduce.py) W gives the leads of the right answer over its three strongest rivals, their slopes in all weights and how they bend. Cells where the lead is small count, others are kept by chance.
2. Estimate the loss at any d from these leads alone. It is the share of points where some lead has gone. A lead moves by its slope times d and by a bend the size of |d|^2, which is taken along one
   direction drawn for each cell and never counts for more than the slope.
3. That response, a formula in d, is projected on the form of a note (note.py) at nodes d of the law of noise, by values and slopes, and coded as a note.
4. Also keep how far groups of bands miss W's accuracy. Their errors largely repeat after a small change. Subtracting them costs no second calculation of W.
"""
import math

import numpy as np
import torch as th

from az import deduce as Q, note as N, reading as R, sheet as S

D = R.D
CELLS, HALVED = 2**19, 30  # cells for leads and a gain, and how often they are halved
NEAR, REACH, WIDE = 2e-3, 4.0, 0.4  # leads below NEAR are all kept. A node sees leads up to REACH of its noise, through a step WIDE of it
NODES, TOGETHER, PAIRS = 4096, 32, 2**13  # nodes of d, how many share their points, and about how many points count for each
FIRST, LAST, PARTS = 9, 21, 16  # from 2^FIRST bands up to the level at 2^LAST, in PARTS groups
LARGE = 0.004  # reference noise for the error growing quadratically with the change
GROUPS = (LAST - FIRST + 1) * PARTS // 2
HEADER = 12 + GROUPS  # level and scale in float, two spreads in half, one signed byte per group


def read(data, W, d):
    """Short prediction only, from the directions and folds."""
    return N.read(data[HEADER:], W, d, np.frombuffer(data, np.float32, 1).item())


def bands(W, power):
    """Error contributions, in the original nested order of the Sobol sequence."""
    table, back = S.sheets(2**power)
    for part in W.reshape(-1, 432).split(max(1, 2**22 // len(table))):
        yield S.wrong(part, table)[:, back]


def reference(W):
    """At each doubling the first eight groups are averages of the previous sixteen. Keep only the new ones, in units of 1/sqrt(group size)."""
    bad = next(bands(W, LAST))[0].cpu().numpy()
    level, errors = 1 - bad.sum(), []
    for power in range(FIRST, LAST):
        n = 2**power
        group = n // PARTS
        part = bad[:n] if power == FIRST else bad[n // 2 : n]
        estimates = 1 - part.reshape(-1, group).sum(1) * (len(bad) // group)
        errors.append((estimates - level) * group**0.5)
    errors = np.concatenate(errors)
    scale = max(np.abs(errors).max() / 127, 1e-12)
    R.WORK.add_(3 * GROUPS + 1)
    return level, np.array([level, scale], np.float32).tobytes() + np.rint(errors / scale).astype(np.int8).tobytes()


def corrections(data, power):
    """Reconstitute the sixteen group errors from the bytes alone."""
    level, scale = np.frombuffer(data, np.float32, 2).astype(float)
    rows = np.frombuffer(data, np.int8, GROUPS, offset=8).reshape(-1, PARTS // 2)
    errors = rows[:2].flatten() * scale
    for row in rows[2 : power - FIRST + 2]:
        errors = np.concatenate([errors.reshape(-1, 2).sum(1) / 2**0.5, row * scale])
    return level, th.as_tensor(errors * (PARTS / 2**power)**0.5, device=D)


def pool(W):
    """Leads over three rivals at the retained cells, their slopes, directional curvatures and shares of all inputs."""
    g, table, (e, weight) = th.Generator(device=D).manual_seed(0), Q.cells(CELLS, HALVED), points()
    lead = Q.leads(W, table, e[:, None])[:, 0]
    few = Q.slopes(W, table[:1024], e[:1024], th.zeros(1024, 432, device=D))[1][:, 0].norm(dim=1).median()
    chance = (NEAR * few / lead.abs()).clamp(max=1)
    keep = (th.rand(CELLS, generator=g, device=D) < chance).nonzero()[:, 0]
    R.WORK.add_(len(table) + len(keep) + 1024 * 433 + 2)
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
    R.WORK.add_(434 * (lead.numel() + len(d)))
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
        R.WORK.add_(len(g) * len(some) * (2 * 432 + 48) + 433 * len(some) + 4)  # g @ x, back through g, and the smooth step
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
    at_zero = Q.wrong(W, table)[0, 0]
    unit = N.UNIT / W[16:272].norm()
    for x in N.GROWN:
        moved = table.clone()
        moved[:, :90] = (table[:, :90].view(-1, 9, 10) * (1 + x * unit) ** -th.arange(10, device=D)).flatten(1)
        out.append(Q.wrong(W, moved)[0, 0])
    # Here even the point lengths in the cell integral depend on W.
    R.WORK.add_(258 + len(out) * (101 + len(table) * (90 + Q.POINTS * 105)))
    return th.stack(out) - at_zero


@th.no_grad()
def write(W):
    W = W.view(-1).float().contiguous()
    level, header = reference(W)
    seen = pool(W)
    sd = N.LOW * (N.HIGH / N.LOW) ** ((th.arange(NODES, device=D) * (5**0.5 - 1) / 2) % 1)
    d = th.randn(NODES, 432, generator=th.Generator(device=D).manual_seed(0), device=D) * sd[:, None]
    loss, slopes = response(seen, d)
    local = response(seen, 0 * d[:1], 2e-4)[1]
    f = lambda x: x.double().cpu().numpy()
    loss = f(loss)
    data = N.shape(f(W)[N.ORDER], f(d)[:, N.ORDER] / N.UNIT, level - loss, -f(slopes)[:, N.ORDER] * N.UNIT, f(sd) / N.UNIT, level, -f(local)[0, N.ORDER] * N.UNIT, level - f(grown(W)), N.BYTES - HEADER)
    err = level - loss - f(N.read(data, W, d, level))
    missed = np.linalg.norm(err) / np.linalg.norm(loss)
    rms = np.mean(err[f(sd) > LARGE / 2**0.5] ** 2) ** 0.5
    R.WORK.add_(NODES * (2 * 432 + 8) + 432 + 16)
    return header + np.array([rms, missed], np.float16).tobytes() + data


@th.no_grad()
def estimate(W, data, d, passes=0):
    """Predict accuracy after each change. passes targets extra work per change, rounded down to a power of two in bands. counted gives actual work."""
    power = int(math.log2(max(1, passes / S.WORTH)))
    if power >= LAST:
        return S.accuracy(W + d, 2**power)
    told = read(data, W, d)
    if power < FIRST:
        return told

    level, errors = corrections(data, power)
    # Discount the shared error in proportion to how many new mistakes the note expects.
    keep = (1 - level) / (1 - told).clamp_min(1 - level)
    groups = th.cat([1 - PARTS * x.reshape(len(x), PARTS, -1).sum(2) for x in bands(W + d, power)])
    paired = groups - keep[:, None] * errors
    spread = paired.var(1) / PARTS

    # The short prediction can miss a share of the damage and a term of second order in the change.
    rms, missed = np.frombuffer(data, np.float16, 2, offset=HEADER - 4).astype(float)
    size = d.double().square().mean(1) / LARGE**2
    doubt = (missed * (told - level)).square() + (rms * size).square()
    R.WORK.add_(len(d) * (432 + 3 * PARTS + 24) + PARTS * (power - FIRST + 2))
    return told + doubt / (doubt + spread).clamp_min(1e-24) * (paired.mean(1) - told)
