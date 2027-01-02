"""Accuracy of a second-argmax network from its weights alone, in 0.02 s on a GPU. Nothing is fitted to a truth.

Such a network errs where two of the three largest inputs are close. How far apart they must be before it sees which one is larger is its blind gap, and the chance
to fall into one is the error. What it means is in notes/reading.md.

1. TIES. Every input has a closest leading tie, first with second or second with third, whichever gap is smaller. Ties are drawn as often as they occur, times how
   much a line through them tells.
2. LINES. From a tie the later of the two inputs moves down and up, as far as the tie stays the closest. The kernel (reading.cu) follows the network along this line
   by algebra, from one flip of a switch to the next, and adds up where it names the wrong place.
3. SLOPES in all weights come from where the lead of the right answer changes sign.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch as th
import cupy as cp  # after torch, which loads the CUDA libraries CuPy needs
from scipy.stats import qmc

D, F64 = "cuda", dict(dtype=th.float64, device="cuda")
LINES, STEP = 2**20, 0.007  # lines of a reading, and half the width of the smooth step that slopes see, as a share of the length of the scores
WORK = th.zeros(1, dtype=th.int64, device=D)  # multiply-adds so far, the kernel counts as it runs
Phi, density = th.special.ndtr, lambda y: th.exp(-y * y / 2) / math.sqrt(2 * math.pi)


def counted(f, *a):
    """What f gives, and its work in forward passes of the network, 2,880 multiply-adds each. Torch's counters do not see the kernel.

    Each product counts, on both sides of a derivative. The tables are the same for all networks and do not."""
    before = WORK.item()
    out = f(*a)
    return out, (WORK.item() - before) / 2880


@lru_cache(None)
def kernel(name):
    return cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text(), options=("-std=c++17",), name_expressions=[name]).get_function(name)


def sobol(n, d, seed):
    """The first n scrambled Sobol points, n a power of two. The numbers of scipy's qmc.Sobol(d, rng=seed)."""
    m, bit, whole = round(math.log2(n)), np.arange(29, -1, -1), lambda x: th.as_tensor(np.ascontiguousarray(x, np.int32), device=D)
    g, numbers = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,))), qmc.Sobol(d, scramble=False)._sv.astype(np.int64)
    flip, mix = g.integers(2, size=(d, 30), dtype=np.uint32), g.integers(2, size=(d, 30, 30), dtype=np.uint32)[:, :, :m]  # as scipy draws them
    step = (np.tril(mix, -1) + np.eye(30, m)) @ (numbers[:, None, :m] >> bit[:m, None] & 1)
    step = (step.astype(int) & 1).transpose(0, 2, 1) @ (1 << bit)
    step[:, 1:] ^= step[:, :-1]  # what the next half of the points adds to the points so far
    x = whole(flip @ (1 << bit[::-1]))[None]
    for b in range(m):
        x = th.cat([x, x ^ whole(step[:, b])])
    return (x.double() / 2**30).clamp(1e-9, 1 - 1e-9)


def tells(y):
    return th.exp(0.65 * y) + th.exp(0.93 - 4.39 * y)


@lru_cache(None)
def cases_and_heights(by_pair):
    """Places a < b of the closest pair, c of the other leader and d of fourth. The pair is first and second (k = 0) or second and third (k = 1)."""
    cases = [(k, b, c, a, d) for k in (0, 1) for b in range(1, 10) for c in range(10) for a in range(b) for d in range(10) if len({a, b, c, d}) == 4]
    if by_pair:
        cases.sort(key=lambda x: (x[0], x[1], x[3], x[2]))
    case = th.as_tensor(cases, device=D)
    k, b, c = case[:, :3].unbind(1)
    y = th.linspace(-7, 7, 2**17 + 1, **F64)
    law = th.stack([th.cat([th.zeros(1, **F64), th.cumulative_trapezoid(tells(y) * density(y) ** 2 * f, y)]) for f in (Phi(y) ** 8 / 56, Phi(y) ** 7 * Phi(-y) / 7)])  # of the height of a tie
    often = th.as_tensor((1, 1.4, 2), **F64)[k * (1 + (c > b))] / (11.5 - b)
    share = law[k, -1] * often
    return case, y, law, often, share


def families(lines, sets, salt, by_pair=False):
    """Draw nine values and the allowed interval at b, the density correction, places and Sobol order. The proposal uses spreads measured on other networks."""
    case, y, law, often, share = cases_and_heights(by_pair)
    dims = 11 if by_pair else 10
    u = sobol(lines * sets, dims, salt).view(sets, lines, dims)
    order = u[:, :, 0].argsort(1)
    u = u.gather(1, order[:, :, None].expand_as(u)).flatten(0, 1)  # neighbours do the same work
    i = th.searchsorted(share.cumsum(0) / share.sum(), u[:, 0].contiguous()).clamp(max=len(case) - 1)
    if by_pair:
        i = i // 7 * 7 + (u[:, 10] * 7).long()  # each of the seven places of fourth is equally likely
    k, b, c, a, d = case[i].unbind(1)
    at = th.stack([th.searchsorted(x, v * x[-1]).clamp(1, len(y) - 1) for x, v in zip(law, u[:, 1].expand(2, -1).contiguous())]).gather(0, k[None])[0]
    low, high = (law[k, at - j] for j in (1, 0))
    y = y[at - 1] + (u[:, 1] * law[k, -1] - low) / (high - low) * (y[1] - y[0])
    near = u[:, 2] ** (1 / 1.3)  # the chance that the other leader is closer to the tie
    t = th.where(k > 0, -th.special.ndtri(Phi(-y) * (1 - near)), th.special.ndtri(Phi(y) * (1 - near) ** 0.125))
    under = Phi(th.minimum(t, y)) * u[:, 3] ** (1 / 7)  # the chance to be below the fourth
    f, leaders = th.special.ndtri(under), th.stack([a, b, c, d], 1)
    rest = th.ones(len(u), 10, dtype=th.bool, device=D).scatter_(1, leaders, False).nonzero()[:, 1].view(-1, 6)
    down, up = th.where(k > 0, th.minimum(t - y, y - f), (y - t) / 2), (t - y).abs() / (1 + k)
    weight = share.sum() / (lines * often[i] * tells(y) * 1.3 * near**0.3 * density(y))
    x = th.zeros(len(u), 10, **F64).scatter_(1, leaders[:, [0, 2, 3]], th.stack([y, t, f], 1)).scatter_(1, rest, th.special.ndtri(under[:, None] * u[:, 4:10]))
    return x, y, down, up, weight, b, th.where(k > 0, a | b << 8, b | a << 8), order


@lru_cache(4)
def ties(lines, sets=1, salt=0):
    """Sets of lines through ties, runs of one Sobol sequence. Place b starts level with a."""
    x, y, down, up, weight, b, right, _ = families(lines, sets, salt)
    out = th.empty(len(x), 16, device=D)
    out[:, :10] = x.scatter_(1, b[:, None], y[:, None])
    out[:, 10:14] = th.stack([down, up, Phi(y + up) - Phi(y - down), weight], 1)
    out.view(th.int32)[:, 14:] = th.stack([b, right], 1)
    return out.view(sets, lines, 16)


def follow(W, lines, which=None, slopes=False):
    """Accuracy of networks (networks, 432) on a set of lines, each on its own if which says so, and its slopes in all weights."""
    W, n, pointer = W.detach().float().reshape(-1, 432).contiguous(), lines.shape[1], lambda t: np.uint64(0 if t is None else t.data_ptr())
    wrong, g = th.zeros(len(W), dtype=th.int64, device=D), th.zeros(len(W), 432, dtype=th.int64, device=D) if slopes else None
    which = None if which is None else th.as_tensor(which, dtype=th.int32, device=D).contiguous()
    for part in th.arange(len(W)).split(min(max(1, 2**25 // n), 65535)):  # no launch takes long
        mine = [None if x is None else x[part[0]:] for x in (W, which, wrong, g)]
        kernel(f"follow<{str(slopes).lower()}>")((-(-n // 4096), len(part)), (128,), (*map(pointer, (*mine[:2], lines)), np.int32(n), np.float32(STEP), *map(pointer, (*mine[2:], WORK))))
    return 1 - wrong.double() / 2**52, g.double() / 2**40 if slopes else None


def reading(W, lines=LINES, salt=0):
    """Accuracy of networks (networks, 432). Ever more lines converge, another salt changes them all."""
    return follow(W, ties(lines, 1, salt))[0]
