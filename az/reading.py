"""Accuracy of a second-argmax network from its weights alone, in 0.01 s on a GPU. Nothing is fitted to a truth.

Such a network errs where two of the three largest inputs are close. How far apart they must be before it sees which one is larger is its blind gap, and the chance
to fall into one is the error. What it means is in research/angles/note.md.

1. TIES. Every input has a closest leading tie, first with second or second with third, whichever gap is smaller. Ties are drawn from the law of ties.
2. LINES. From a tie the later of the two inputs moves down and up, as far as the tie stays the closest. The kernel (reading.cu) follows the network along this line
   by algebra, from one flip of a switch to the next, and adds up where it names the wrong place.
3. SLOPES in all weights come from where the lead of the right answer changes sign.

python -m az.reading repeats readings of ARC's networks.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch as th
import cupy as cp  # after torch, which loads the CUDA libraries CuPy needs
from scipy.stats import qmc

D, F64 = "cuda", dict(dtype=th.float64, device="cuda")
LINES, STEP = 2**20, 0.015  # lines of a reading, and half the width of the smooth step that slopes see, as a share of the length of the scores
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


@lru_cache(4)
def ties(lines, sets=1, salt=0):
    """Sets of lines through ties, runs of one Sobol sequence. A case is the places a < b of the tied inputs and the place c of the first if it is above them, else -1.

    Cases come as often as they tie, times b, for late ones are cheap. The other inputs are as likely anywhere below the tie, and the first anywhere above."""
    case = np.array([(b, c, a) for b in range(1, 10) for c in range(-1, 10) for a in range(b) if c not in (a, b)])
    above, y = (case[:, 1] >= 0).astype(int), th.linspace(-7, 7, 2**17 + 1, **F64)
    law = [th.cat([th.zeros(1, **F64), th.cumulative_trapezoid(density(y) ** 2 * Phi(y) ** (8 - k) * Phi(-y) ** k, y)]) for k in (0, 1)]  # of the height of a tie
    total = th.stack([x[-1] for x in law])
    share = total.cpu().numpy()[above] * (case[:, 0] + 1)
    u = sobol(lines * sets, 10, salt).view(sets, lines, 10)
    u = u.gather(1, u[:, :, :1].argsort(1).expand(-1, -1, 10)).flatten(0, 1)  # neighbours do the same work
    i = th.searchsorted(th.as_tensor(share.cumsum() / share.sum(), device=D), u[:, 0].contiguous()).clamp(max=len(case) - 1)
    b, c, a = th.as_tensor(case, device=D)[i].unbind(1)
    k = (c >= 0).long()
    at = th.stack([(th.searchsorted(x, v * x[-1]).clamp(1, len(y) - 1)) for x, v in zip(law, u[:, 1].expand(2, -1).contiguous())]).gather(0, k[None])[0]
    low, high = (th.stack(law)[k, at - j] for j in (1, 0))
    y = y[at - 1] + (u[:, 1] * total[k] - low) / (high - low) * (y[1] - y[0])
    place = th.arange(10, device=D).expand(len(u), -1)
    rest = place[(place != a[:, None]) & (place != b[:, None])].view(-1, 8)
    first = rest == c[:, None]
    x = th.special.ndtri(th.where(first, 1 - Phi(-y)[:, None] * u[:, 2:], Phi(y)[:, None] * u[:, 2:]))
    m, f = x.masked_fill(~first, -math.inf).amax(1), x.masked_fill(first, -math.inf).amax(1)  # the first, and the largest below the tie
    down, up = th.where(k > 0, th.minimum(m - y, y - f), (y - f) / 2), th.where(k > 0, (m - y) / 2, y - f)
    weight = total[k] / density(y) / (lines * th.as_tensor(share / share.sum(), device=D)[i])
    out = th.empty(len(u), 16, device=D)
    out[:, :10] = th.empty(len(u), 10, **F64).scatter_(1, rest, x).scatter_(1, a[:, None], y[:, None]).scatter_(1, b[:, None], y[:, None])
    out[:, 10:14] = th.stack([down, up, Phi(y + up) - Phi(y - down), weight], 1)
    out.view(th.int32)[:, 14:] = th.stack([b, th.where(k > 0, a | b << 8, b | a << 8)], 1)  # the right answer is the place of the second
    return out.view(sets, lines, 16)


def follow(W, lines, which=None, slopes=False, bends=999):
    """Accuracy of networks (networks, 432) on a set of lines, each on its own if which says so, and its slopes in all weights. After a number of bends a side the
    verdict stands."""
    W, n, pointer = W.detach().float().reshape(-1, 432).contiguous(), lines.shape[1], lambda t: np.uint64(0 if t is None else t.data_ptr())
    wrong, g = th.zeros(len(W), dtype=th.int64, device=D), th.zeros(len(W), 432, dtype=th.int64, device=D) if slopes else None
    which = None if which is None else th.as_tensor(which, dtype=th.int32, device=D).contiguous()
    for part in th.arange(len(W)).split(max(1, 2**25 // n)):  # no launch takes long
        mine = [None if x is None else x[part[0]:] for x in (W, which, wrong, g)]
        kernel(f"follow<{str(slopes).lower()}>")((-(-n // 4096), len(part)), (128,), (*map(pointer, (*mine[:2], lines)), np.int32(n), np.int32(bends), np.float32(STEP), *map(pointer, (*mine[2:], WORK))))
    return 1 - wrong.double() / 2**52, g.double() / 2**40 if slopes else None


def reading(W, lines=LINES, salt=0, bends=999):
    """Accuracy of networks (networks, 432). Ever more lines converge, another salt changes them all."""
    return follow(W, ties(lines, 1, salt), bends=bends)[0]


if __name__ == "__main__":
    from az import model

    true = dict(example=0.95312, s0=0.90999, s1=0.88021, s2=0.94851, s3=0.93208, s4=0.88963)
    for name, t in true.items():
        W = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]), device=D)
        got, work = counted(lambda: reading(W).item())
        print(f"{name}: {got:.5f} by the calculation, true {t:.5f}, {work:.2e} passes")
