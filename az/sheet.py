"""Integrate over Sobol-selected bands of leader heights and the whole gap. Used for refining advice.

Remove the later member b of the closest leading pair. The nine others are r (v + h), where v has zero mean and unit length. Put r y at b.
The two free coordinates 3h and y are normal coordinates divided by the length of eight more. Their density is 4 / (pi (1 + 9h² + y²)^5).
The order of the nine never changes. The allowed interval of y - h, and which side of the diagonal has which answer, follow from this order.

The kernel gets v and the edges of a band, never the height drawn to select it. It integrates over polygons by their edges. More bands average
over more directions and orders. Every positive width gives the same limiting integral. Work and variance depend on width.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch as th

import cupy as cp  # isort: skip (torch loads CUDA first)

from az import reading as R

WORTH = 3.2  # nominal passes per band, for choosing a size only
BAND = 0.005  # consecutive heights of the earlier member differ by this fraction, on either side of zero


@lru_cache(4)
def sheets(n, salt=0):
    """Band geometry and weights, sorted for the kernel, and the permutation back to Sobol order. Shared by all networks."""
    x, a, down, up, weight, b, right, order = R.families(n, 1, salt, by_pair=True)
    mean = x.sum(1) / 9
    x -= mean[:, None]
    x.scatter_(1, b[:, None], 0)
    r = x.norm(dim=1)
    h, height = mean / r, a / r
    edge = math.log1p(BAND)
    low = th.exp((height.abs().log() / edge).floor() * edge)
    width = low * BAND
    left = th.where(height < 0, -low - width, low) - (height - h)
    # R.families with its weight gives the nine-normal law. The factor r φ(a) gives r^9 exp(-D r²/2), D = 1 + 9h² + height².
    # Its integral is 384 / D^5. This cancels D^5 below, and averaging over h cancels width. The edge flux integrates 24 / D^5 in dh dy.
    scale = weight * R.density(a) * r * (1 + 9 * h**2 + height**2) ** 5 / (24 * width)
    table = th.empty(n, 16, **R.F64)
    table[:, :10] = x / r[:, None]
    table[:, 10:15] = th.stack([left, width, height - h - down / r, height - h + up / r, scale], 1)
    table.view(th.int32)[:, 30:] = th.stack([b, right], 1)
    back = th.empty_like(b)
    back[order[0]] = th.arange(n, device=R.D)
    return table, back


@lru_cache(None)
def kernel(name):
    return cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text(), options=("-std=c++17",), name_expressions=[name]).get_function(name)


def wrong(W, table):
    """Each band's contribution to the error rate of each network. The two possible signs of the first input share two columns per network."""
    W = W.detach().float().reshape(-1, 432).contiguous()
    a = W[:, :16].double()
    start = (th.stack([a.clamp_max(0), a.clamp_min(0)], 1) @ W[:, 16:272].reshape(-1, 16, 16).double().mT).contiguous()
    R.WORK.add_(len(W) * 512)
    n = len(table)
    out = th.empty(len(W), n, **R.F64)
    count = th.zeros(2, dtype=th.int32, device=R.D)
    queue = th.empty(2 * out.numel(), dtype=th.int32, device=R.D)
    ptr = lambda t: np.uint64(t.data_ptr())
    args = (*map(ptr, (W, start, table)), np.int32(n), *map(ptr, (out, count, queue, R.WORK)))
    kernel("fast")(((n + 7) // 8, len(W)), (128,), args)
    kernel("divide<24>")((min(4096, (out.numel() + 63) // 64),), (64,), args)
    if more := count[1].item():
        kernel("divide<184>")(((more + 3) // 4,), (64,), args)
    return out


def accuracy(W, n=2**13, salt=0):
    """Accuracy of networks (networks, 432) from n bands, a power of two."""
    if n < 1 or n & (n - 1):
        raise ValueError("the number of bands must be a power of two")
    if n > 2**21:
        halves = th.stack([accuracy(W, n // 2, 2 * salt + i) for i in (0, 1)])
        R.WORK.add_(halves.shape[1])
        return halves.mean(0)
    table = sheets(n, salt)[0]
    return 1 - th.cat([wrong(w, table).sum(1) for w in W.reshape(-1, 432).split(max(1, 2**23 // n))])
