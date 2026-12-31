"""A short note on one network that gives the accuracy of its noisy copies, W + d with d normal of a given sd. It is computed from the weights by calc.py, no input is run.

accuracy(W + d) = level + slope . d + 1/2 sum strength_i (direction_i . d)^2, over the 256 recurrent weights. These are the averages over the noise of
the calculation and of its first two derivatives, which make the best quadratic. ROWS rows of 256 entries of BITS bits, shorter than the network."""
import numpy as np, torch as th, calc
D = calc.D; ROWS, BITS = 8, 6
def slopes(W, K=3, N=256, at_once=16, part=2e5):
    """Calculated accuracy of each row and its derivative in the 432 weights."""
    v, g = [], []
    for w in W.split(at_once):
        with th.enable_grad(): w = w.clone().requires_grad_(); a = calc.accuracy(w, K, N, part); g.append(th.autograd.grad(a.sum(), w)[0]); v.append(a.detach())
    return th.cat(v), th.cat(g)
def short(x):
    """Rows rounded to BITS bits, each with the scale that loses least."""
    top = 2 ** (BITS - 1) - 1; s = x.abs().amax(1, keepdim=True) * th.linspace(.2, 1, 41, device=D, dtype=x.dtype)[:, None, None] / top; r = (x / s).round().clamp(-top, top) * s; best = ((r - x) ** 2).sum(-1).argmin(0); return r[best, th.arange(len(x), device=D)]
def write(W, sd, copies=64, checked=16, seed=0):
    """The note. Slopes come from three leaders, the level is lifted by the average gain of four leaders over three."""
    d = th.randn(copies // 2, 432, generator=th.Generator(device=D).manual_seed(seed), device=D) * sd; d = th.cat([d, -d]); v, g = slopes(W + d); pick = th.cat([th.arange(checked // 2), th.arange(checked // 2) + copies // 2]).to(D)
    with th.no_grad(): lift = th.cat([calc.accuracy(w, 4, 1024) for w in (W + d[pick]).split(1)]) - v[pick]
    d, g = d[:, 16:272].double(), g[:, 16:272].double(); half = (g[:copies // 2] - g[copies // 2:]) / 2; U = th.linalg.svd(half, full_matrices=False)[2][:ROWS - 1]; H = th.linalg.lstsq(d[:copies // 2] @ U.T, half @ U.T).solution; e, V = th.linalg.eigh((H + H.T) / 2); o = e.abs().argsort(descending=True)
    rows = short(th.cat([g.mean(0)[None], (V[:, o].T @ U)])); note = dict(slope=rows[0], directions=rows[1:], strengths=e[o]); note["level"] = (v + lift.mean() - read(note, d, 0)).mean(); return note
def read(note, d, level=None):
    """Accuracy of copies whose recurrent weights moved by d. Costs ROWS x 256 multiply-adds, .71 of a forward pass."""
    return (note["level"] if level is None else level) + d @ note["slope"] + .5 * (d @ note["directions"].T) ** 2 @ note["strengths"]
