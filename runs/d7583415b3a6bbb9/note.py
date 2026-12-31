"""A short note on one network that gives the accuracy of its noisy copies, W + d with d normal of a given sd. It is computed from the weights by calc.py, no input is run.

accuracy(W + d) = .1 + scale exp(slope . d + 1/2 sum strength_i (direction_i . d)^2) over the 256 recurrent weights. Chance is .1, where noise takes every
network in the end. Slope and curvature are averages over the noise of the calculation's derivatives, which make the best quadratic. The note is ROWS
rows of 256 numbers of BITS bits and 2 ROWS scalars, 1.6 kB against 1.7 kB for the weights."""
import torch as th, calc
D = calc.D; ROWS, BITS, CHANCE = 8, 6, .1
CHEAP = 3, 256, 512  # leaders and nodes for everything but the level
def slopes(W, at_once=4):
    """Calculated accuracy of each row and its derivative in the 432 weights."""
    v, g = [], []
    for w in W.split(at_once):
        with th.enable_grad(): w = w.clone().requires_grad_(); a = calc.accuracy(w, *CHEAP); g.append(th.autograd.grad(a.sum(), w)[0]); v.append(a.detach())
    return th.cat(v), th.cat(g)
def short(x):
    """Rows rounded to BITS bits, each with the scale that loses least."""
    top = 2 ** (BITS - 1) - 1; s = x.abs().amax(1, keepdim=True) * th.linspace(.2, 1, 41, device=D, dtype=x.dtype)[:, None, None] / top; r = (x / s).round().clamp(-top, top) * s; return r[((r - x) ** 2).sum(-1).argmin(0), th.arange(len(x), device=D)]
def write(W, sd, sloped=32, valued=64, checked=4, seed=0):
    """The note. Derivatives at sloped copies and values at valued others come from three leaders, the average gain of a fourth from checked of the latter. Copies come in pairs, d and -d."""
    d = th.randn((sloped + valued) // 2, 432, generator=th.Generator(device=D).manual_seed(seed), device=D) * sd; pairs = lambda x: th.cat([x, -x]); e, d = pairs(d[:sloped // 2]), pairs(d[sloped // 2:]); v, g = slopes(W + e)
    e, g = e[:, 16:272].double(), (g / (v - CHANCE)[:, None])[:, 16:272].double(); half = sloped // 2; odd = (g[:half] - g[half:]) / 2; U = th.linalg.svd(odd, full_matrices=False)[2][:ROWS - 1]; H = th.linalg.lstsq(e[:half] @ U.T, odd @ U.T).solution; k, V = th.linalg.eigh((H + H.T) / 2)
    note = [th.ones(1, device=D), short(th.cat([g.mean(0)[None], V.T @ U])), k]; pick = th.arange(valued, device=D) % (valued // 2) < checked // 2
    with th.no_grad(): v = th.cat([calc.accuracy(w, *CHEAP) for w in (W + d).split(4)]); lift = th.cat([calc.accuracy(w) for w in (W + d[pick]).split(1)]) - v[pick]
    note[0] = (v.mean() + lift.mean() - CHANCE) / (read(note, d[:, 16:272].double()) - CHANCE).mean(); return note
def read(note, d):
    """Accuracy of copies whose recurrent weights moved by d. Costs ROWS x 256 multiply-adds, .71 of a forward pass."""
    scale, rows, strengths = note; return CHANCE + scale * (d @ rows[0] + .5 * (d @ rows[1:].T) ** 2 @ strengths).exp()
