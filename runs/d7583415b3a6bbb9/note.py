"""A short note on one network that gives the accuracy of its noisy copies. Everything in it comes from derivatives of calc.accuracy at the clean weights."""
import numpy as np, torch as th, calc
D = calc.D
def slopes(W, K, N, at_once, part=2e5):
    """Calculated accuracy of each row and its derivative in the 432 weights."""
    v, g = [], []
    for w in W.split(at_once):
        with th.enable_grad(): w = w.clone().requires_grad_(); a = calc.accuracy(w, K, N, part); g.append(th.autograd.grad(a.sum(), w)[0]); v.append(a.detach())
    return th.cat(v), th.cat(g)
def curvature(W, K=3, N=256, block=16, rounds=3, h=.003, at_once=16):
    """Directions of strongest curvature, their curvatures, and the sum of the curvatures left out. Block power steps on differences of slopes."""
    Q = first = th.linalg.qr(th.randn(432, block, generator=th.Generator(device=D).manual_seed(0), device=D))[0]
    for i in range(rounds):
        if i: Q = th.linalg.qr(H)[0]
        g = slopes(th.cat([W + h * Q.T, W - h * Q.T]), K, N, at_once)[1]; H = (g[:block] - g[block:]).T / (2 * h); start = H if i == 0 else start
    M = Q.T @ H; e, V = th.linalg.eigh((M + M.T) / 2); o = e.abs().argsort(descending=True); c = Q.T @ first; rest = first - Q @ c; left = ((rest * (start - H @ c)).sum() / (rest * rest).sum()).item() * (432 - block) if rounds > 1 else 0.; return (Q @ V[:, o]).T, e[o], left
