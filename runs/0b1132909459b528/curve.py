"""Accuracy from the weights with one curve per group and nothing else, h = A f. What the curve misses is dropped where runs/d7583415b3a6bbb9/calc.py carries it as noise.
Groups, functions and points are those of calc.py. No covariances are needed, which makes it 4 times less work and 10 to 40 times faster. No input is run."""
import sys, torch as th
from torch.utils.checkpoint import checkpoint
sys.path += [".", "runs/d7583415b3a6bbb9"]
import calc
D, L, SOFT = calc.D, calc.L, .02
def units(B, a, par, i, f0, x): return th.relu(B[:, par] @ f0[i].mT + a * x[i][:, None])
def refit(B, a, par, i, share, f0, x, f1, w): return (units(B, a, par, i, f0, x) * (w[i] * share[:, None])[:, None]) @ f1[i]
def wins(B, a, par, i, share, f0, x, w, O, second, soft):
    s = O @ units(B, a, par, i, f0, x); q = second[None, :, None, None].expand(len(s), -1, 1, s.shape[-1]); gap = s.gather(2, q)[:, :, 0] - s.scatter(2, q, -th.inf).amax(2); return (((gap > 0).float() if not soft else th.special.ndtr(gap / (soft * s.std(2) + 1e-9))) * w[i]).sum(-1) @ share
def accuracy(W, K=4, N=512, last=1024, soft=0., part=6e5):
    """Accuracy of networks, rows of 432 weights. With soft a gap counts by Phi(gap / (soft x spread of the ten scores)), which has slopes."""
    keep = (lambda f, *q: checkpoint(f, *q, use_reentrant=False)) if W.requires_grad else (lambda f, *q: f(*q)); b = len(W); a, R, O = W[:, None, :16, None], W[:, 16:272].reshape(b, 1, 16, 16), W[:, 272:].reshape(b, 1, 10, 16); A = th.zeros(b, 1, 16, calc.width(K), device=D); size = int(max(1, part // calc.SIZE // b))
    for t in range(10):
        child, par, table, share, f0, x, f1, w, which, inverse, _ = calc.ways(t, K, last if t == 9 else N); B = R @ A; cut = [slice(i, i + size) for i in range(0, len(child), size)]
        if t == 9: break
        M = th.zeros(b, len(which), 16, calc.width(K), device=D)
        for i in cut: M = M.index_add(1, child[i], keep(refit, B, a, par[i], table[i], share[i], f0, x, f1, w))
        A = M @ inverse[which]
    P = L.places(10, K)[0]; G = len(P); second = calc.I(P[:, 1])[child % G]; share = share * calc.T([L.mass(10, K, c) / G for c in range(K + 1)])[child // G]
    return sum(keep(wins, B, a, par[i], table[i], share[i], f0, x, w, O, second[i], soft) for i in cut)
def values(W, *how, at_once=8): return th.cat([accuracy(w, *how) for w in W.split(at_once)])
def slopes(W, K=3, N=128, last=256, at_once=8):
    """Calculated accuracy of each row and its derivative in the 432 weights."""
    v, g = [], []
    for w in W.split(at_once):
        with th.enable_grad(): w = w.clone().requires_grad_(); a = accuracy(w, K, N, last, SOFT); g.append(th.autograd.grad(a.sum(), w)[0]); v.append(a.detach())
    return th.cat(v), th.cat(g)
def reading(W):
    """The best answer for each row, and four leaders alone. That one is carried on by the step from three leaders to four and lowered for the leftover, which shows as what three leaders lose when it is noise.
    The two shares come from 86 networks of earlier studies."""
    four, three = values(W, at_once=1), values(W, 3, 256, 512, at_once=4); noisy = th.cat([calc.accuracy(w, 3, 256, 512) for w in W.split(4)]); return four + .347 * (four - three) - .030 * (three - noisy).clamp(min=0).sqrt(), four
