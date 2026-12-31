"""A sharper note on one network, for the accuracy of its noisy copies W + d. From the weights alone, by curve.py.

accuracy(W + d) = level + slope . y - sum_j height_j (sqrt(1 + (fold_j . y + place_j)^2) - sqrt(1 + place_j^2)), where y holds DIRECTIONS numbers. Each is a mix of receivers (16 units and 10
answers) times a mix of PATTERNS activity patterns, stored once for all. A boundary of the network that shifts costs in proportion to the size of the shift, which is a fold.
At most 1,728 bytes, the size of the weights, and about two forward passes an answer."""
import torch as th, curve
D = curve.D; DIRECTIONS, FOLDS, PATTERNS, BYTES, STARTS = 12, 32, 8, 1728, 3; BLOCKS = 16, 10; FIXED = 128 * PATTERNS + 8 * FOLDS * (DIRECTIONS + 2) + 32 * DIRECTIONS + 5 * 16 + 32  # bits of all but the directions
def cloud(n, sd, seed): d = th.randn(n // 2, 432, generator=th.Generator(device=D).manual_seed(seed), device=D) * sd; return th.cat([d, -d])
def rounded(x, bits=8):
    """x in steps of one size, the one that loses least."""
    top = 2 ** (bits - 1) - 1; s = (x.abs().max() * th.linspace(.3, 1, 36, dtype=x.dtype, device=D) / top).view(-1, *[1] * x.dim()); r = (x / s).round().clamp(-top, top) * s; return r[((r - x) ** 2).flatten(1).sum(1).argmin()]
def packed(Z, room):
    """Z (directions, receivers, patterns) in steps of one size, the smallest that fits room. A direction x pattern x block of receivers takes 4 bits and as many a number as its largest needs. Also the size in bits and how many numbers are left."""
    def at(step): N = (Z / step).round(); top = th.stack([x.abs().amax(1) for x in N.split(BLOCKS, 1)], 2); b = th.where(top > 0, 1 + (top + 1).log2().ceil(), 0.); n = b.new_tensor(BLOCKS); return N * step, int((b * n + 4).sum()), int(((b > 0) * n).sum())
    low, high = 1e-9, Z.abs().max().item()
    for _ in range(40): mid = (low * high) ** .5; low, high = (low, mid) if at(mid)[1] <= room else (mid, high)
    return at(high)
def folds(p, y): w, b, a, s, c = p; t = y @ w.T + b; r = th.sqrt(1 + t * t); return th.cat([(c + y @ s - (r - th.sqrt(1 + b * b)) @ a)[:, None], s - (a * t / r) @ w], 1)  # value and slopes at y
def fitted(p, y, goal, u, moving, steps=100):
    """The moving parts of p by damped Gauss-Newton steps on values and slopes, samples weighted by u. Also what is left."""
    sizes = [x.numel() for x in p]; cut = lambda z: [x.view(q.shape) for x, q in zip(z.split(sizes), p)]; free = th.cat([th.full((n,), i in moving, device=D) for i, n in enumerate(sizes)]); k = u.sqrt()[:, None]; z = th.cat([x.flatten() for x in p]); damp = .01
    miss = lambda z: th.cat([((folds(cut(z), y) - goal) * k).flatten(), 1e-4 * th.cat([z[:sizes[0] + sizes[1]], 100 * cut(z)[2]])]); table = th.func.jacfwd(miss); e = miss(z)
    for _ in range(steps):
        j = table(z)[:, free]; H, h = j.T @ j, j.T @ e
        while damp < 1e9:
            new = z.clone(); new[free] -= th.linalg.solve(H + damp * th.diag(H.diagonal() + 1e-12), h); f = miss(new)
            if f @ f < e @ e: break
            damp *= 4
        else: break
        done = f @ f > (1 - 1e-5) * (e @ e); z, e, damp = new, f, max(damp / 3, 1e-9)
        if done: break
    return cut(z), (e @ e).item()
def shape(d, v, g, sd, u=None):
    """The note but for its level, from values v and slopes g at weights d away from its anchor, weighted by u. Also its size in bytes and the multiply-adds of an answer."""
    q = DIRECTIONS; d, v, g = d[:, 16:].double() / sd, v.double(), g[:, 16:].double() * sd; u = th.ones_like(v) if u is None else u.double(); u = u / u.sum(); r = u.sqrt()[:, None]; m = u @ g; U = th.linalg.svd((g - m) * r, full_matrices=False)[2][:q - 1]; left = m - U.T @ (U @ m); X = th.cat([U, left[None] / left.norm()])  # curved directions and what they leave of the mean slope
    size = th.cat([u @ ((g - m) @ U.T) ** 2, (left @ left)[None]]).sqrt(); size = rounded(size, 16); Y = (X * size[:, None]).view(q, 26, 16); Q = rounded(th.linalg.eigh(th.einsum("qij,qil->jl", Y, Y))[1][:, -PATTERNS:]); Z, bits, kept = packed(Y @ Q @ th.linalg.inv(Q.T @ Q), 8 * BYTES - FIXED); B = (Z @ Q.T).flatten(1) / size[:, None]
    y, s = d @ B.T, g @ B.T @ th.linalg.inv(B @ B.T); goal = th.cat([v[:, None], s], 1); H = th.linalg.lstsq((y - u @ y) * r, (s - u @ s) * r).solution; e, E = th.linalg.eigh((H + H.T) / 2); tries = []
    for seed in range(STARTS): G = th.Generator(device=D).manual_seed(seed); w, b = (th.randn(*n, generator=G, dtype=th.double, device=D) for n in ((FOLDS, q), (FOLDS,))); w = w * .15; w[:q] = E.T * .5; a = th.full_like(b, 1e-3); a[:q] = (-e).clamp(min=1e-6) * 4; tries.append(fitted([w, b * .1, a, u @ s, v.max()], y, goal, u, range(5)))  # from the best quadratic
    p = min(tries, key=lambda t: t[1])[0]
    for i in range(3): p[i] = rounded(p[i]); p = fitted(p, y, goal, u, range(i + 1, 5))[0]  # what is not yet rounded makes up for what is
    return [B / sd, *p], (bits + FIXED) / 8, 416 * PATTERNS + kept + FOLDS * (q + 3) + q
def read(note, d):
    """Accuracy of copies whose weights are d away from the note's anchor."""
    B, *p = note; return folds(p, d[:, 16:].double() @ B.T)[:, 0]
def level(note, W, sd, away=0, seed=1, valued=128, best=24):
    """Set level and slope at noisy copies of W the note was not fitted to: three leaders at all of them, the best reading at some. away is W minus the anchor."""
    d = cloud(valued, sd, seed)[th.arange(valued, device=D).view(2, -1).T.flatten()]; v = curve.values(W + d, 3, 128, 256).double(); lift = curve.reading(W + d[:best])[0].double() - v[:best]; y = d[:best, 16:].double() @ note[0].T; tilt = th.linalg.solve(y.T @ y + 3 * th.eye(DIRECTIONS, device=D), y.T @ (lift - lift.mean()))
    note[4] = rounded(note[4] + tilt, 16); note[5] = note[5] + (v - read(note, away + d)).mean() + lift.mean(); return note
def write(W, sd, sloped=768):
    """The note of a finished network, anchored at its weights, its size and its cost."""
    d = cloud(sloped, sd, 0); note, *size = shape(d, *curve.slopes(W + d), sd); return level(note, W, sd), *size
