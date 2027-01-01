"""A note of at most 1,728 bytes on one network W that gives the accuracy of its noisy copies W + d, all weights, for about two forward passes. Written from the weights alone, no input is run and nothing is fitted to a truth.

1. Slopes of the three-place calculation (places.py) at 24 noisy copies, and at 23 points along the directions these give. Together they show the DIRECTIONS along which a copy's weights matter.
2. The calculation at + and - 2 sd along each makes the gap of every last point a quadratic in the copy's DIRECTIONS numbers y. What that misses at the 47 points is smooth and taken out by one quadratic. This response answers any y for little.
3. Folds and a curvature for every direction (folds.py) are fitted to its answers and slopes, rounded to whole numbers and coded (pack.py).
4. The level is that of the calculation at 24 other copies, for the directions know the first ones too well, plus the mean step to the fine level (orders.py) at 8 of them, each on other arrival orders, plus the steps to its smaller cells at W."""
import sys, numpy as np, torch as th
import places, orders, folds, pack
D = places.D; DIRECTIONS, FOLDS, PATTERNS, BYTES, SAMPLES, ALONG, FAR, BEND, REACH = 24, 24, 8, 1728, 768, 16, 3., 2., 4.; BLOCKS = slice(0, 16), slice(16, 26); dd = dict(dtype=th.double, device=D)
STEP = dict(fold=.02, place=.025, height=2**-15, curve=2**-15, slope=2**-14, level=2**-15, pattern=1 / 63)
def cloud(n, seed): d = th.randn(n // 2, 432, generator=th.Generator(device=D).manual_seed(seed), device=D); return th.cat([d, -d]).double()
pad = lambda x: th.nn.functional.pad(x, (16, 0))
def slopes(W, at_once=4):
    """Accuracy by soft gaps and its slopes in the recurrent and output weights."""
    out = []
    for w in W.split(at_once):
        with th.enable_grad(): w = w.clone().requires_grad_(); v = places.read(w, places.curves(w))[1]; g = th.autograd.grad(v.sum(), w)[0][:, 16:]
        out.append((v.detach().double(), g.double()))
    return [th.cat(v) for v in zip(*out)]
def explore(W, sd):
    """Points in units of sd, soft accuracy and slopes there, and the directions along which slopes vary, the last being what the others leave of the mean slope."""
    def span(rows, m, k): U = th.linalg.svd(rows, full_matrices=False)[2][:k]; r = m - U.T @ (U @ m); return th.cat([U, r[None] / r.norm()])
    e = cloud(24, 0)[:, 16:]; v, g = slopes(W + pad(e * sd).float()); g = g * sd; m = g.mean(0); z = FAR * span(g - m, m, ALONG - 1); v2, g2 = slopes(W + pad(z * sd).float()); g2 = g2 * sd; return th.cat([e, z]), th.cat([v, v2]), th.cat([g, g2]), span(th.cat([(g2 - m) / FAR, (g - m) / 24**.5]), m, DIRECTIONS - 1)
@th.no_grad()
def response(W, sd, at, v, g, X, rivals=3):
    """A function that gives accuracy and slopes at any y."""
    runs = [(w[None], places.parts(w[None])[1] @ places.curves(w[None])) for w in th.cat([W[None], W + pad(th.cat([X, -X]) * BEND * sd).float()])]; q = len(X); tab = []; sure = 0  # gaps further than REACH sd from zero do not turn
    for i in places.blocks(size=10000):
        g0, k, sp, w = places.gaps(*runs[0], i); G = th.cat([places.gaps(*r, i)[0] for r in runs[1:]]); g0 = g0[0]; L, H = (G[:q] - G[q:]) / 2 / BEND, (G[:q] + G[q:] - 2 * g0) / BEND**2; z, j = (g0 / (L.pow(2).sum(0).sqrt() + 1e-9)).scatter(1, k[:, None, None].expand(-1, 1, g0.shape[2]), th.inf).topk(rivals, 1, largest=False); ok = (w > 0) & (abs(z[:, 0]) < REACH); sure = sure + (w * (z[:, 0] >= REACH)).sum().double()
        tab.append((g0.gather(1, j).mT[ok], *(x.gather(2, j[None].expand(q, -1, -1, -1)).permute(1, 3, 2, 0)[ok] for x in (L, H)), w[ok], places.SOFT * sp[0][ok]))
    g0, L, H, w, width = (th.cat(x) for x in zip(*tab)); LH = th.cat([L, H], 2).flatten(0, 1); del tab, L, H
    def bent(y, part=16):
        out = []
        for z in y.float().split(part):
            t = ((LH @ th.cat([z, z * z / 2], 1).T).view(*g0.shape, -1) + g0[..., None]).min(1); e = t.values / width[:, None]; c = th.exp(-e * e / 2) * .3989423 / width[:, None] * w[:, None]; s = 0
            for r in range(rivals): hit = c * (t.indices == r); i = (hit > 1e-3 * w[:, None]).any(1); s = s + hit[i].T @ LH.view(len(w), rivals, -1)[i, r]
            out.append((sure + w @ th.special.ndtr(e), s[:, :q] + s[:, q:] * z))
        return [th.cat(x).double() for x in zip(*out)]
    y = at @ X.T; b, s = bent(y); i, j = th.triu_indices(q, q, device=D); n = len(y); half = th.where(i == j, .5, 1.); J = th.zeros(n, 1 + q, 1 + q + len(i), **dd); J[:, 0] = th.cat([y.new_ones(n, 1), y, y[:, i] * y[:, j] * half], 1); J[:, 1:, 1:1 + q] = th.eye(q, **dd); k = th.arange(q, device=D)[:, None]; J[:, 1:, 1 + q:] = y[:, None, j] * (i == k) + y[:, None, i] * ((j == k) & (i != j)); J = J.flatten(0, 1)
    c = th.linalg.solve(J.T @ J + th.diag(th.cat([y.new_full((1 + q,), 1e-6), y.new_full((len(i),), 30.)])), J.T @ th.cat([(v - b)[:, None], g @ X.T - s], 1).flatten()); Q = th.zeros(q, q, **dd); Q[i, j] = c[1 + q:]; Q = Q + Q.T - th.diag(Q.diagonal())
    def F(y): b, s = bent(y); return b + c[0] + y @ c[1:1 + q] + ((y @ Q) * y).sum(1) / 2, s + c[1:1 + q] + y @ Q
    return F
ints = lambda x, step: (x / step).round().long().cpu().numpy(); NAMES = "fold", "place", "height", "slope", "curve"
def directions(Z, Q): B = (th.as_tensor(Z, **dd) @ (th.as_tensor(Q, **dd) * STEP["pattern"]).T).flatten(1); return B / B.norm(dim=1, keepdim=True).clamp(min=1e-9)
def widths(Z):
    """A width for every direction and one for every pattern and block of receivers, whose sums code Z in few bits. Also the bits."""
    part = [[Z[k][b][:, p] for p in range(PATTERNS) for b in BLOCKS] for k in range(len(Z))]; fit = lambda w: int(np.clip(w, 0, pack.WIDE - 1)); r = [round(np.mean([pack.best(x) for x in row])) for row in part]
    for _ in range(3): c = [min(range(-20, 21), key=lambda c: sum(pack.price(row[j], fit(r[k] + c)) for k, row in enumerate(part))) for j in range(2 * PATTERNS)]; r = [min(range(pack.WIDE), key=lambda w: sum(pack.price(x, fit(w + c[j])) for j, x in enumerate(row))) for row in part]
    return r, c, [(fit(r[k] + c[j]), x) for k, row in enumerate(part) for j, x in enumerate(row)]
def coded(Z, Q, rest, level):
    r, c, body = widths(Z); one = lambda v: [(None, pack.best(v), pack.WIDE), (pack.best(v), v)]; return pack.encode([*one(Q), *((None, x, pack.WIDE) for x in r), *((None, x + 20, 41) for x in c), *body, *(y for k in range(DIRECTIONS) for y in one(rest[0][:, k])), *(y for v in rest[1:] for y in one(v)), (None, int(round(level / STEP["level"])), 1 << 16)])
def decoded(data):
    R = pack.Reader(data); one = lambda n: R.numbers(n, R.number(pack.WIDE)); Q = one(16 * PATTERNS).reshape(16, PATTERNS); r = [R.number(pack.WIDE) for _ in range(DIRECTIONS)]; c = [R.number(41) - 20 for _ in range(2 * PATTERNS)]; Z = np.zeros((DIRECTIONS, 26, PATTERNS), int)
    for k in range(DIRECTIONS):
        for j in range(2 * PATTERNS): b = BLOCKS[j % 2]; Z[k, b, j // 2] = R.numbers(b.stop - b.start, int(np.clip(r[k] + c[j], 0, pack.WIDE - 1)))
    w = np.stack([one(FOLDS) for _ in range(DIRECTIONS)], 1); rest = [w, one(FOLDS), one(FOLDS), one(DIRECTIONS), one(DIRECTIONS)]; return directions(Z, Q), [*(th.as_tensor(v * STEP[k], **dd) for k, v in zip(NAMES, rest)), th.tensor([R.number(1 << 16) * STEP["level"]], **dd)], int((Z != 0).sum())
def read(data, d): B, p, _ = decoded(data); return folds.answer(p, d[:, 16:].double() @ B.T)[0]  # accuracy of copies W + sd x d, from the bytes
def cost(data): return (416 * PATTERNS + decoded(data)[2] + FOLDS * (DIRECTIONS + 2) + 3 * DIRECTIONS) / 2880  # forward passes an answer
def shape(F, X, seed=3):
    """The note but for its level: everything as whole numbers. Directions are the principal axes of the response's slopes, as long as the slopes along them are large, in steps of one size, as small as the room allows."""
    d = cloud(SAMPLES, seed)[:, 16:]; v, s = F(d @ X.T); g = s @ X; S, V = th.linalg.svd(s / SAMPLES**.5, full_matrices=False)[1:]; Y = (S[:, None] * (V @ X)).view(-1, 26, 16); Q = th.linalg.eigh(th.einsum("qij,qil->jl", Y, Y))[1][:, -PATTERNS:].flip(1); Qi = ints(Q, STEP["pattern"]); Q = th.as_tensor(Qi * STEP["pattern"], **dd); Y = Y @ Q @ th.linalg.inv(Q.T @ Q)
    def data(Z): B = directions(Z, Qi); return d @ B.T, v, g @ B.T @ th.linalg.pinv(B @ B.T, hermitian=True)
    def start(y, s): z = y - y.mean(0); H = th.linalg.solve(z.T @ z + 1e-3 * SAMPLES * th.eye(DIRECTIONS, **dd), z.T @ (s - s.mean(0))); e, E = th.linalg.eigh((H + H.T) / 2); G = th.Generator(device=D).manual_seed(0); w, b = (.1 * th.randn(*n, generator=G, **dd) for n in ((FOLDS, DIRECTIONS), (FOLDS,))); return [w + .5 * E.T[:FOLDS], b, (-e[:FOLDS]).clamp(min=1e-6) * 2, s.mean(0), 0 * e, v.max()[None]]
    snap = lambda p: [ints(x, STEP[k]) for x, k in zip(p, NAMES)]; whole = lambda Z, p: len(coded(Z, Qi, snap(p), .5)); size = lambda Z: sum(pack.price(x, w) for w, x in widths(Z)[2]) / 8
    Z = ints(Y, Y.abs().max().item() / 400); t = data(Z); p = folds.fitted(start(t[0], t[2]), *t, range(6), 30); room = BYTES - 4
    for _ in range(3):
        other = whole(Z, p) - size(Z); low, high = 1e-9, Y.abs().max().item()
        for _ in range(24): mid = (low * high) ** .5; low, high = (low, mid) if size(ints(Y, mid)) + other <= room else (mid, high)
        Z = ints(Y, high); p = folds.fitted(p, *data(Z), range(6), 8)
    while True:  # round one kind after another, what is not yet rounded makes up for it
        t, r = data(Z), list(p)
        for i, free in ((0, (1, 2, 3, 4, 5)), (1, (2, 3, 4, 5)), (2, (3, 4, 5)), (4, (3, 5)), (3, (5,))): r[i] = (r[i] / STEP[NAMES[i]]).round() * STEP[NAMES[i]]; r = folds.fitted(r, *t, free, 8)
        if whole(Z, r) <= BYTES: return Z, Qi, snap(r), r[5].item()
        high *= 1.02; Z = ints(Y, high)
ROUGH = (6, 6, 1); FINER = (8, 8, 1), (6, 6, 4), (6, 6, 3, 1)
@th.no_grad()
def level(W, sd, data):
    """What the note must be raised by."""
    d = cloud(24, 9); up, steps = [], []
    for k, w in enumerate((W + sd * d).float()):
        A = places.curves(w[None]); up.append(places.read(w[None], A)[0].item())
        if k % 12 < 4: steps.append((orders.by_lines(w, 6, ROUGH, k) - orders.by_places(w, 6, A[0], 3, k)).mean().item())
    rough = orders.by_lines(W, 6, ROUGH); return np.mean(up) - read(data, d).mean().item() + np.mean(steps) + sum((orders.by_lines(W, 6, B) - rough).mean().item() for B in FINER)
def write(W, sd): X = explore(W, sd); Z, Q, rest, c = shape(response(W, sd, *X), X[-1]); return coded(Z, Q, rest, c + level(W, sd, coded(Z, Q, rest, c)))
