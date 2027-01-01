"""A note of at most 1,728 bytes on one network W that gives the accuracy of its noisy copies W + d, all weights, for about two forward passes. Written from the weights alone, no input is run and nothing is fitted to a truth.

1. Slopes of the three-place calculation (places.py) at 24 noisy copies, and at 23 points along the directions these give. Together they show the DIRECTIONS along which a copy's weights matter.
2. The calculation at + and - 2 sd along each makes the gap of every last point a quadratic in the copy's DIRECTIONS numbers y. What that misses at the 47 points is smooth and taken out by one quadratic. This response answers any y for little.
3. Folds and a curvature for every direction (folds.py) are fitted to its answers and slopes, rounded to whole numbers and coded (pack.py).
4. The level is that of the calculation at the 24 copies, plus the mean step to the fine level (orders.py) at 12 of them, each on other arrival orders, plus the steps to its smallest cells at W."""
import sys, numpy as np, torch as th
import places, orders, folds, pack
D = places.D; DIRECTIONS, FOLDS, PATTERNS, BYTES, SAMPLES, FAR, BEND = 24, 24, 8, 1728, 768, 3., 2.; BLOCKS = slice(0, 16), slice(16, 26); dd = dict(dtype=th.double, device=D)
STEP = dict(fold=.02, place=.025, height=2**-15, curve=2**-15, slope=2**-14, level=2**-15, pattern=1 / 63)
def cloud(n, seed): d = th.randn(n // 2, 432, generator=th.Generator(device=D).manual_seed(seed), device=D); return th.cat([d, -d]).double()
pad = lambda x: th.nn.functional.pad(x, (16, 0))
def slopes(W, at_once=4):
    """Accuracy by sign and its slopes in the recurrent and output weights, by soft gaps, with the curves they came from."""
    out = []
    for w in W.split(at_once):
        with th.enable_grad(): w = w.clone().requires_grad_(); A = places.curves(w); hard, soft = places.read(w, A); g = th.autograd.grad(soft.sum(), w)[0][:, 16:]
        out.append((hard.detach(), soft.detach().double(), g.double(), A.detach()))
    return [th.cat(v) for v in zip(*out)]
def explore(W, sd):
    """Copies in units of sd, soft accuracy and slopes there, accuracy by sign and curves at the noisy ones, and the directions, the last being what the others leave of the mean slope."""
    def span(rows, m, k): U = th.linalg.svd(rows, full_matrices=False)[2][:k]; r = m - U.T @ (U @ m); return th.cat([U, r[None] / r.norm()])
    e = cloud(24, 0)[:, 16:]; hard, v, g, A = slopes(W + pad(e * sd).float()); g = g * sd; m = g.mean(0); z = FAR * span(g - m, m, DIRECTIONS - 2); _, v2, g2, _ = slopes(W + pad(z * sd).float()); g2 = g2 * sd; return th.cat([e, z]), th.cat([v, v2]), th.cat([g, g2]), hard, A, span(th.cat([(g2 - m) / FAR, (g - m) / 24**.5]), m, DIRECTIONS - 1)
@th.no_grad()
def response(W, sd, at, v, g, X, rivals=3):
    """A function that gives accuracy and slopes at any y."""
    runs = [(w[None], places.curves(w[None])) for w in th.cat([W[None], W + pad(th.cat([X, -X]) * BEND * sd).float()])]; q = len(X); tab = []
    for i in places.blocks(size=10000):
        g0, k, sp, w = places.gaps(*runs[0], i); G = th.cat([places.gaps(*r, i)[0] for r in runs[1:]]); g0 = g0[0]; L, H = (G[:q] - G[q:]) / 2 / BEND, (G[:q] + G[q:] - 2 * g0) / BEND**2; j = (g0 / (L.pow(2).sum(0).sqrt() + 1e-9)).scatter(1, k[:, None, None].expand(-1, 1, g0.shape[2]), th.inf).topk(rivals, 1, largest=False).indices; ok = w > 0
        tab.append((g0.gather(1, j).mT[ok], *(x.gather(2, j[None].expand(q, -1, -1, -1)).permute(1, 3, 2, 0)[ok] for x in (L, H)), w[ok], places.SOFT * sp[0][ok]))
    g0, L, H, w, width = (th.cat(x) for x in zip(*tab)); LH = th.cat([L, H], 2).flatten(0, 1); del tab
    def bent(y, part=16):
        out = []
        for z in y.float().split(part): u = (LH @ th.cat([z, z * z / 2], 1).T).view(*g0.shape, -1) + g0[..., None]; t = u.min(1); e = t.values / width[:, None]; c = th.exp(-e * e / 2) * .3989423 / width[:, None] * w[:, None]; s = sum((c * (t.indices == r)).T @ th.cat([L[:, r], H[:, r]], 1) for r in range(rivals)); out.append((w @ th.special.ndtr(e), s[:, :q] + s[:, q:] * z))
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
@th.no_grad()
def lifted(W, sd, e, hard, A):
    """Steps to the fine level: their mean at twelve of the noisy copies, and the last ones at W."""
    half = len(e) // 2; pick = [*range(6), *range(half, half + 6)]; rough = [(orders.by_lines(w, 6, orders.ROUGH, k) - orders.by_places(w, 6, A[i], 3, k)).mean().item() for k, i in enumerate(pick) for w in [(W + sd * pad(e[i])).float()]]; last = orders.by_lines(W, 6, orders.DEEP) + orders.by_lines(W, 6, orders.THIRD) - orders.by_lines(W, 6, orders.MAIN) - orders.by_lines(W, 6, orders.ROUGH); return float(np.mean(rough)) + last.mean().item()
def write(W, sd):
    at, v, g, hard, A, X = explore(W, sd); F = response(W, sd, at, v, g, X); Z, Q, rest, level = shape(F, X); e = at[:24]; flat = read(coded(Z, Q, rest, level), pad(e)); return coded(Z, Q, rest, level + (hard - flat).mean().item() + lifted(W, sd, e, hard, A))
