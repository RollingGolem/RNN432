"""A note of at most 1,728 bytes on one network W that gives the accuracy of its noisy copies W + d, all weights, for about two forward passes. Written from the weights alone, no input is run and nothing is fitted to a truth.

1. Slopes of the calculation with two and three known places (places.py) at noisy copies show the DIRECTIONS along which a copy's weights matter.
2. Runs with three places along these directions give a response for any numbers y a copy has in them. Steps to the fine level (orders.py) along the first two tilt it.
3. Folds and a curvature for every direction (folds.py) are fitted to what it says at SAMPLES copies, rounded to whole numbers and coded (pack.py).
4. The level is that of other copies, all weights, fine level and smallest cells included."""
import sys, numpy as np, torch as th
import places, orders, folds, pack
D = places.D; DIRECTIONS, FOLDS, PATTERNS, BYTES, SAMPLES, PAIRED, BEND, POINTS, FINE = 24, 24, 10, 1728, 1024, 4, 2.3, 25000, 2.; AXES = 0, 1, 2; ROUGH = (6, 6, 1); PROBES = (2, 192, 1.), (3, 8, 3**.5); dd = dict(dtype=th.double, device=D)
def cloud(n, seed): d = th.randn(n // 2, 432, generator=th.Generator(device=D).manual_seed(seed), device=D); return th.cat([d, -d]).double()
pad = lambda x: th.nn.functional.pad(x, (16, 0))
def slopes(W, K=3, at_once=2):
    """Accuracy by soft gaps and its slopes in the recurrent and output weights."""
    out = []
    for w in W.split(at_once):
        with th.enable_grad(): w = w.clone().requires_grad_(); v = places.read(w, places.curves(w, K), K)[1]; g = th.autograd.grad(v.sum(), w)[0][:, 16:]
        out.append((v.detach().double(), g.double()))
    return [th.cat(v) for v in zip(*out)]
def explore(W, sd):
    """The DIRECTIONS along which a copy's weights matter most, from many slopes of the two-place calculation and a few of the three-place one."""
    g = [slopes((W + sd * cloud(n, seed)).float(), K)[1] * weight for seed, (K, n, weight) in enumerate(PROBES)]; return th.linalg.svd(th.cat(g), full_matrices=False)[2][:DIRECTIONS]
def terms(y): i, j = th.tril_indices(PAIRED, PAIRED, -1); return th.cat([y.new_ones(len(y), 1), y, y * y, y[:, i] * y[:, j]], 1)
def grid():
    """Where the calculation is run: at no noise, BEND sd up and down every direction, and up two of the first PAIRED at once. As many points as there are terms."""
    E = BEND * th.eye(DIRECTIONS, **dd); i, j = th.tril_indices(PAIRED, PAIRED, -1); return th.cat([0 * E[:1], E, -E, E[i] + E[j]])
def response(W, sd, X, runs, y, parts=16, rows=6000, at_once=16):
    """Three-place accuracy and its slopes at many y, for the copies W + sd y X. The curves after nine inputs are polynomials in y that go through the runs. The last step is exact, at POINTS points drawn by weight and by how easily their answer turns, other ones for each part of the y, and counts the change from y = 0."""
    q = len(X); B = th.stack([places.parts(w[None])[1][0] @ A for w, A in runs]); C = (th.linalg.inv(terms(grid())).float() @ B.flatten(1)).view(B.shape); del B
    a, _, O = places.parts(W[None]); O = th.cat([O[:, 0], sd * X[:, 256:].float().view(-1, 10, 16)]); child, par, table, f0, x, _, w, _, _, second = places.ways(10, 3, places.POINTS[3][1]); v, g, base = th.zeros(len(y), **dd), th.zeros(y.shape, **dd), 0; shift = np.random.default_rng(0)
    for r in th.randperm(len(child), generator=th.Generator(device=D).manual_seed(0), device=D).split(rows):
        ok = w[table[r]] > 0; S = (C[:, par[r]] @ f0[table[r]].mT).mT[:, ok]; S[0] += x[table[r]][ok][:, None] * a[0, 0, :, 0]; ww = w[table[r]][ok]; k = second[child[r] % len(second)][:, None].expand(ok.shape)[ok]
        h = th.relu(S[0]); s = h @ O[0].T; gap, rival = (s.gather(1, k[:, None]) - s).scatter(1, k[:, None], th.inf).min(1); turn = th.einsum("pu,ipu->ip", (O[0, k] - O[0, rival]) * (h > 0), S[1:1 + q]) + th.einsum("ipu,pu->ip", O[1:, k] - O[1:, rival], h); rare = th.exp(-(gap / (turn.norm(dim=0) + 1e-9)).pow(2) / 4).clamp(min=.05); cum = (ww * rare).double().cumsum(0); each = cum[-1].item() / POINTS * len(child) / len(r)
        for part in range(parts):
            u = shift.random(); p = th.searchsorted(cum, th.arange(u * each, cum[-1].item(), each, **dd)).clamp(max=len(cum) - 1); Sp, wp, kp = S[:, p], each / rare[p], k[p][None, :, None]
            def value(y): s = th.relu(th.einsum("nf,fpu->npu", terms(y), Sp)) @ th.einsum("nq,qou->nuo", th.cat([y[:, :1] * 0 + 1, y], 1), O); kk = kp.expand(len(y), -1, 1); return places.step((s.gather(2, kk) - s).scatter(2, kk, th.inf).amin(2) / (places.SOFT * s.detach().std(2) + 1e-9)) @ wp
            zero = value(0 * y[:1].float()).double()
            for mine in th.arange(part, len(y), parts, device=D).split(at_once):
                with th.enable_grad(): z = y[mine].float().requires_grad_(); u = value(z); g[mine] += th.autograd.grad(u.sum(), z)[0].double()
                v[mine] += u.detach().double() - zero
        base = base + (places.step(gap / (places.SOFT * s.std(1) + 1e-9)) @ ww).double()
    return v + base, g
worth = lambda n: 2 ** (-n / 32 - 8)  # the step of accuracy that every rounding stands for
def directions(Z, Q): B = (th.as_tensor(Z, **dd) @ (th.as_tensor(Q, **dd) / 63).T).flatten(1); return B / B.norm(dim=1, keepdim=True).clamp(min=1e-9)
def units(n, m):
    """Heights of the folds, and what a whole number stands for in their vectors and places, in curvatures and in slopes."""
    a = np.where(m < 64, 1., -1.) * 2 ** (-(m % 64) / 4); return a, FINE * worth(n) / abs(a), FINE * worth(n)
def coded(n, Q, Z, m, w, b, h, s, level): return pack.encode([(None, n, 512), (Q, ()), (Z, AXES), *((None, x, 128) for x in m), (w, AXES[:2]), (b, ()), (h, ()), (s, ()), (None, int(round(level * 2**15)), 1 << 16)])
def decoded(data):
    R = pack.Reader(data); n, Q, Z, m = R.number(512), R.array((16, PATTERNS)), R.array((DIRECTIONS, 26, PATTERNS), AXES), np.array([R.number(128) for _ in range(FOLDS)]); a, fold, step = units(n, m); w, b, h, s = R.array((FOLDS, DIRECTIONS), AXES[:2]) * fold[:, None], R.array(FOLDS) * fold, R.array(DIRECTIONS) * step, R.array(DIRECTIONS) * step; return directions(Z, Q), [th.as_tensor(np.atleast_1d(x), **dd) for x in (w, b, a, s, h, R.number(1 << 16) / 2**15)], int((Z != 0).sum())
def read(data, d): B, p, _ = decoded(data); return folds.answer(p, d[:, 16:].double() @ B.T)[0]  # accuracy of copies W + sd x d, from the bytes
def cost(data): return (416 * PATTERNS + decoded(data)[2] + FOLDS * (DIRECTIONS + 2) + 3 * DIRECTIONS) / 2880  # forward passes an answer
def shape(d, v, s, X):
    """The note but for its level, everything as whole numbers. Directions are the principal axes of the response's slopes, as long as the slopes along them are large. Every number is rounded in steps worth the same accuracy, as small as the room allows."""
    g = s @ X; S, V = th.linalg.svd(s / SAMPLES**.5, full_matrices=False)[1:]; Y = (S[:, None] * (V @ X)).view(-1, 26, 16); Q = th.linalg.eigh(th.einsum("qij,qil->jl", Y, Y))[1][:, -PATTERNS:].flip(1); Qi = (Q * 63).round().long().cpu().numpy(); Q = th.as_tensor(Qi, **dd) / 63; Y = (Y @ Q @ th.linalg.inv(Q.T @ Q)).cpu().numpy(); t = lambda x: th.as_tensor(x, **dd); c = lambda x: x.cpu().numpy()
    def data(Z): B = directions(Z, Qi); return d @ B.T, v, g @ B.T @ th.linalg.pinv(B @ B.T, hermitian=True)
    def start(y, s): z = y - y.mean(0); H = th.linalg.solve(z.T @ z + 1e-3 * SAMPLES * th.eye(DIRECTIONS, **dd), z.T @ (s - s.mean(0))); e, E = th.linalg.eigh((H + H.T) / 2); G = th.Generator(device=D).manual_seed(0); w, b = (.1 * th.randn(*n, generator=G, **dd) for n in ((FOLDS, DIRECTIONS), (FOLDS,))); a = th.full_like(b, 1e-3); k = min(FOLDS, DIRECTIONS); w[:k] += .5 * E.T[:k]; a[:k] = (-e[:k]).clamp(min=1e-6) * 2; return [w, b, a, s.mean(0), 0 * e, v.max()[None]]
    height = lambda a: np.clip(np.rint(-4 * np.log2(np.maximum(abs(a), 1e-9))), 0, 63).astype(int) + 64 * (a < 0)
    def whole(n, p): m = height(c(p[2])); _, fold, step = units(n, m); return m, pack.near(c(p[0]) / fold[:, None], AXES[:2]), np.rint(c(p[1]) / fold).astype(int), np.rint(c(p[4]) / step).astype(int), np.rint(c(p[3]) / step).astype(int)
    size = lambda n, Z, p: (lambda m, w, b, h, s: 25 + 7 * FOLDS + pack.bits(Qi, ()) + pack.bits(Z, AXES) + pack.bits(w, AXES[:2]) + sum(pack.bits(x, ()) for x in (b, h, s)))(*whole(n, p)) / 8
    Z = np.rint(Y / worth(300)).astype(int); x = data(Z); p = folds.fitted(start(x[0], x[2]), *x, range(6), 30)
    for _ in range(3):
        low, high = 0, 511  # the finest step that fits
        while low < high: n = (low + high + 1) // 2; low, high = (n, high) if size(n, pack.near(Y / worth(n), AXES), p) <= BYTES - 2 else (low, n - 1)
        n = low; Z = pack.near(Y / worth(n), AXES); p = folds.fitted(p, *data(Z), range(6), 8)
    while True:  # round one kind after another, what is not yet rounded makes up for it
        x = data(Z); m = height(c(p[2])); a, fold, step = units(n, m); r = folds.fitted([*p[:2], t(a), *p[3:]], *x, (0, 1, 3, 4, 5), 8); w = pack.near(c(r[0]) / fold[:, None], AXES[:2]); r[0] = t(w * fold[:, None]); r = folds.fitted(r, *x, (1, 3, 4, 5), 8); b = np.rint(c(r[1]) / fold).astype(int); r[1] = t(b * fold); r = folds.fitted(r, *x, (3, 4, 5), 4); h = np.rint(c(r[4]) / step).astype(int); r[4] = t(h * step); r = folds.fitted(r, *x, (3, 5), 4); s = np.rint(c(r[3]) / step).astype(int); r[3] = t(s * step); r = folds.fitted(r, *x, (5,), 4)
        if len(coded(n, Qi, Z, m, w, b, h, s, .5)) <= BYTES: return [n, Qi, Z, m, w, b, h, s], r[5].item()
        n -= 1; Z = pack.near(Y / worth(n), AXES)
def step(w, A, shift=0, B=orders.MAIN): return (orders.by_lines(w, 6, B, shift) - orders.by_places(w, 6, A, 3, shift)).mean().item()  # from three places to the fine level
def tilt(runs):
    """The step along the two strongest directions, as lines and squares: what it adds at any y, and its slopes."""
    zero, up, down = (th.tensor([step(*runs[i], B=ROUGH) for i in k], **dd) for k in ((0,), (1, 2), (1 + DIRECTIONS, 2 + DIRECTIONS))); L, H = (up - down) / 2 / BEND, (up + down - 2 * zero) / BEND**2
    return lambda y: (y[:, :2] @ L + y[:, :2] ** 2 @ H / 2, th.nn.functional.pad(L + y[:, :2] * H, (0, y.shape[1] - 2)))
def level(W, sd, e, v, u):
    """What copies e have on average beyond the response v and the tilt u there: all weights instead of some directions, the fine level, and its smaller cells on a few orders. Every copy has its own orders and points."""
    up, steps, finer = [], [], []
    for k, w in enumerate((W + sd * e).float()):
        A = places.curves(w[None]); up.append((places.read(w[None], A, salt=k)[0] - v[k]).item()); lines = lambda B: orders.by_lines(w, 5, B, k).mean().item()
        if k % 12 < 3: steps.append(step(w, A[0], k) - u[k].item())
        if k % 12 < 2: finer.append(lines(orders.DEEP) + lines(orders.THIRD) - 2 * lines(orders.MAIN))
    return np.mean(up) + np.mean(steps) + np.mean(finer)
@th.no_grad()
def write(W, sd):
    X = explore(W, sd); runs = [(w, places.curves(w[None])[0]) for w in (W + sd * pad(grid() @ X)).float()]; d, e = cloud(SAMPLES, 3)[:, 16:], cloud(24, 9); y = th.cat([d, e[:, 16:].repeat_interleave(4, 0)]) @ X.T; v, g = response(W, sd, X, runs, y); u, h = tilt(runs)(y)
    rest, c = shape(d, (v + u)[:SAMPLES], (g + h)[:SAMPLES], X); return coded(*rest, c + level(W, sd, e, v[SAMPLES:].view(24, 4).mean(1), u[SAMPLES::4]))
