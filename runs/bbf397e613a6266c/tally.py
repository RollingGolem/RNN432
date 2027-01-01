"""Counts the multiply-adds of what runs, both sides of every derivative included.

Kernels and the fit count themselves while they run (az/reading.py, WORK). Torch's operations are added by its own counters, every product, quotient, power or root of single numbers as one, every exponential,
logarithm or normal integral as ten. Tables are the same for all networks and not counted, so a first call builds them. usage: tally.py NAME recounts some groups of every kernel, product by product in plain Python.
In crowded groups it also eliminates bends without news, which the kernel skips, and comes out up to half a percent higher."""
import sys
import numpy as np, torch as th
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode
ONE, TEN, PASS = {"mul", "mul_", "div", "div_", "pow", "square", "sqrt", "rsqrt", "reciprocal", "addcmul", "addcdiv"}, {"exp", "log", "log2", "log1p", "special_ndtr", "special_ndtri", "erf"}, 2880
class Single(TorchDispatchMode):
    n = 0
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out, name = func(*args, **(kwargs or {})), func.__name__.split(".")[0]; self.n += out.numel() * ((name in ONE) + 10 * (name in TEN)) if name in ONE | TEN else 0; return out
def counted(f, *a):
    """What f gives, and its work in forward passes of the network."""
    from az import reading as R
    before = R.WORK.item()
    with FlopCounterMode(display=False) as c, Single() as s: out = f(*a)
    return out, (R.WORK.item() - before + c.get_total_flops() / 2 + s.n) / PASS

up = lambda n: n + 3 & ~3; below = lambda n: sum(up(k) for k in range(n))  # rows are multiplied four numbers at a time
point = lambda n, m: (n + 16) * up(m) + 16 * up(n) + below(n)  # a formula of n bends at one point of m values
class Group:
    """A group before an input (formula f) and what the network chose there, in plain arrays."""
    def __init__(g, F, kept, a, R, m, rank, K):
        x = F.cpu().numpy(); cut = np.split(x, np.cumsum([192, 16 * K, 12 * K, K * K])); g.A, g.B, g.W, g.G = (c.reshape(s) for c, s in zip(cut, ((16, 12), (16, K), (K, 12), (K, K)))); g.n, b, s = int(x[-4:].view(np.int32)[0]), kept[0].cpu().numpy(), kept[1].cpu().numpy(); g.k, g.x, g.on = int(b[K + 16:K + 20].view(np.int32)[0]), s[:16 * (12 + K)].reshape(16, 12 + K), s[16 * (12 + K):]; g.code = [*b[:g.n], *b[K:K + 16]]; g.a, g.R, g.m, g.r, g.K = a, R, m, rank, K; g.cols = [*range(m), *range(12, 12 + g.k)]
    def row(g, j): return (g.W[j], g.G[j]) if j < g.n else (g.A[j - g.n], g.B[j - g.n])
    def compose(g):
        """Every value and bend after the input followed through the formula."""
        ops, n = 0, g.n; g.X = np.zeros((n + 16, 12 + g.K), np.float32)
        for at in g.cols:
            live, back = [], at - (at > g.r) if at < 12 and at != g.r else None
            for j, c in enumerate(g.code):
                if c == 0: continue
                L, H = g.row(j); t = L[back] if back is not None else g.a[j - n] if at == g.r and j >= n else 0.
                for i in live: t += H[i] * g.X[i, at]; ops += 1
                if c == 1: g.X[j, at] = t
                elif c < 64: g.X[j, at] = at == 10 + c
                else: g.X[j, at] = g.x[c - 64, at] + g.on[c - 64] * t; ops += 1
                if j < n and g.X[j, at] != 0: live.append(j)
            ops += 16 * np.count_nonzero(g.X[n:, at])
        return ops
    def grow(g, points):
        """The choice: points for signs, and if too many bends are undecided products of all pairs, elimination, and lines and bends for those that go."""
        K, J, M, N, m = g.K, g.K + 16, up(g.m), g.n + 16, g.m; ops = points * (16 + point(g.n, m - 1)); who, gone = [j for j, c in enumerate(g.code) if 1 < c < 64], [j for j, c in enumerate(g.code) if c >= 64]
        if gone:
            tiles = J // 4 * (J // 4 + 1) // 2 + M // 4 * (J // 4); ops += points * (16 + point(g.n, m - 1)) + tiles * 16 * (points + 1) + 272 * g.n + 4 * (g.n * (g.n - 1) // 2) + 32 * 16 + 4 * N
            ops += sum(4 * M for i in range(N) for _ in range(i // 4 * 4, J, 4)) + sum(1 + up(N - i // 4 * 4) for x in g.news for i in range(x + 1, N)) + sum(j + 3 for j in range(K))
            ops += sum(1 + up(j) for j in range(K) for i in range(j + 1, K)) + sum(1 + up(j) for j in range(K) for d in gone if who[j] < d) + len(gone) * (K * (K + 1) // 2 + K * M + m * m)
        return ops + g.compose()
    def back(g, D, K):
        """Slopes D of the formula after the input, back to those of every argument and then of every weight. Needs compose."""
        x = D.cpu().numpy(); A, B, W, G = (c.reshape(s) for c, s in zip(np.split(x, np.cumsum([192, 16 * K, 12 * K, K * K])), ((16, 12), (16, K), (K, 12), (K, K)))); n, N, ops = g.n, g.n + 16, 0; Y = np.zeros((N, 12 + K), np.float32)
        for at in g.cols:
            for j in range(N - 1, -1, -1):
                c = g.code[j]; t = np.float32(0)
                if c == 0: continue
                if 1 < c < 64: Y[j, at] = W[c - 2, at] if at < 12 else G[c - 2, at - 12]; continue
                if j >= n: t += g.R[:, j - n] @ (A[:, at] if at < 12 else B[:, at - 12]); ops += 16
                for l in range(j + 1 if j < n else N, N):
                    if Y[l, at] != 0: t += g.row(l)[1][j] * Y[l, at]; ops += 1
                if c >= 64: t *= g.on[c - 64]; ops += 1
                Y[j, at] = t
        row = 12 + up(g.k); return ops + row * (sum(1 for j in range(N) if g.code[j] for l in range(min(j, n)) if g.code[l] == 1 or g.code[l] >= 64) + 16 * sum(c == 1 or c >= 64 for c in g.code[n:]))
def answers(f, net, V, xs, places, K, slopes):
    """The last input on one path: points V of nine values with last inputs xs."""
    x = f.cpu().numpy(); A, B, W, G = (c.reshape(s) for c, s in zip(np.split(x, np.cumsum([192, 16 * K, 12 * K, K * K])), ((16, 12), (16, K), (K, 12), (K, K)))); n, ops = int(x[-4:].view(np.int32)[0]), 0; a, O = net[:16], net[272:].reshape(10, 16)
    for v, last in zip(V, xs):
        ops += point(n, 9) + len(last) * 220; h = np.zeros(K, np.float32)
        for k in range(n): h[k] = max(W[k] @ v + G[k, :k] @ h[:k], 0)
        z0 = A @ v + B @ h; d, some = np.zeros(16), False
        for y in last if slopes else ():
            z = np.maximum(z0 + a * y, 0); e = O @ z; own = places[0] if y > v[0] else 9 if y > v[1] else places[1]; others = np.where(np.arange(10) == own, -np.inf, e); c = others.argmax(); gap = (e[own] - others[c]) / (.02 * np.sqrt(max(((e - e.mean())**2).sum(), 0) / 9) + 1e-9)
            if abs(gap) < 4.5: some = True; ops += 85; d += np.where(z > 0, O[own] - O[c], 0)
        if some: ops += 16 * up(n) + sum(up(j) for j in range(n) if h[j] > 0) + 16 * (12 + up(n)) + sum(12 + up(j) for j in range(n) if h[j] > 0)
    return ops
if __name__ == "__main__":
    sys.path.insert(0, "."); from az import model, reading as R; th.set_grad_enabled(False); K = R.BENDS; net = np.concatenate([p.ravel() for p in model.load(sys.argv[1])]).astype(np.float32); W = R.weights(th.as_tensor(net, device="cuda")); a, RR = net[:16], net[16:272].reshape(16, 16); rng = np.random.default_rng(0); say = lambda name, k, p: print(f"{name}: the kernel counts {k}, plain Python {p}", "" if k == p else f"OFF BY {k / p - 1:+.2e}", flush=True)
    F, worth = {1: R.first(W, th.stack([W[0, :16] < 0, W[0, :16] > 0]).float())}, R.ahead(W); spent = lambda f: (lambda before: (f(), R.WORK.item() - before)[1])(R.WORK.item()); kept, chain = {}, {}
    def grow(m, tree, own): G = th.empty(1, len(tree) * (m + 1), R.FORM, device="cuda"); n = spent(lambda: R.run(f"grow<{K},{m}>", (G.shape[1], 1), W, worth[m], F[m - 1], F[m - 1].shape[1], G, G.shape[1], tree, *R.inner(m, R.POINTS, 0), np.float32(R.NEWS), np.float32(R.NOISE**2), *own)); return G, n
    for m in range(2, 10):
        t = R.orders(6)[1][m]; groups = len(t) * (m + 1); kept[m] = th.empty(groups, R.CHOICE, dtype=th.uint8, device="cuda"), th.empty(groups, R.SPARE, device="cuda"); F[m], _ = grow(m, R.whole(t), kept[m]); pick = rng.choice(len(t), min(len(t), 3), False); mine = 0; few = [th.empty(len(pick) * (m + 1), x.shape[1], dtype=x.dtype, device="cuda") for x in kept[m]]; _, real = grow(m, R.whole(t[pick]), few); crowded = 0
        for i, o in enumerate(pick):
            for k in range(m + 1): g = Group(F[m - 1][0, t[o, 0] * m + k - (t[o, 1] < k)], [x[i * (m + 1) + k] for x in few], a, RR, m, t[o, 1], K); g.news = [j for j, c in enumerate(g.code) if c > 1]; mine += g.grow(R.POINTS); crowded += max(g.code) >= 64
        say(f"input {m}, {len(pick) * (m + 1)} groups, {crowded} crowded, choice", real, mine)
    ends = R.every(6); first, rounds, V, X, w = R.outer(32, 4, 0)
    for path in rng.choice(ends.shape[1], 6, False):  # one path of a copy forth and back
        e = ends[:, [path]]; g9 = th.zeros(1, 1, R.FORM, device="cuda"); slope = th.zeros(1, 432, device="cuda"); out = th.empty(1, 1, 2, device="cuda"); s = e[0, 0, 2].item(); p = slice(first[s].item(), first[s].item() + 32 * rounds[s].item()); real = spent(lambda: R.run(f"finish<{K},4>", (1, 1), W, None, e, 1, F[9][:, [path]], *R.outer(32, 4, 0), out, g9, slope)); say(f"path {path}, last input with slopes", real, answers(F[9][0, path], net, V[p].cpu().numpy(), X[p].cpu().numpy(), e[0, 0, :2].tolist(), K, True)); at = int(path)
        for m in range(9, 1, -1):
            t = R.orders(6)[1][m]; o, k = at // (m + 1), at % (m + 1); up_ = int(t[o, 0] * m + k - (t[o, 1] < k)); g = Group(F[m - 1][0, up_], [x[at] for x in kept[m]], a, RR, m, t[o, 1], K); H, share, old = th.empty(1, 1, R.FORM, device="cuda"), th.empty(1, 1, K + 16, 12 + K, device="cuda"), th.zeros(1, 1, R.FORM, device="cuda"); args = W, R.whole([0]), R.whole([[[at, 0]]]), 1, R.whole(t[:, 1]), F[m - 1][:, [up_]], 1
            forth = spent(lambda: R.run(f"follow<{K},{m}>", (1, 1), *args, H, *kept[m], share)), g.compose(); back = spent(lambda: R.run(f"back<{K},{m}>", (1, 1), *args, g9, old, slope, *kept[m], share)), g.back(g9[0, 0], K); m in (9, 6, 3) and (say(f"   input {m}, a copy follows", *forth), say(f"   input {m}, slopes back", *back)); g9, at = old, up_
