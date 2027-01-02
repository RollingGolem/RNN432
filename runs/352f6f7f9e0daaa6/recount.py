"""usage: recount.py NAME...   The kernel of az/deduce.py done again in plain Python, in double precision and one product at a time, on cells of every depth: its count, the chance of a wrong answer, and leads with their slopes and bends.
First the closed form of the race against exponentials drawn at random."""
import sys
import numpy as np
COUNT = 0
def mul(a, b): global COUNT; COUNT += 1; return a * b
def div(a, b): global COUNT; COUNT += 1; return a / b
def scale(A, x): global COUNT; A = np.asarray(A, float); COUNT += A.size; return A * x  # an array by a number
def dot(a, b): global COUNT; COUNT += len(a); return float(np.dot(a, b))
class T:
    """A number with its derivatives along one direction, v[k] the k-th over k factorial."""
    def __init__(s, v): s.v = v
    def __add__(a, b): return T([x + y for x, y in zip(a.v, b.v)])
    def __sub__(a, b): return T([x - y for x, y in zip(a.v, b.v)])
    def __neg__(a): return T([-x for x in a.v])
    def __mul__(a, b): return T([sum(mul(a.v[i], b.v[k - i]) for i in range(k + 1)) for k in range(len(a.v))])
    def by(a, x): return T([mul(y, x) for y in a.v])
    def inverse(a):
        z = [div(1., a.v[0])]
        for k in range(1, len(a.v)): z.append(mul(-z[0], sum(mul(a.v[i], z[k - i]) for i in range(1, k + 1))))
        return T(z)
def bend(z):
    """The line closest to ReLU(z.e). z are T."""
    K = len(z[0].v); O = T([0.] * K); P, M = [i for i in range(9) if z[i].v[0] > 0], [i for i in range(9) if z[i].v[0] < 0]; p, q = [z[i] for i in P], [-z[i] for i in M]; m, n = len(p), len(q)
    f = [[O] * (n + 1) for _ in range(m + 1)]; tail = [O] * m; t = s = O
    for i in range(m - 1, -1, -1): t = t + p[i]; s = s + p[i] * p[i]; tail[i] = t; f[i][n] = (t * t + s).by(.5)
    inv, win = ([[None] * n for _ in range(m)] for _ in range(2))
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1): inv[i][j] = (p[i] + q[j]).inverse(); win[i][j] = q[j] * inv[i][j]; f[i][j] = f[i][j + 1] + win[i][j] * (f[i + 1][j] - f[i][j + 1])
    meet = [[O] * (n + 1) for _ in range(m + 1)]; meet[0][0] = T([1.] + [0.] * (K - 1)); dp, dq = [O] * m, [O] * n
    for i in range(m):
        for j in range(n): go = meet[i][j] * win[i][j]; d = meet[i][j] * (f[i + 1][j] - f[i][j + 1]) * inv[i][j]; e = d * win[i][j]; meet[i + 1][j] = meet[i + 1][j] + go; meet[i][j + 1] = meet[i][j + 1] + meet[i][j] - go; dq[j] = dq[j] + d - e; dp[i] = dp[i] - e
    run = share = total = O
    for i in range(m): run = run + meet[i][n] * tail[i]; share = share + meet[i][n]; dp[i] = dp[i] + run + share * p[i]; total = total + dp[i]
    for j in range(n): total = total - dq[j]
    total = total.by(div(1., m + n + 1)); out = [O] * 9
    for i, x in zip(P, dp): out[i] = x - total
    for j, x in zip(M, dq): out[j] = -x - total
    return out
def steps(w, V, tol, d=None):
    """Arguments and units of all steps as lists of T, switches that are not shut, and those not settled."""
    a, W, _ = w; K = 1 if d is None else 3; Z, H, on, opened = [], [], [], []
    for t in range(10):
        z = np.zeros((16, 9, K)); z[:, :, 0] = np.array([scale(V[:, t], a[i]) for i in range(16)])
        if d: z[:, :, 1] = np.array([scale(V[:, t], d[0][i]) for i in range(16)])
        for j in (on[-1] if t else []):
            h = np.array([x.v for x in H[-1][j]])
            for i in range(16):
                z[i] += scale(h, W[i, j])
                if d: z[i, :, 1:] += scale(h[:, :2], d[1][i, j])
        unit, live, open_ = [], [], []
        for i in range(16):
            x = z[i, :, 0]; up, down = x.clip(min=0).sum(), (-x).clip(min=0).sum(); line = [T(list(y)) for y in z[i]]
            if min(up, down) > mul(tol, max(up, down)): unit.append(bend(line)); live.append(i); open_.append(i)
            elif up > down: unit.append(line); live.append(i)
            else: unit.append([T([0.] * K)] * 9)
        Z.append(z); H.append(unit); on.append(live); opened.append(open_)
    return Z, H, on, opened
def chance(w, row, right, weight, points, tol):
    """Share of the cell where another answer leads, times its weight. Weights of points and cells are the same for all networks and not counted."""
    V = row.reshape(9, 10); _, H, on, opened = steps(w, V, tol); Y = np.zeros((10, 9))
    for j in on[9]: h = np.array([x.v[0] for x in H[9][j]]); Y += np.array([scale(h, w[2][k, j]) for k in range(10)])
    lead = Y[right] - Y; rivals = [k for k in range(10) if k != right and not (lead[k] > 0).all()]; m = ((points @ V)**2).sum(1)**-5.; lost = [any([dot(e, lead[k]) <= 0 for k in rivals]) for e in points]; return mul(weight / m.sum(), m[lost].sum()), sum(map(len, opened))
def slopes(w, d, row, right, e, rivals, tol):
    """Leads over the strongest rivals at the point e, their slopes in all weights and half their second derivatives along d."""
    V = row.reshape(9, 10); Z, H, on, opened = steps(w, V, tol); O = w[2]; h, y = np.zeros(16), np.zeros(10)
    for j in on[9]: h[j] = dot(e, [x.v[0] for x in H[9][j]]); y += scale(O[:, j], h[j])
    who = [right]
    for _ in range(rivals): who.append(max((k for k in range(10) if k not in who), key=lambda k: y[k]))
    G = []
    for k in who:
        g, b = np.zeros(432), np.zeros((16, 9))
        for j in on[9]: g[272 + 16 * k + j] = h[j]; b[j] = scale(e, O[k, j])
        for t in range(9, -1, -1):
            for i in opened[t]: z = Z[t][i][:, 0]; live = z != 0; x = b[i] - div(b[i][live].sum(), live.sum() + 1); l = np.array([q.v[1] for q in bend([T([z[v], x[v]]) for v in range(9)])]); b[i] = np.where(live, l + l.sum(), 0)
            for i in on[t]: g[i] += dot(b[i], V[:, t])
            if t == 0: break
            new = np.zeros((16, 9))
            for i in on[t]:
                for j in on[t - 1]: g[16 + 16 * i + j] += dot(b[i], [x.v[0] for x in H[t - 1][j]]); new[j] += scale(b[i], w[1][i, j])
            b = new
        G.append(g)
    _, H, on, _ = steps(w, V, tol, d); two = [sum(mul(O[k, j], dot(e, [x.v[2] for x in H[9][j]])) + mul(d[2][k, j], dot(e, [x.v[1] for x in H[9][j]])) for j in on[9]) for k in who]
    return np.array([y[right] - y[k] for k in who[1:]]), np.array([G[0] - g for g in G[1:]]), np.array([two[0] - x for x in two[1:]])

if __name__ == "__main__":
    sys.path.insert(0, "."); from az import model, deduce as Q, reading as R; import torch as th
    g = np.random.default_rng(0); E = g.exponential(size=(2**20, 9)); worst = 0
    for _ in range(8):
        z = g.standard_normal(9) * (g.random(9) < .9); l = np.array([x.v[0] for x in bend([T([x]) for x in z])]); live = z != 0; want = (E[:, live] * (E @ z).clip(min=0)[:, None]).mean(0); r = l[live] + l[live].sum(); worst = max(worst, abs(r - want).max() / abs(want).max())  # r = l + sum l
    print(f"the race against 2^20 drawn exponentials, eight laws: largest relative gap {worst:.1e}", flush=True)
    for name in sys.argv[1:]:
        net = np.concatenate([p.ravel() for p in model.load(name)]).astype(np.float32); cut = lambda x: (x[:16].astype(float), x[16:272].reshape(16, 16).astype(float), x[272:].reshape(10, 16).astype(float)); W = th.as_tensor(net, device="cuda"); pts = Q.points()[:Q.POINTS].cpu().numpy().astype(float)
        for what in ("errors", "slopes"):
            rows = []
            for depth in (0, 12, 30):
                table = Q.cells(2**11, depth, 1); every = table.cpu().numpy()
                for i in g.choice(2**11, 12 if what == "errors" else 4, False):
                    row, right = every[i, :90].astype(float), int(table[i].view(th.int32)[90]); before = R.WORK.item(); COUNT = 0
                    if what == "errors": p, o = Q.errors(W, table[i:i + 1]); gap = [abs(p.item() - chance(cut(net), row, right, float(every[i, 91]), pts, Q.OPEN)[0]) / float(every[i, 91])]
                    else:
                        e, d = Q.exponentials(th.rand(1, 9, device="cuda")), th.randn(1, 432, device="cuda"); k = [x[0].cpu().numpy() for x in Q.slopes(W, table[i:i + 1], e, d)]; q = slopes(cut(net), cut(d[0].cpu().numpy()), row, right, e[0].cpu().numpy().astype(float), 3, Q.OPEN); gap = [abs(x - y).max() / abs(y).max() for x, y in zip(k, q)]
                    rows.append((R.WORK.item() - before, COUNT, *gap))
            o = np.array(rows); print(f"{name}, {what}: on {len(o)} cells the kernel counts {o[:, 0].sum():.0f}, plain Python {o[:, 1].sum():.0f}, cells that differ {(o[:, 0] != o[:, 1]).sum()}. Largest gap of the values " + ", ".join(f"{x:.1e}" for x in o[:, 2:].max(0)), flush=True)
