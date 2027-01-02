"""usage: recount.py NAME...   What az/deduce.cu (held) says a network holds when the later leader comes, worked out again in plain Python and double precision for 200 ties, every product counted on its way. And the follower of
az/reading.cu, checked product by product in an earlier study, started from states that are run: it must give what it gives without them, for the work of the steps before less."""
import sys
import numpy as np, torch as th
sys.path.insert(0, ".")
from az import deduce as Q, model, reading as R
D = "cuda"
class Count:
    n = 0
    def __call__(c, x): x = np.asarray(x, float); c.n += x.size; return x  # every number that is a product, a quotient or both counts where it is made
def race(z, c):
    """The line closest to ReLU(z.e), the chance that z.e > 0 and the variance left, for independent exponentials e. Zeros stay zeros."""
    P, N = [i for i in range(len(z)) if z[i] > 0], [i for i in range(len(z)) if z[i] < 0]; p, q = z[P], -z[N]; m, n = len(p), len(q)
    f = np.zeros((m + 1, n + 1))  # E ReLU^2 / 2 with the first i positive and j negative parts over
    for i in range(m): tail = p[i:].sum(); f[i, n] = (tail**2 + (p[i:]**2).sum()) / 2; c.n += 3
    inv, win = np.zeros((m, n)), np.zeros((m, n))
    for i in reversed(range(m)):
        for j in reversed(range(n)): inv[i, j] = c(1 / (p[i] + q[j])); win[i, j] = c(q[j] * inv[i, j]); f[i, j] = f[i, j + 1] + c(win[i, j] * (f[i + 1, j] - f[i, j + 1]))
    meet, dp, dq = np.zeros((m + 1, n + 1)), np.zeros(m), np.zeros(n); meet[0, 0] = 1
    for i in range(m):
        for j in range(n):
            go = c(meet[i, j] * win[i, j]); d = c(c(meet[i, j] * (f[i + 1, j] - f[i, j + 1])) * inv[i, j]); e = c(d * win[i, j]); meet[i + 1, j] += go; meet[i, j + 1] += meet[i, j] - go; dq[j] += d - e; dp[i] -= e
    for i in range(m): dp[i] += sum(meet[k, n] * p[k:].sum() for k in range(i + 1)) + meet[:i + 1, n].sum() * p[i]; c.n += 2
    line = np.zeros(len(z)); mean = c((dp.sum() - dq.sum()) * c(1 / (m + n + 1))); line[P], line[N] = dp - mean, -dq - mean; r = np.zeros(len(z)); r[P], r[N] = dp, -dq; left = c(2 * f[0, 0]) - c(r[P + N] * line[P + N]).sum()
    return line, meet[:m, n].sum(), left
def holds(net, x, B, mean, tau):
    """Units before place B at the tie x, from columns: the state if all values from the far end up to one of them were one."""
    net = net.astype(float); a, M = net[:16], net[16:272].reshape(16, 16); tells = np.linalg.norm(M, axis=0) / np.linalg.norm(a); c, H, on, act, p, bends = Count(), np.zeros((16, 0)), np.zeros(16, bool), [], [], []
    group = lambda v, t: [u for u in range(t + 1) if (x[u] > 0) == (x[v] > 0)]; size = np.abs(x)
    for t in range(B):
        mine = group(t, t); far = [u for u in mine if size[u] > size[t]]; Z = np.zeros((16, t + 1)); c.n += 16 * t * on.sum(); Z[:, :t] = M[:, on] @ H[on]
        if far: Z[:, t] = Z[:, min(far, key=lambda u: size[u])]
        for v in mine:
            if size[v] <= size[t]: Z[:, v] += np.sign(x[t]) * a
        gap = np.array([max(mean[v] - max([mean[u] for u in group(v, t) if size[u] < size[v]], default=0), 1e-3) for v in range(t + 1)]); reach = np.array([size[v] - max([size[u] for u in group(v, t) if size[u] < size[v]], default=0) for v in range(t + 1)])
        at = lambda row: c(row * reach).sum(); H, on, chance = np.zeros((16, t + 1)), np.zeros(16, bool), np.zeros(16)
        for i in range(16):
            z = Z[i] * gap; up, dn = np.maximum(z, 0).sum(), np.maximum(-z, 0).sum(); few = min(up, dn); bent = False
            if few > 0:
                c.n += t + 4; worst = few * tells[i] * 10 / tau
                if worst * few > up + dn: y = z[z > 0] if up > dn else -z[z < 0]; c.n += 2 * len(y) + 1; bent = worst * np.prod(few / (few + y)) > 1  # the smaller side ends last in the race
            if not bent: chance[i] = on[i] = up > dn; H[i] = Z[i] * on[i]; continue
            line, chance[i], left = race(z, c); H[i] = c(line / gap); on[i] = True; c.n += 3
            if left * tells[i]**2 > tau**2: bends.append([t, i, at(Z[i]), at(H[i])])
        act.append(on.copy()); p.append(chance)
    out = np.array([at(H[i]) if on[i] else 0. for i in range(16)])
    for k, (t, i, arg, line) in enumerate(bends):
        d = max(arg, 0) - line; h = np.eye(16)[i]; live = h > 0
        for s in range(t + 1, B):
            h = M[:, live] @ h[live]; c.n += live.sum() * act[s].sum() if s > t + 1 else 0; live = act[s]
            for b in bends[k + 1:]:
                if b[0] == s: e = c(h[b[1]] * d); b[2] += e; b[3] += c(p[s][b[1]] * e)
            h = h * p[s]; c.n += live.sum()
        out += h * d; c.n += live.sum()
    return out, c.n, len(bends)
def run(W, x, B):
    """What the units really hold there."""
    a, M, h = W[:16].double(), W[16:272].view(16, 16).double(), th.zeros(len(x), 16, dtype=th.float64, device=D); out = h.clone()
    for t in range(9): h = (h @ M.T + x[:, t:t + 1].double() * a).clamp(min=0); out = th.where((t == B - 1)[:, None], h, out)
    return out
if __name__ == "__main__":
    for name in sys.argv[1:]:
        W = th.as_tensor(np.concatenate([q.ravel() for q in model.load(name)]), device=D).float(); ties, means = Q.families(2**13, 1); tau = 1.5 / 2**6.5; few = slice(0, None, 41); some, mean = ties[0][few].contiguous(), means[few].contiguous(); before = R.WORK.item(); got, kept = Q.held(W, some, mean, tau); work = R.WORK.item() - before - 272
        rows = [holds(W.cpu().numpy(), x[:10].astype(float), int(b), m.astype(float), tau) for x, b, m in zip(some.cpu().numpy(), some.view(th.int32)[:, 14].cpu().numpy(), mean.cpu().numpy())]; off = np.abs(np.array([r[0] for r in rows]) - got.cpu().numpy())
        print(f"{name}: products of {len(some)} families, kernel counts {work}, plain Python {sum(r[1] for r in rows)}. Bends {kept} and {sum(r[2] for r in rows)}. States differ by at most {off.max():.1e}, of {np.abs(np.array([r[0] for r in rows])).max():.1f}")
        B = ties[0].view(th.int32)[:, 14].long(); held = run(W, ties[0][:, :10], B).float().contiguous(); before = R.WORK.item(); full = R.follow(W, ties)[0].item(); mid = R.WORK.item(); short = R.follow(W, ties, given=held)[0].item(); after = R.WORK.item()
        print(f"{name}: followed from states that are run {short:.9f}, without them {full:.9f}, products saved {2 * mid - before - after}, those of the steps before {(2464 - 272 * (10 - B)).sum().item()}")
