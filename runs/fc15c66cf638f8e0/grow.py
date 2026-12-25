"""usage: grow.py OUT   Grow every network of the registered test 550058de5215ee25 on a GPU, in the file format of its frozen scripts.

Starts, designs, sizes, windows and scoring are the frozen ones. Only the engine and its random stream differ:
az/herd.py draws a batch from (stream, update, row) where the frozen code drew it from numpy."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
from common import END, birth
from mix import groups
from events import releases
from rescale import balance, rescale
from pathlib import Path

D = Path(sys.argv[1]); T0 = time.time()
say = lambda *a: print(f"{time.time() - T0:5.0f}s", *a, flush=True)
born = lambda ids: np.stack([birth(b) for b in ids]).astype("f")
LATE = list(range(12288, END + 1, 512))
three = lambda S: np.asarray(S)[:, :3]


def lift3(s):
    """A state of the frozen code (weights and moments) in the layout of the GPU trainer."""
    s = np.asarray(s, "f"); return np.concatenate([s, s[:, :1]], 1)


def forward(W, x, linear=None):
    """Shares of inputs with a positive drive (net, unit, step) and choices, with gates that may skip the ReLU."""
    W = cp.asarray(W, cp.float32); a, R, O = W[:, :16], W[:, 16:272].reshape(-1, 16, 16), W[:, 272:].reshape(-1, 10, 16)
    h, on = cp.zeros((len(W), len(x), 16), cp.float32), []
    for t in range(10):
        z = h @ R.swapaxes(1, 2) + x[None, :, t, None] * a[:, None]
        on.append((z > 0).mean(1))
        h = cp.maximum(z, 0) if linear is None else cp.where(linear[:, None, :, t] > 0, z, cp.maximum(z, 0))
    return cp.stack(on, 2).get(), (h @ O.swapaxes(1, 2)).argmax(2)


def hits(W, stream, t, linear, n):
    out = np.empty(len(W))
    for s in np.unique(stream):
        x = H.draw(int(s), t, n, 1); i = np.flatnonzero(stream == s)
        out[i] = (forward(W[i], x, None if linear is None else linear[i])[1] == x.argsort(1)[:, -2]).mean(1).get()
    return out


LOOK = cp.asarray(np.random.default_rng(5825000).standard_normal((4096, 10)).astype("f"))

# Lives and their releases.
ids = np.arange(5850000, 5850096); ages = list(range(0, END + 1, 256))
o, kept, _ = H.live(H.fresh(born(ids)), ids, checks=512, keep=ages, n=16384)
for i, b in enumerate(ids):
    np.savez(D / f"life-{b}.npz", acc=o["acc"][i], W=np.stack([kept[t][i, 0] for t in ages]))
ev = np.array([(b, *e) for i, b in enumerate(ids) for e in releases(np.stack([kept[t][i, 0] for t in ages]))])
np.save(D / "events.npy", ev); say(len(ids), "lives,", len(ev), "releases")

# Forbid a releasing unit, another always-on unit, or delay the release. Runs join as time passes.
ev = ev[np.argsort(ev[:, 1], kind="stable")]; t0 = ev[:, 1] - 512
S0, M, J = [], [], []
for (b, t, k), a in zip(ev, t0):
    s = kept[a][b - ids[0]]; on = forward(s[None, 0], LOOK)[0][0]
    j = int(np.random.default_rng([5827000, b, t]).choice(np.flatnonzero((on[:, -1] >= 0.95) & (np.arange(16) != k))))
    m = np.zeros((4, 16, 10), "f"); m[1, k] = m[3, k] = on[k] >= 0.95; m[2, j] = on[j] >= 0.95
    S0.append(np.stack([s] * 4)); M.append(m); J.append(j)
S0, M = cp.asarray(np.concatenate(S0)), np.concatenate(M); who = np.repeat(ev[:, 0], 4); begin = np.repeat(t0, 4); acc = [[] for _ in who]
for t in range(int(t0.min()), END, 256):
    n = int((begin <= t).sum()); m = M[:n].copy()
    wait = np.arange(3, n, 4); m[wait[t >= np.repeat(ev[:, 1], 4)[wait] + 2048]] = 0
    for u in (t, t + 128): H.advance(S0[:n], who[:n], u, 128, linear=cp.asarray(m))
    for i, v in enumerate(hits(S0[:n, 0], who[:n], t + 256, cp.asarray(m), 16384)): acc[i].append(v)
for i, (b, t, k) in enumerate(ev):
    np.savez(D / f"block-{b}-{k}.npz", event=(b, t, k, J[i]), acc=acc[4 * i : 4 * i + 4])
say("releases forbidden")

# From some age on, no always-on unit may start to switch.
F = np.full((len(ids), 5, END // 512), np.nan)
for j, age in enumerate((1024, 2048, 4096, 8192, 1024)):
    q = forward(kept[age][:, 0], LOOK)[0]; m = cp.asarray(np.where(q[:, :, -1:] >= 0.95, q >= 0.95, False).astype("f")) if j < 4 else None
    S = cp.asarray(kept[age]).copy()
    for t in range(age, END, 512):
        for u in range(t, t + 512, 128): H.advance(S, ids, u, 128, linear=m)
        F[:, j, (t + 512) // 512 - 1] = hits(S[:, 0], ids, t + 512, m, 8192)
for i, b in enumerate(ids): np.savez(D / f"forbid-{b}.npz", acc=F[i])
say("all releases forbidden from four ages")

# Unit scales changed at 4,096 without changing the function.
ids = np.arange(5851000, 5851048); S = H.live(H.fresh(born(ids)), ids, end=4096, checks=())[2].get(); arms = []
for b, s in zip(ids, three(S)):
    g = np.random.default_rng([5824000, b]); z = [g.standard_normal(16) for _ in range(2)]
    arms.append(np.stack([s, *(rescale(s, np.exp(q * v)) for q in (0.1, 0.3, 0.7) for v in z), rescale(s, balance(s[0])), s]))
np.save(D / "push-states.npy", three(S))
st = np.repeat(ids, 9); st[8::9] += 10**6
a = H.live(lift3(np.concatenate(arms)), st, begin=4096, checks=LATE)[0]["acc"].reshape(len(ids), 9, -1)
for i, b in enumerate(ids): np.savez(D / f"rescale-4096-{b}.npz", acc=a[i], W=arms[i][:8, 0])
say("rescaled")

# Displaced starts on identical data, then bisect the first 16 cliffs.
from scales import KEEP, SCALES
from edge import INSIDE, ROUNDS, point
ids = np.arange(5852000, 5852096); P = np.concatenate([np.stack([point(b, d) for d in (0, *SCALES)]) for b in ids]).astype("f")
o, kept, _ = H.live(H.fresh(P), np.repeat(ids, 8), checks=LATE, keep=KEEP)
Y = o["acc"].reshape(len(ids), 8, -1)
for i, b in enumerate(ids): np.savez(D / f"scales-{b}.npz", acc=Y[i], W=np.stack([kept[t][8 * i : 8 * i + 8, 0] for t in KEEP], 1))
say("displaced"); Y = Y.mean(2)
jobs = [(b, int(np.flatnonzero(np.abs(Y[i, 1:4] - Y[i, 0]) > 0.02)[0]), i) for i, b in enumerate(ids) if (np.abs(Y[i, 1:4] - Y[i, 0]) > 0.02).any()][:16]
E = [dict(lo=0.0, hi=SCALES[k], ylo=Y[i, 0], yhi=Y[i, k + 1], path=[(SCALES[k], Y[i, k + 1] - Y[i, 0])]) for b, k, i in jobs]
for _ in range(ROUNDS):
    A = [np.linspace(e["lo"], e["hi"], INSIDE + 2) for e in E]
    W = np.concatenate([np.stack([point(b, q) for q in a[1:-1]]) for (b, _, _), a in zip(jobs, A)]).astype("f")
    v = H.live(H.fresh(W), np.repeat([b for b, _, _ in jobs], INSIDE), checks=LATE)[0]["acc"].mean(1).reshape(len(jobs), INSIDE)
    for e, a, y in zip(E, A, v):
        s = np.r_[e["ylo"], y, e["yhi"]]; i = int(np.abs(np.diff(s)).argmax())
        e.update(lo=a[i], hi=a[i + 1], ylo=s[i], yhi=s[i + 1]); e["path"].append((e["hi"] - e["lo"], e["yhi"] - e["ylo"]))
for (b, k, _), e in zip(jobs, E): np.savez(D / f"edge-{b}-{k}.npz", path=e["path"], angle=(e["lo"], e["hi"]), late=(e["ylo"], e["yhi"]))
say(len(jobs), "cliffs bisected")

# Families of 32 siblings and 256 mixtures of the two furthest apart.
G = groups()
for s in range(5853001, 5853007):
    W = np.stack([0.99**0.5 * birth(s).astype("f") + 0.1 * np.random.default_rng([5806000, s, k]).uniform(-0.25, 0.25, 432) for k in range(32)]).astype("f")
    S = H.live(H.fresh(W), 7 * 10**8 + 1000 * (s - 5853000) + np.arange(32), end=4096, checks=())[2].get()
    acc = H.live(S, s, begin=4096, checks=range(4608, END + 1, 512))[0]["acc"]; L = acc[:, -9:].mean(1); i, j = int(L.argmin()), int(L.argmax())
    np.savez(D / f"family-{s}.npz", acc=acc, s4096=three(S))
    g = np.random.default_rng([5830500, s])
    M = np.concatenate([np.zeros((1, 48)), np.ones((1, 48)), *(np.stack([m, 1 - m]) for m in g.integers(0, 2, (128, 48)))]).astype(bool)
    f = H.live(np.where(M[:, None, G], S[j], S[i]), 5910000 + s, begin=4096, checks=LATE)[0]["acc"].mean(1)
    np.savez(D / f"mix-{s}-0.npz", M=M, F=f, pair=(i, j), gap=L[j] - L[i])
say("families and mixtures")

# 512 ordinary lives, 16 to a stream.
from lives import AGES
W = born([5840000 + 16 * k + i for k in range(400, 432) for i in range(16)]); st = np.repeat(5900000 + np.arange(400, 432), 16)
o, kept, _ = H.live(H.fresh(W), st, checks=512, keep=AGES, n=8192); w = np.stack([kept[t][:, 0] for t in AGES], 1)
for n, k in enumerate(range(400, 432)): np.savez(D / f"lives-{k}.npz", acc=o["acc"][16 * n : 16 * n + 16], W=w[16 * n : 16 * n + 16])
say("done, pushes remain")
