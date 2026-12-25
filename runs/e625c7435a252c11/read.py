"""usage: c_read.py AGE [MULTI]   Read destiny from the weights at one age, blind to the order and scale of units. JAX, one TPU chip.
A transformer over the 16 units, attention biased and gated by the weights and correlations between them."""
import glob, sys, time
import numpy as np, jax, jax.numpy as jnp, optax
T0 = time.time(); ROWS = jnp.array(np.random.default_rng(3).standard_normal((1024, 10)), jnp.float32); print(jax.devices(), flush=True)


def one(w):
    a, R, O = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16); h = jnp.zeros((ROWS.shape[0], 16)); on, mu, sd = [], [], []
    o = jnp.sort(ROWS, 1); seen = jnp.concatenate([ROWS, o[:, -2:]], 1); seen = (seen - seen.mean(0)) / seen.std(0)
    for t in range(10):
        z = h @ R.T + ROWS[:, t, None] * a; h = jax.nn.relu(z); s = z.std(0); sd.append(s); mu.append(z.mean(0)); on.append(jax.nn.sigmoid(10 * z / (s + 1e-6)).mean(0))
    c = h.std(0) + 1e-3; O = (O - O.mean(0)) * c; R = R * c[None] / c[:, None]; H = (h - h.mean(0)) / c; gate = jax.nn.sigmoid(10 * z / (s + 1e-6)); G = gate - gate.mean(0)
    unit = jnp.concatenate([(a / c)[:, None], O.T, jnp.stack(on, 1), jnp.stack(mu, 1) / c[:, None], jnp.stack(sd, 1) / c[:, None], H.T @ seen / len(ROWS), jnp.diag(R)[:, None], G.T @ seen / len(ROWS)], 1)
    return unit, jnp.stack([R, R.T, H.T @ H / len(ROWS), G.T @ G / len(ROWS), O.T @ O], 2)


features = jax.jit(jax.vmap(one))
DIM, LAYERS, HEADS = 128, 4, 8


def dense(k, i, o, s=1.0): return {"w": jax.random.normal(k, (i, o)) * s / np.sqrt(i), "b": jnp.zeros(o)}
def ap(p, x): return x @ p["w"] + p["b"]
def norm(x): x = x - x.mean(-1, keepdims=True); return x / jnp.sqrt((x**2).mean(-1, keepdims=True) + 1e-5)


def init(key, kt, ke, out):
    ks = iter(jax.random.split(key, 100)); d = lambda i, o, s=1.0: dense(next(ks), i, o, s)
    return {"in1": d(kt, DIM), "in2": d(DIM, DIM), "out": d(DIM, out, .1), "l": [{"e1": d(ke, 32), "e2": d(32, 2 * HEADS, .3), "q": d(DIM, 3 * DIM), "o": d(DIM, DIM, .3), "m1": d(DIM, 3 * DIM), "m2": d(3 * DIM, DIM, .3), "g": jnp.ones(DIM), "h": jnp.ones(DIM)} for _ in range(LAYERS)]}


def net(p, t, e, key=None, drop=0.1):
    ks = iter(jax.random.split(key, 20)) if key is not None else None
    def dr(x): return x if ks is None else x * jax.random.bernoulli(next(ks), 1 - drop, x.shape) / (1 - drop)
    x = ap(p["in2"], jax.nn.gelu(ap(p["in1"], t))); n, u, _ = x.shape
    for l in p["l"]:
        q, k, v = jnp.split(ap(l["q"], norm(x) * l["g"]).reshape(n, u, HEADS, -1), 3, -1); b, g = jnp.split(ap(l["e2"], jax.nn.gelu(ap(l["e1"], e))), 2, -1)
        w = jax.nn.softmax(jnp.einsum("nuhc,nvhc->nuvh", q, k) / np.sqrt(DIM / HEADS) + b, 2) + g / 4
        x = x + dr(ap(l["o"], jnp.einsum("nuvh,nvhc->nuhc", w, v).reshape(n, u, -1))); x = x + dr(ap(l["m2"], jax.nn.gelu(ap(l["m1"], norm(x) * l["h"]))))
    return ap(p["out"], norm(x.mean(1)))


def fit(t, e, y, tr, va, steps, batch=256, lr=1.5e-3, wd=0.1, seed=0):
    m, s, em, es = t[tr].mean((0, 1)), t[tr].std((0, 1)) + 1e-3, e[tr].mean((0, 1, 2)), e[tr].std((0, 1, 2)) + 1e-3; t, e = jnp.clip((t - m) / s, -6, 6), jnp.clip((e - em) / es, -6, 6); ym, ys = y[tr].mean(0), y[tr].std(0); y = (y - ym) / ys
    p = init(jax.random.PRNGKey(seed), t.shape[2], e.shape[3], y.shape[1]); opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.warmup_cosine_decay_schedule(0, lr, steps // 10, steps), weight_decay=wd)); st = opt.init(p); avg = p
    tr = jnp.asarray(tr); W = jnp.array([3.0] + [1.0] * (y.shape[1] - 1)); W = W / W.sum()
    @jax.jit
    def run(p, st, avg, key, t, e, y):
        def step(c, k):
            p, st, avg = c; k1, k2 = jax.random.split(k); i = tr[jax.random.randint(k1, (batch,), 0, len(tr))]
            g = jax.grad(lambda p: (((net(p, t[i], e[i], k2) - y[i]) ** 2).mean(0) * W).sum())(p); u, st = opt.update(g, st, p); p = optax.apply_updates(p, u); return (p, st, jax.tree.map(lambda a, b: a + .01 * (b - a), avg, p)), 0
        return jax.lax.scan(step, (p, st, avg), jax.random.split(key, 100))[0]
    f = jax.jit(lambda p, t, e: net(p, t, e)); best = (9e9, None, None); half = len(va) // 2; yv = np.asarray(y[va])
    for k in range(steps // 100):
        p, st, avg = run(p, st, avg, jax.random.PRNGKey(1000 * seed + k), t, e, y)
        if k % 2 or k == steps // 100 - 1:
            q = np.concatenate([np.asarray(f(avg, t[i], e[i])) for i in np.array_split(va, max(1, len(va) // 512))]); v = ((q[:half, 0] - yv[:half, 0]) ** 2).mean()
            if v < best[0]: best = (v, q, avg)
    q = best[1][half:]; return 1 - ((q - yv[half:]) ** 2).mean(0) / yv[half:].var(0), best[1] * np.asarray(ys) + np.asarray(ym), best[2], (m, s, em, es, ym, ys)


if __name__ == "__main__":
    P = sorted(glob.glob("out/dlives-*.npz")); Z = [np.load(p) for p in P]; ages = list(Z[0]["ages"]); W = np.concatenate([z["W"] for z in Z]); g = lambda k: np.concatenate([z[k] for z in Z]); V, L, A = g("avg_acc"), g("avg_last_acc"), g("acc")
    D = V[:, -3:].mean(1); Y = jnp.asarray(np.stack([D, L[:, -3:].mean(1), V[:, 4], V[:, 3], V[:, 2], V[:, 1]], 1)); n = len(D); va, tr = np.arange(min(1024, n // 4)), np.arange(min(1024, n // 4), n); print(f"{n} lives {time.time() - T0:.0f}s", flush=True)
    sizes = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else (1000, 2000, 4000, 8000, 16000)
    for age in sys.argv[1].split(","):  # "4096+8192" shows the reader both ages of the same units
        T, E = [], []
        for a in map(int, age.split("+")):
            F = [features(jnp.asarray(w)) for w in np.array_split(W[:, ages.index(a)], max(1, n // 512))]; T.append(jnp.concatenate([f[0] for f in F])); E.append(jnp.concatenate([f[1] for f in F]))
        t, e = jnp.concatenate(T, -1), jnp.concatenate(E, -1)
        for m in [k for k in sizes if 0 < k < .8 * len(tr)] + [len(tr)]:
            R = [fit(t, e, Y, tr[:m], va, 3000, seed=s) for s in range(3)]; ens = np.mean([r[1] for r in R], 0)[len(va) // 2 :, 0]; d = D[va][len(va) // 2 :]
            print(f"age {age:>12s}, {m:5d} lives: R2 of destiny {np.mean([r[0][0] for r in R]):+.3f} (three readers averaged {1 - ((ens - d) ** 2).mean() / d.var():+.3f}), last-place skill {np.mean([r[0][1] for r in R]):+.3f}, accuracy at 32,768 {np.mean([r[0][2] for r in R]):+.3f}, at 16,384 {np.mean([r[0][3] for r in R]):+.3f}   {time.time() - T0:.0f}s", flush=True)
