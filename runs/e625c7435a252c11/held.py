"""Do the units that heat frees carry its gain? Networks of age AGE are cooled, or heated and cooled. In the held arms every gate (unit, step) that was open on
at least a share OPEN of inputs before heating stays open by force, so nothing that was stuck can start to switch."""
import time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, AGE, HOT, COOL, HEAT = G("N", 256), G("FIRST", 6510000), G("AGE", 32768), G("HOT", 8192), G("COOL", 24576), G("HEAT", .04); OPEN = G("OPEN", .95); T0 = time.time(); seeds = FIRST + np.arange(N); END = AGE + HOT + COOL; I = np.random.default_rng(1).integers(0, N, (4000, N))
X = cp.asarray(np.random.default_rng(6510).standard_normal((32768, 10)), cp.float32); o = X.argsort(1); last, Q = o[:, -1] == 9, o[:, -2]
def walk(W, held=None):
    """Accuracy overall and with the largest last, and how often each gate is open. Held gates pass negative values too."""
    out = []
    for k in range(0, len(W), 64):
        w = W[k : k + 64]; a, R, O = w[:, :16], w[:, 16:272].reshape(-1, 16, 16), w[:, 272:].reshape(-1, 10, 16); h, on = cp.zeros((len(w), len(X), 16), cp.float32), []
        for t in range(10):
            z = h @ R.swapaxes(1, 2) + X[None, :, t, None] * a[:, None]; on.append((z > 0).mean(1)); h = cp.maximum(z, 0) if held is None else cp.where(held[k : k + 64, None, :, t], z, cp.maximum(z, 0))
        ok = (h @ O.swapaxes(1, 2)).argmax(2) == Q[None]; out.append((ok.mean(1), ok[:, last].mean(1), cp.stack(on, 2)))
    return [cp.concatenate(v) for v in zip(*out)]
S = cp.asarray(H.fresh(H.birth(seeds)))
for t in range(0, AGE, 256): H.advance(S, seeds, t, 256)
gates = walk(S[:, 0])[2]; held = gates >= OPEN; r0 = H.arc_rate(AGE); now = H.test(S, seeds, AGE, 32768, which=3)[0]; third = np.argsort(np.argsort(now)) * 3 // N
cool = H.recipe(lambda t: r0 * np.clip((END - t) / (END - AGE), 0, 1)); heat = H.recipe(lambda t: np.where(t < AGE + HOT, r0 + (HEAT - r0) * np.minimum((t - AGE) / 512, 1), HEAT * np.clip((END - t) / COOL, 0, 1)))
print(f"{N} networks at {AGE:,}, averaged {now.mean():.3f}. gates open on at least {OPEN:.1%} of inputs: {float(held.sum((1, 2)).mean()):.1f} of 160, {float(held[:, :, 9].sum(1).mean()):.1f} units at the last step   {time.time() - T0:.0f}s"); R = {}
for name, rule, hold in (("cooled", cool, False), ("heated", heat, False), ("cooled, held", cool, True), ("heated, held", heat, True)):
    E = S.copy(); mask = held.astype(cp.float32).reshape(N, 160) if hold else None
    for t in range(AGE, END, 256): H.advance(E, seeds, t, 256, [rule], linear=mask)
    a, l, g = walk(E[:, 0], held if hold else None); R[name] = a.get(), l.get(), g; print(f"  {name:14s} {R[name][0].mean():.4f} sd {R[name][0].std(ddof=1):.3f}   largest last {R[name][1].mean():.3f}   {time.time() - T0:.0f}s", flush=True)
ci = lambda d: "{:+.4f} [{:+.4f}, {:+.4f}]".format(d.mean(), *np.quantile(d[I].mean(1), [.025, .975])); free, tied = R["heated"][0] - R["cooled"][0], R["heated, held"][0] - R["cooled, held"][0]; share = lambda i: tied[i].mean() / free[i].mean()
print(f"gain from heat with free gates {ci(free)}, with held gates {ci(tied)}. share of the gain left {share(slice(None)):.2f} [{np.quantile([share(i) for i in I], .025):.2f}, {np.quantile([share(i) for i in I], .975):.2f}]")
print(f"holding alone, without heat {ci(R['cooled, held'][0] - R['cooled'][0])}. gain by third, free " + " ".join(f"{free[third == t].mean():+.3f}" for t in range(3)) + ", held " + " ".join(f"{tied[third == t].mean():+.3f}" for t in range(3)))
np.savez(OUT + f"/held{OPEN}.npz", now=now, **{k: v[0] for k, v in R.items()}, **{k + " last": v[1] for k, v in R.items()}); print(f"total {time.time() - T0:.0f}s")
