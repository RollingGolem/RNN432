"""usage: along.py PANEL OUT.npz NETWORK...   Can a note be kept while its network trains? Networks on ARC's whole recipe, notes from 384 slopes each, scored on 1,024 fresh noisy copies.
DURING takes four slopes at each of 96 ages over the second half. It places them relative to the running average of the weights, lets them fade over 200,000 updates and reads its level 4,096 updates before the
network it is scored on, once at three quarters of training and once at the end. AFTER takes its slopes at the last weights. HALF takes them at 524,288 updates and only moves along with the average."""
import sys, time
sys.path[:0] = ["runs/0b1132909459b528"]
import numpy as np, torch as th, curve, sharp, compare
D = curve.D; SD = compare.SD; z = np.load(sys.argv[1]); rows = []; ages = np.linspace(0, 127, 96).round().astype(int); T = lambda x: th.as_tensor(x, device=D)
for n in map(int, sys.argv[3:]):
    t = time.time(); W, home = (T(z[k][n].copy()) for k in ("W", "average")); off = W - home; e = sharp.cloud(384, SD, 0); k = T(np.concatenate([ages, ages]).repeat(2)); v, g = curve.slopes(W[k] + e); out = []
    def note(k, v, g, at, u=None): return sharp.level(sharp.shape(off[k] + e[:len(k)], v, g, SD, u)[0], W[at], SD, away=off[at], valued=64, best=8)
    def during(end): i = T(np.where(np.concatenate([ages, ages]).repeat(2) < end)[0]); m, _, _ = sharp.shape((off[k] + e)[i], v[i], g[i], SD, th.exp((k[i] - end) * 4096 / 2e5)); return sharp.level(m, W[end - 1], SD, away=off[end - 1], valued=64, best=8)
    def fixed(at): i = T(np.full(384, at)); return note(i, *curve.slopes(W[at] + e), at)
    for end, notes in ((64, dict(during=during(64))), (128, dict(during=during(128), after=fixed(128), half=fixed(0)))):
        d, y = compare.copies(W[end], 4 * 10**6 + 1000 * n + end); out += [y.mean().item(), y.std().item(), *sum((compare.scored(sharp.read(m, off[end] + d), y) for m in notes.values()), [])]
    rows.append(out); say = lambda q: f"bias {q[0]:+.4f} spread left {q[1]:.4f} r {q[2]:.4f} worth {q[3]:.0f}"
    print(f"{n:3d} three quarters: copies {out[0]:.4f} spread {out[1]:.4f}, during {say(out[2:6])} | end: copies {out[6]:.4f} spread {out[7]:.4f}, during {say(out[8:12])}, after {say(out[12:16])}, half {say(out[16:20])} | {time.time() - t:.0f}s", flush=True)
np.savez(sys.argv[2], names=sys.argv[3:], rows=np.array(rows))
