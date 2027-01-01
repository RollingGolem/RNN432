"""usage: compare.py PANEL OUT.npz ARM NETWORK...   One arm of the test for each network, a row of the panel or one of ARC's names. Rows are printed and saved.
clean   the truth on 2^24 inputs, the pure reading with four salts, the earlier rule with two fitted shares, the forward passes of a pure reading
new     the new note on 1,024 fresh noisy copies, sd .002, truth 2^22 inputs shared by the copies: their mean and spread, its bytes, the passes an answer takes and those it took to write, then bias, spread left, r and worth
old     the same for the earlier note, which counts its own passes an answer
one     the pure reading run by itself on the first 16 of these copies, truth 2^23 inputs: rms error, mean, spread left, r, and the same four for the earlier rule. many is the same on 64
Passes are counted on what runs, see tally.py."""
import sys, time
sys.path[:0] = [".", "runs/d7583415b3a6bbb9", "runs/7e5263014253c0c0"]; sys.path.append("runs/0b1132909459b528")
import numpy as np, torch as th, places, orders, advice, curve, sharp, score
from tally import counted
D = places.D; SD = .002
def copies(seed, n=1024): return th.randn(n, 432, generator=th.Generator(device=D).manual_seed(seed), device=D)
def scored(p, y): e = p - y; return [e.mean().item(), e.std().item(), th.corrcoef(th.stack([p, y]))[0, 1].item(), ((y * (1 - y)).mean() / (e**2).mean()).item()]
def clean(W, seed): (first, work), rest = counted(orders.reading, W), [orders.reading(W, k) for k in range(1, 4)]; return [score.truth(W[None], seed + 1, n=2**24).item(), first, *rest, curve.reading(W[None])[0].item(), work]
def noted(W, seed, write, read):
    data, work, size, cost = write(W); d = copies(seed); y = score.truth(W + SD * d, seed + 2, n=2**22).double(); return [y.mean().item(), y.std().item(), size, cost, work, *scored(read(data, d), y)]
def new(W): data, work = counted(advice.write, W, SD); return data, work, len(data), advice.cost(data)
def old(W): (data, size, cost), work = counted(sharp.write, W, SD); return data, work, size, cost / 2880
def one(W, seed, n=16):
    X = W + SD * copies(seed)[:n]; y = score.truth(X, seed + 3, n=2**23).double(); out = []
    for p in (th.tensor([orders.reading(w) for w in X], device=D).double(), curve.reading(X)[0].double()): e = p - y; out += [e.pow(2).mean().sqrt().item(), e.mean().item(), e.std().item(), th.corrcoef(th.stack([p, y]))[0, 1].item()]
    return out
ARMS = dict(clean=clean, one=one, many=lambda W, seed: one(W, seed, 64), new=lambda W, seed: noted(W, seed, new, advice.read), old=lambda W, seed: noted(W, seed, old, lambda n, d: sharp.read(n, SD * d)))
if __name__ == "__main__":
    panel, arm, rows = None if sys.argv[1] == "-" else np.load(sys.argv[1]), sys.argv[3], []; base = 9 * 10**6 + (0 if panel is None else int(panel["seeds"][0])); th.set_grad_enabled(False)
    for name in sys.argv[4:]: t = time.time(); rows.append(ARMS[arm](score.network(panel, name), base + (int(name) if name.isdigit() else 900 + sum(map(ord, name))))); print(f"{arm} {name:>8s} " + " ".join(f"{x:.3e}" if abs(x) > 1e5 else f"{x:.5g}" for x in rows[-1]) + f" | {time.time() - t:.0f}s", flush=True)
    np.savez(sys.argv[2], names=sys.argv[4:], rows=np.array(rows))
