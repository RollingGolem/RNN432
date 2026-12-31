"""usage: compare.py PANEL OUT.npz NOTES OLD NETWORK...   For each network (a row of the panel, or one of ARC's names) the clean accuracy and three readings of it: leftover as noise, leftover dropped, the best one.
For the first NOTES of them also the sharper note and the true accuracy of 1,024 fresh noisy copies at sd .002, for the first OLD the earlier note on the same copies. The truth is 2^20 inputs shared by the copies of a network."""
import sys, time
import numpy as np, torch as th, curve, sharp, calc, note, score
D = curve.D; SD = .002; th.set_grad_enabled(False)
def scored(p, y): e = p - y; return [e.mean().item(), e.std().item(), th.corrcoef(th.stack([p, y]))[0, 1].item(), ((y * (1 - y)).mean() / (e**2).mean()).item()]
def copies(W, seed, n=1024): d = th.randn(n, 432, generator=th.Generator(device=D).manual_seed(seed), device=D) * SD; return d, score.truth(W + d, seed + 2).double()  # fresh noise and the accuracy it leaves
if __name__ == "__main__":
    panel, NOTES, OLD, rows = np.load(sys.argv[1]), int(sys.argv[3]), int(sys.argv[4]), []; say = lambda q: f"bias {q[0]:+.4f} spread left {q[1]:.4f} r {q[2]:.4f} worth {q[3]:.0f}"
    for k, name in enumerate(sys.argv[5:]):
        t = time.time(); W = score.network(panel, name); seed = 3 * 10**6 + (int(name) if name.isdigit() else 900 + sum(map(ord, name))); low = calc.accuracy(W[None]).item(); best, high = (x.item() for x in curve.reading(W[None])); clean = score.truth(W[None], seed + 1, n=2**23).item(); row = [clean, low, high, best] + [np.nan] * 12
        text = f"{name:>8s} clean {clean:.4f}, noise {low:.4f}, dropped {high:.4f}, best {best:.4f} ({best - clean:+.4f})"
        if k < NOTES:
            new, size, cost = sharp.write(W, SD); d, y = copies(W, seed); row[4:8] = y.mean().item(), y.std().item(), size, cost; row[8:12] = scored(sharp.read(new, d), y); text += f" | copies {row[4]:.4f} spread {row[5]:.4f} | new, {size:.0f} bytes, {cost / 2880:.2f} passes: {say(row[8:12])}"
            if k < OLD: row[12:] = scored(note.read(note.write(W, SD), d[:, 16:272].double()), y); text += f" | old: {say(row[12:])}"
        rows.append(row); print(text + f" | {time.time() - t:.0f}s", flush=True)
    np.savez(sys.argv[2], names=sys.argv[5:], rows=np.array(rows))
