"""usage: score.py PANEL OUT.npz SD COPIES NETWORK...   For each network (a row of the panel, or example) write its note, then compare the note's answers with the true accuracy of fresh noisy copies.

The truth is 2^20 inputs shared by the copies of a network. A note is worth as many sampled inputs as would give the same mean squared error."""
import sys, time; sys.path[:0] = ["runs/d7583415b3a6bbb9", "runs/7e5263014253c0c0", "."]
import numpy as np, torch as th, calc, note
from az import model
th.set_grad_enabled(False); D = calc.D
def truth(W, seed, n=2**20, block=2**16, at_once=64):
    hits = th.zeros(len(W), device=D); G = th.Generator(device=D).manual_seed(seed)
    for _ in range(n // block):
        x = th.randn(block, 10, generator=G, device=D); second = x.topk(2, 1).indices[:, 1]
        for i in range(0, len(W), at_once):
            w = W[i:i + at_once]; h = th.zeros(len(w), block, 16, device=D)
            for t in range(10): h = th.relu(h @ w[:, 16:272].reshape(-1, 16, 16).mT + x[:, t:t + 1] * w[:, None, :16])
            hits[i:i + at_once] += ((h @ w[:, 272:].reshape(-1, 10, 16).mT).argmax(2) == second).float().sum(1)
    return hits / n
if __name__ == "__main__":
    panel, out, sd, copies = np.load(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); rows = []; answers = []
    for name in sys.argv[5:]:
        W = th.as_tensor(np.concatenate([p.ravel() for p in model.load(name)]).astype("f") if name in model.NAMES else panel["W"][int(name), -1].copy(), device=D); seed = 10**6 + (int(name) if name.isdigit() else 999); t = time.time(); n = note.write(W, sd); th.cuda.synchronize(); t = time.time() - t
        d = th.randn(copies, 432, generator=th.Generator(device=D).manual_seed(seed), device=D) * sd; y = truth(th.cat([W[None], W + d]), seed + 5000).double(); clean, y = y[0].item(), y[1:]; p = note.read(n, d[:, 16:272].double()); level = calc.accuracy(W[None], 4, 2048).item(); s = (y * (1 - y)).mean(); mse = ((p - y) ** 2).mean(); flat = ((y - p.mean()) ** 2).mean()
        r = [clean, level, y.mean().item(), y.std().item(), (p - y).mean().item(), (p - y).std().item(), th.corrcoef(th.stack([p, y]))[0, 1].item(), (s / mse).item(), (s / flat).item()]; rows.append(r); answers.append(th.stack([p, y]).cpu().numpy()); print(f"{name:>8s} clean {r[0]:.4f} calculated {r[1]:.4f} | copies {r[2]:.4f} spread {r[3]:.4f} | note: bias {r[4]:+.4f} spread left {r[5]:.4f} r {r[6]:.3f} worth {r[7]:.0f} inputs, its average alone {r[8]:.0f} | {t:.0f}s", flush=True)
    np.savez(out, names=sys.argv[5:], sd=sd, rows=np.array(rows), answers=np.array(answers))
