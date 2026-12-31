"""usage: say.py PANEL NETWORK...   What does a note say? Which units' inputs the damage of weight noise goes through, and whether each direction is one drive, a fixed mix of receivers fed by a fixed mix of senders. Activity comes from 2^20 real inputs, for comparison only."""
import sys
import numpy as np, torch as th, calc, note, score
panel = np.load(sys.argv[1])
for name in sys.argv[2:]:
    W = score.network(panel, name); scale, rows, k = note.write(W, .002); M = rows[1:].reshape(-1, 16, 16); o = k.argsort(); k, M = k[o], M[o]; size = (M**2).sum((1, 2)); by = (k[:, None] * (M**2).sum(2)).sum(0) / (k * size).sum(); top = by.argsort(descending=True)
    a, R = W[:16], W[16:272].reshape(16, 16); x = th.randn(2**20, 10, generator=th.Generator(device=calc.D).manual_seed(5), device=calc.D); h = th.zeros(2**20, 16, device=calc.D); C = 0
    for t in range(9): h = th.relu(h @ R.T + x[:, t:t + 1] * a); C = C + h.T @ h / 2**20
    q = th.linalg.eigh(C)[1][:, -1].double(); u, s, v = th.linalg.svd(M)
    print(f"{name}: share of the damage by receiving unit " + ", ".join(f"{int(i)}: {by[i]:.2f}" for i in top[:8]) + f" | five units hold {by[top[:5]].sum():.2f}")
    print("     directions, strongest first: share of the damage " + " ".join(f"{z:.2f}" for z in k * size / (k * size).sum()) + " | one drive " + " ".join(f"{z:.2f}" for z in s[:, 0] ** 2 / (s**2).sum(1)) + " | its senders match the usual activity " + " ".join(f"{abs(z):.2f}" for z in v[:, 0] @ q))
    print("     receivers of the first two " + " | ".join(", ".join(f"{int(i)}: {(u[j, i, 0] * th.sign(u[j, abs(u[j, :, 0]).argmax(), 0])).item():+.2f}" for i in abs(u[j, :, 0]).argsort(descending=True)[:5]) for j in (0, 1)), flush=True)
