"""usage: drive.py PANEL NETWORK...   Does weight noise do its damage by changing how hard the usual activity drives each unit? True accuracy of noisy copies (recurrent weights, sd .002) with all the noise, without the part of each
unit's incoming noise that lies along the usual activity (one sixteenth), and with that part alone. The usual activity is the strongest pattern of the sixteen outputs. A random pattern is the control."""
import sys
import numpy as np, torch as th, calc, score
th.set_grad_enabled(False); D = calc.D; panel = np.load(sys.argv[1]); rows = []; G = lambda s: th.Generator(device=D).manual_seed(s)
for name in sys.argv[2:]:
    W = score.network(panel, name); a, R = W[:16], W[16:272].reshape(16, 16); x = th.randn(2**20, 10, generator=G(5), device=D); h = th.zeros(2**20, 16, device=D); C = 0
    for t in range(9): h = th.relu(h @ R.T + x[:, t:t + 1] * a); C = C + h.T @ h
    e, U = th.linalg.eigh(C); d = th.randn(256, 16, 16, generator=G(6), device=D) * .002; r = th.randn(16, generator=G(7), device=D); along = lambda q: (d @ q)[..., None] * q; q = U[:, -1]; r = r / r.norm(); kinds = 0 * d[:1], d, d - along(q), along(q), d - along(r)
    acc = score.truth(th.cat([W + th.nn.functional.pad(k.reshape(-1, 256), (16, 160)) for k in kinds]), 9, n=2**18); loss = [(acc[0] - v.mean()).item() for v in acc[1:].split(256)]; rows.append(loss); print(f"{name:>8s} usual activity holds {e[-1] / e.sum():.2f} of all activity. accuracy lost to all the noise {loss[0]:.4f}, without the usual drive {loss[1]:.4f}, that part alone {loss[2]:.4f}, without a random part {loss[3]:.4f}", flush=True)
    if name == "example":  # the five units its note names, and as many others
        one = lambda units: along(q) * th.isin(th.arange(16, device=D), th.tensor(units, device=D))[:, None]; v = [score.truth(W + th.nn.functional.pad(one(u).reshape(-1, 256), (16, 160)), 9, n=2**18) for u in ([7, 6, 8, 1, 2], [4, 10, 11, 12, 14])]; print(f"         that part alone, only into units 7 6 8 1 2: {(acc[0] - v[0].mean()).item():.4f}, only into 4 10 11 12 14: {(acc[0] - v[1].mean()).item():.4f}", flush=True)
r = np.array(rows)[-24:]; f = lambda v: f"{np.median(v):.2f} [{v.min():.2f}, {v.max():.2f}]"; print(f"last {len(r)} networks, share of the damage: without the usual drive {f(r[:, 1] / r[:, 0])}, that part alone {f(r[:, 2] / r[:, 0])}, without a random part {f(r[:, 3] / r[:, 0])}")
