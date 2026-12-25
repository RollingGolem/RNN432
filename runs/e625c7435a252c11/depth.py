"""Is the depth of the always-on units a cause of destiny or a marker? Push it up or down at equal loss, train on, compare."""
import sys, time
import numpy as np, cupy as cp, torch
import az.herd as H
import pusher
from pusher import depth, forward, push
N = globals().get("N", 256); FIRST = globals().get("FIRST", 6000000); AGE = globals().get("AGE", 8192); END = 65536; T0 = time.time()
seeds = FIRST + np.arange(N); FIN = [END - 2048, END - 1024, END]; x = torch.randn(4096, 10, device="cuda", generator=torch.Generator("cuda").manual_seed(9))
def look(W):
    with torch.no_grad(): return torch.cat([depth(w, x) for w in torch.tensor(np.asarray(W), device="cuda").split(64)]).cpu().numpy()
S0 = H.live(H.fresh(H.birth(seeds)), seeds, end=AGE, checks=(), chunk=256)[2].get(); d0 = look(S0[:, 0]); s = d0.std()
print(f"{N} networks at {AGE}. depth {d0.mean():.2f}, sd between networks {s:.3f}", flush=True)
arms, info = [S0], {}
for name, sign in (("deeper", 1), ("shallower", -1)):
    W, f = push(S0[:, 0], depth, sign * 1.5 * s, rows=4096); A = S0.copy(); A[:, 0] = A[:, 3] = W; arms.append(A); info[name] = f
g = np.random.default_rng(6000); size = np.mean([np.linalg.norm(a[:, 0] - S0[:, 0], axis=1) for a in arms[1:]], 0)
v = np.concatenate([S0[:, 0, s_].std(1, keepdims=True) * g.standard_normal((N, m)) for s_, m in ((slice(0, 16), 16), (slice(16, 272), 256), (slice(272, 432), 160))], 1); v *= (size / np.linalg.norm(v, axis=1))[:, None]
for sign in (1, -1): A = S0.copy(); A[:, 0] = A[:, 3] = S0[:, 0] + sign * v; arms.append(A)
names = ["intact", "deeper", "shallower", "random +", "random -"]; n = len(arms)
for k, f in info.items(): print(f"  {k}: depth {f[:, 0].mean():.2f} -> {f[:, 2].mean():.2f} (asked {1.5 * s:.2f}), loss {f[:, 1].mean():.4f} -> {f[:, 3].mean():.4f}, weights moved {np.median(f[:, 4]):.3f} of their length", flush=True)
AT = [AGE + 256, AGE + 1024, AGE + 4096, 2 * AGE, 32768]
o, kept, E = H.live(np.concatenate(arms), np.tile(seeds, n), begin=AGE, end=END, checks=[*AT, *FIN], keep=AT, average=True, last=True, panel=np.tile(seeds, n), chunk=256)
V, L = o["avg_acc"].reshape(n, N, -1), o["last_acc"].reshape(n, N, -1); D = V[:, :, -3:].mean(2); I = g.integers(0, N, (4000, N))
Z = {0: np.stack([look(a[:, 0]) for a in arms]), **{t - AGE: look(kept[t][:, 0]).reshape(n, N) for t in AT}, END - AGE: look(E[:, 0].get()).reshape(n, N)}
np.savez(f"{OUT}/depth-{AGE}.npz", names=names, D=D, V=V, L=L, at=o["at"], **{f"depth{k}": z for k, z in Z.items()})
ci = lambda d: f"{d.mean():+.4f} [{np.quantile(d[I].mean(1), .025):+.4f}, {np.quantile(d[I].mean(1), .975):+.4f}]"
print(f"destiny (averaged weights near {END}): intact {D[0].mean():.3f} sd {D[0].std():.3f}. r(depth at {AGE}, destiny) {np.corrcoef(d0, D[0])[0, 1]:+.2f}")
for k in range(1, n): print(f"  {names[k]:10s} change in destiny {ci(D[k] - D[0])}   at {2 * AGE}: {ci(V[k, :, 3] - V[0, :, 3])}   identity {np.corrcoef(D[k], D[0])[0, 1]:+.2f}")
print(f"  shallower minus deeper {ci(D[2] - D[1])}   random + minus - {ci(D[3] - D[4])}")
print("  push left (deeper minus shallower depth, over the first gap) after " + ", ".join(f"{k}: {(z[1] - z[2]).mean() / (Z[0][1] - Z[0][2]).mean():.2f}" for k, z in Z.items()))
print(f"total {time.time() - T0:.0f}s")
