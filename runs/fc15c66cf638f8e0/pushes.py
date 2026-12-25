"""usage: pushes.py OUT   CPU half of the registered pushes: the frozen push() finds the edits."""
import sys, time
import numpy as np, torch
import push as P
torch.set_num_threads(1)
D = sys.argv[1]
ids = np.arange(5851000, 5851048); S = np.load(f"{D}/push-states.npy"); T0 = time.time()
for b, s in zip(ids, S):
    w, r = [s[0]], []
    for which in (0, 1):
        for sign in (1, -1):
            v, r0, r1 = P.push(s[0], which, sign * P.SIZE, int(b)); w.append(v); r.append((r0, r1))
    g = np.random.default_rng([5839200, b])
    v = np.concatenate([np.full(16, s[0, :16].std()), np.full(256, s[0, 16:272].std()), np.full(160, s[0, 272:].std())]) * g.standard_normal(432)
    v *= np.linalg.norm(np.stack(w[1:3]) - s[0], axis=1).mean() / np.linalg.norm(v)
    np.savez(f"{D}/found-{b}.npz", W=np.stack(w + [s[0] + v, s[0] - v]), R=r, s=s)
print(f"done {time.time() - T0:.0f}s", flush=True)
