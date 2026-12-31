"""usage: follow.py OUT.npz N   The best reading run by itself on N noisy copies of ARC's example at sd .002, one by one, against their true accuracy on 2^22 inputs, next to the earlier calculation."""
import sys, time
import numpy as np, torch as th, curve, compare, calc, score
D = curve.D; t = time.time(); W = score.network(None, "example"); d, _ = compare.copies(W, 5 * 10**6, int(sys.argv[2])); X = W + d; y = score.truth(X, 5 * 10**6 + 9, n=2**22).double(); best, dropped = (x.double() for x in curve.reading(X)); old = th.cat([calc.accuracy(w) for w in X.split(1)]).double(); np.savez(sys.argv[1], true=y.cpu(), best=best.cpu(), dropped=dropped.cpu(), noise=old.cpu())
for k, p in (("best", best), ("dropped", dropped), ("noise", old)): e = p - y; print(f"{k:8s} rms error {(e**2).mean().sqrt():.5f}, mean {e.mean():+.5f}, spread left {e.std():.5f}, r {th.corrcoef(th.stack([p, y]))[0, 1]:.4f}")
print(f"{len(y)} copies, {time.time() - t:.0f}s")
