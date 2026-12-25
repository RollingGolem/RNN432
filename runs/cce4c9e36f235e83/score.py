"""usage: score.py FILE   Score the registered test of late renewal. Endpoint: accuracy of the averaged weights over the last four checks."""
import sys
import numpy as np
z = np.load(sys.argv[1]); A, names, ck = z["acc"].astype(float), list(z["arms"]), list(z["checks"]); D, L = A[:, :, -4:, 0, 1].mean(2), A[:, :, -4:, 1, 1].mean(2); n = D.shape[1]; I = np.random.default_rng(6300).integers(0, n, (10000, n))
ci = lambda d: f"{d.mean():+.4f} [{np.quantile(d[I].mean(1), .025):+.4f}, {np.quantile(d[I].mean(1), .975):+.4f}]"
print(f"{len(z['seeds'])} fresh starts, the weaker {n} at 32,768 operated on. intact end at {ck[-1]:,}: {D[0].mean():.4f} sd {D[0].std(ddof=1):.4f}, last-place {L[0].mean():.3f}")
for k in range(1, len(names)):
    d = D[k] - D[0]; print(f"{names[k]:20s} minus intact {ci(d)}   improved {np.mean(d > 0):.2f} of networks   last-place {ci(L[k] - L[0])}   spread x{D[k].std() / D[0].std():.2f}   by age " + ", ".join(f"{c:,}: {(A[k, :, i, 0, 1] - A[0, :, i, 0, 1]).mean():+.4f}" for i, c in enumerate(ck[:-4])))
print(f"designed minus random {ci(D[1] - D[2])}")
