"""What does a network fail to heal? Shake it many ways at one age, train every copy on identical data, and measure what is left of each shake.
The linear map from shake to later difference has a few persistent directions. Everything that can still set copies apart lives there."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
AGE = globals().get("AGE", 8192); NETS = globals().get("NETS", 4); K = 1024; SIZE = globals().get("SIZE", .01); FIRST = 5960000; T0 = time.time()
LATER = [AGE + 256, AGE + 1024, 2 * AGE, 4 * AGE]; seeds = FIRST + np.arange(NETS)
S0 = H.live(H.fresh(H.birth(seeds)), seeds, end=AGE, checks=(), chunk=256)[2].get(); g = np.random.default_rng(5961)
rms = np.concatenate([np.repeat(np.sqrt((S0[:, 0, s] ** 2).mean(1, keepdims=True)), m, 1) for s, m in ((slice(0, 16), 16), (slice(16, 272), 256), (slice(272, 432), 160))], 1)  # each matrix shaken in proportion to its own size
E = g.standard_normal((NETS, K // 2, 432)); E = np.concatenate([E, -E], 1); A = np.repeat(S0[:, None], K + 1, 1); A[:, 1:, 0] += SIZE * E * rms[:, None]; A[:, :, 3] = A[:, :, 0]
st = np.repeat(seeds, K + 1); o, kept, _ = H.live(A.reshape(-1, 4, 432), st, begin=AGE, end=LATER[-1], checks=LATER[2:], keep=LATER, n=16384, chunk=256, average=True)
X = cp.asarray(np.random.default_rng(1).standard_normal((512, 10)), cp.float32)
def scores(W):
    W = cp.asarray(W, cp.float32); a, R, O = W[:, :16], W[:, 16:272].reshape(-1, 16, 16), W[:, 272:].reshape(-1, 10, 16); h = cp.zeros((len(W), len(X), 16), cp.float32)
    for t in range(10): h = cp.maximum(h @ R.swapaxes(1, 2) + X[None, :, t, None] * a[:, None], 0)
    s = h @ O.swapaxes(1, 2); s -= s.mean(2, keepdims=True); return s.reshape(len(W), -1)
res = {}
for i in range(NETS):
    f0 = scores(A[i, :, 0]); base = float(f0[0].std()); start = float(((f0[1:] - f0[0]) ** 2).mean()) ** .5 / base
    print(f"network {i}: shaken by {SIZE:.0%} per weight, scores move {start:.3f} of their spread at once")
    for t in LATER:
        W = kept[t][:, 0].reshape(NETS, K + 1, 432)[i]; sc = np.concatenate([np.repeat(np.sqrt((W[0, s] ** 2).mean()), m) for s, m in ((slice(0, 16), 16), (slice(16, 272), 256), (slice(272, 432), 160))])
        Y = (W[1:] - W[0]) / sc / SIZE; half = K // 2; odd = (Y[:half] - Y[half:]) / 2; B = np.linalg.lstsq(E[i, :half], odd, rcond=None)[0]; sv = np.linalg.svd(B, compute_uv=False)   # antisymmetric part is the linear response
        F = scores(W); d = F[1:] - F[0]; now = float((d ** 2).mean()) ** .5 / float(F[0].std()); C = cp.linalg.eigvalsh((d @ d.T).astype(cp.float64)).get()[::-1]; C = np.maximum(C, 0)
        res[f"{i}-{t}"] = sv; dim = C.sum() ** 2 / (C ** 2).sum(); k90 = int((np.cumsum(C) / C.sum() < .9).sum()) + 1
        print(f"   {t - AGE:6d} updates later: weights keep {np.sqrt((Y ** 2).mean()):.2f} of the shake, directions kept over half {int((sv > .5).sum()):3d}, grown {int((sv > 1).sum()):3d}, largest gain {sv[0]:.1f} | scores differ by {now:.3f} ({now / start:.2f} of the first difference), in {dim:.1f} effective directions, 90% in {k90}", flush=True)
    a = o["avg_acc"].reshape(NETS, K + 1, -1)[i]; print(f"   accuracy of the copies {4 * AGE - AGE} later: sd {a[1:, -1].std():.4f}")
np.savez(f"{OUT}/soft-{AGE}.npz", E=E, S0=S0, acc=o["avg_acc"].reshape(NETS, K + 1, -1), later=LATER, W=np.stack([kept[t][:, 0].reshape(NETS, K + 1, 432) for t in LATER], 2).astype("f"), **res)
print(f"total {time.time() - T0:.0f}s")
