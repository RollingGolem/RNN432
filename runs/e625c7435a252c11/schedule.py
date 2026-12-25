"""What is the best recipe for a budget of x updates? Peak rate by warmup share by budget, rate falling linearly to zero, against ARC's recipe at the same age."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
N = globals().get("N", 64); TOP = globals().get("TOP", 16); FIRST = 5990000; T0 = time.time(); seeds = FIRST + np.arange(N); W = H.birth(seeds)
PEAK, WARM = (.0025, .005, .0075, .01, .014, .02, .03), (.05, .25, .5); out = {}
def plan(x, p, w): return H.recipe(lambda t: p * np.minimum(t / (w * x), 1) * np.minimum(1, np.maximum(0, (x - t) / ((1 - w) * x))))
arc = H.live(H.fresh(W), seeds, end=2**TOP, checks=[2**k for k in range(11, TOP + 1)], n=16384)[0]
print("budget    ARC's recipe at that age      best peak rate, warmup share: accuracy (spread)      by peak rate at the best warmup")
for k in range(11, TOP + 1):
    x = 2**k; R = [(p, w) for w in WARM for p in PEAK]; n = len(R)
    a = H.live(np.tile(H.fresh(W), (n, 1, 1)), np.tile(seeds, n), end=x, checks=[x], recipes=[plan(x, *r) for r in R], group=np.repeat(np.arange(n), N), panel=np.tile(seeds, n), n=16384)[0]["acc"][:, 0].reshape(n, N)
    m = a.mean(1); b = int(m.argmax()); out[x] = a; same = [i for i, r in enumerate(R) if r[1] == R[b][1]]; A = arc["acc"][:, list(arc["at"]).index(x)]
    print(f"{x:7d}   {A.mean():.3f} (sd {A.std():.3f})      {R[b][0]:g}, {R[b][1]:.0%}: {m[b]:.3f} (sd {a[b].std():.3f})   gain {m[b] - A.mean():+.3f} = {(m[b] - A.mean()) / A.std():.1f} sd of luck      " + " ".join(f"{R[i][0]:g}:{m[i]:.3f}" for i in same), flush=True)
np.savez(OUT + "/sched.npz", recipes=np.array(R), arc=arc["acc"], **{f"x{x}": v for x, v in out.items()})
print(f"total {time.time() - T0:.0f}s")
