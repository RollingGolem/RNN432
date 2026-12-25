"""Pilot. How much of a network's accuracy at a given step is held down by its current learning rate?"""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
T0 = time.time()
N, AGES = 256, (2048, 4096, 8192, 16384)
seeds = 5900000 + np.arange(N)
out, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=16384, checks=1024, keep=AGES, average=True, n=8192)
base = {int(t): i for i, t in enumerate(out["at"])}
print(f"{time.time() - T0:.0f}s base. raw accuracy", out["acc"].mean(0).round(3))
print("averaged weights (256-update memory)  ", out["avg_acc"].mean(0).round(3), flush=True)
rec = {}
for age in AGES:
    for Q in (128, 512, 2048):
        cool = H.recipe(lambda t, a=age, q=Q: H.arc_rate(a) * np.maximum(0, 1 - (t - a) / q))
        o, _, E = H.live(kept[age], seeds, begin=age, end=age + Q, checks=[age + Q], recipes=(cool,), n=8192)
        rec[age, Q] = o["acc"][:, 0]
        if Q == 2048:
            hot = H.recipe(lambda t, a=age: np.full(np.shape(t), H.arc_rate(a)))
            o2, _, _ = H.live(E, seeds + 10**6, begin=age + Q, end=age + Q + 512, checks=[age + Q + 32, age + Q + 128, age + Q + 512], recipes=(hot,), n=8192)
            rec[age, "reheated"] = o2["acc"]
    r = out["acc"][:, base[age]]
    print(f"age {age:6d} lr {H.arc_rate(age):.4f}: raw {r.mean():.3f} (sd {r.std():.3f}) | cooled over 128, 512, 2,048 updates " + ", ".join(f"{rec[age, q].mean():.3f}" for q in (128, 512, 2048))
          + f" (sd {rec[age, 2048].std():.3f}) | reheated 32, 128, 512 updates " + ", ".join(f"{v:.3f}" for v in rec[age, "reheated"].mean(0)) + f" | r(raw, cooled) {np.corrcoef(r, rec[age, 2048])[0, 1]:+.2f}", flush=True)
F = out["acc"][:, [base[t] for t in range(12288, 16385, 1024)]].mean(1)
print("later accuracy (12,288-16,384) sd", F.std().round(4))
for age in AGES[:3]:
    print(f"  r with later accuracy: raw at {age} {np.corrcoef(out['acc'][:, base[age]], F)[0, 1]:+.2f}, averaged {np.corrcoef(out['avg_acc'][:, base[age]], F)[0, 1]:+.2f}, cooled from {age} {np.corrcoef(rec[age, 2048], F)[0, 1]:+.2f}")
print(f"cooled at 16,384 against later accuracy r {np.corrcoef(rec[16384, 2048], F)[0, 1]:+.2f}   total {time.time() - T0:.0f}s")
