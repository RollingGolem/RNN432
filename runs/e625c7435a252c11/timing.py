"""usage: timing.py SCHED.npz LAWTEST.npz   When is a unit of learning rate worth most? log(error) = quadratic in log(sum of w(u) rate^p), u the share of training already done.
Exploratory: the random schedules had been scored when this was written. Misses are out of sample, fitting on one set of schedules and testing on the other."""
import sys
import numpy as np
from law import schedule
z, y = np.load(sys.argv[1]), np.load(sys.argv[2]); X = sorted(int(k[1:]) for k in z.files if k.startswith("x")); B = tuple(int(b) for b in y["budgets"]); n = 400; u = (np.arange(n) + .5) / n
tri = lambda x, p, w: lambda t: p * np.minimum(t / (w * x), 1) * np.clip((x - t) / ((1 - w) * x), 0, 1)
A = [(x, tri(x, p, w)(u * x)) for x in X for p, w in z["recipes"]]; ea = np.log(1 - np.concatenate([z[f"x{x}"].mean(1) for x in X]).astype(float)); C = [(x, f(u * x)) for x, f in (schedule(k, B) for k in range(len(y["acc"])))]; ec = np.log(1 - y["acc"].astype(float).mean(1))
clock = lambda S, p, w: np.log([x * np.mean(w * r**p) for x, r in S]); fit = lambda c, e: np.polyfit(c, e, 2); miss = lambda e, g: np.sqrt(np.mean((e - g) ** 2))
both = lambda p, w: miss(np.concatenate([ea, ec]), np.polyval(fit(c := np.concatenate([clock(A, p, w), clock(C, p, w)]), np.concatenate([ea, ec])), c))
forms = {"no timing": lambda q: np.ones(n), "(share still ahead)^q": lambda q: (1 - u) ** q, "(share done)^-q": lambda q: u**-q, "exp(-q share done)": lambda q: np.exp(-q * u)}
print(f"{len(A)} regular and {len(C)} random schedules, spread of log error {ea.std():.3f} and {ec.std():.3f}\nweight of an update       best power   q      miss on all   regular to random: miss, explained   random to regular: miss, explained")
for name, f in forms.items():
    s, p, q = min((both(p, f(q)), p, q) for p in np.arange(.6, 2.01, .1) for q in ([0] if name == "no timing" else np.arange(0, 4.01, .1 if "done)^" not in name else .05) if name != "(share done)^-q" or np.arange else [0])); out = []
    for S, e, S2, e2 in ((A, ea, C, ec), (C, ec, A, ea)): g = np.polyval(fit(clock(S, p, f(q)), e), clock(S2, p, f(q))); out.append(f"{miss(e2, g):.3f}, {1 - miss(e2, g) ** 2 / e2.var():.3f}")
    print(f"{name:24s}  {p:.1f}          {q:.2f}   {s:.3f}         {out[0]}                       {out[1]}")
# Free weights: six equal parts of training, power fixed at the best simple form, fitted by coordinate search on both sets.
W = np.ones(6); part = np.minimum((u * 6).astype(int), 5); P = 1.2; best = both(P, W[part])
for step in (.5, .2, .1, .05):
    moved = True
    while moved:
        moved = False
        for j in range(1, 6):
            for m in (np.exp(step), np.exp(-step)):
                V = W.copy(); V[j] *= m; s = both(P, V[part])
                if s < best - 1e-6: W, best, moved = V, s, True
print(f"free weights of the six sixths of training (power {P}): " + " ".join(f"{v:.2f}" for v in W) + f"   miss {best:.3f}")
