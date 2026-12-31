"""usage: score.py DIR   Score the registered test of blind-spot. Files in DIR come from run.sh. Intervals resample networks."""
import sys
import numpy as np
sys.path[:0] = [".", "runs/7e5263014253c0c0"]
import leaders as L
d = sys.argv[1]; get = lambda n: dict(np.load(f"{d}/{n}.npz")); z, s = get("panel"), get("small"); four = np.concatenate([get("four_a")["finished4"], get("four_b")["finished4"]]).sum(1); heat4, noise4 = get("rescue")["heat4"].sum(1), get("noise")["noise4"].sum(1)
r = lambda a, b: np.corrcoef(a, b)[0, 1]; ok = []
def boot(f, *v): I = np.random.default_rng(6700).integers(0, len(v[0]), (10000, len(v[0]))); return np.quantile([f(*(x[i] for x in v)) for i in I], [.025, .975])
def ci(f, *v, p=3): q = boot(f, *v); return f"{f(*v):+.{p}f} [{q[0]:+.{p}f}, {q[1]:+.{p}f}]"
def say(name, text, held): ok.append(bool(held)); print(f"{'HELD  ' if held else 'FAILED'} {name}\n         {text}")
rms = lambda v, a: np.sqrt(((v - a) ** 2).mean()); mean = lambda v: v.mean()
N, A = len(z["acc"]), len(z["ages"]); by = {0: s["ages0"].reshape(N, A), 2: s["ages2"].sum(1).reshape(N, A), 3: s["ages3"].sum(1).reshape(N, A)}; n = len(four); a = z["acc"][:n, -1]; at = {0: by[0][:n, -1], 2: by[2][:n, -1], 3: by[3][:n, -1], 4: four}; name = {0: "ordinary deduction", 2: "two leaders", 3: "three leaders", 4: "four leaders"}
print(f"{N} fresh networks, end {z['end'].mean():.3f} sd {z['end'].std(ddof=1):.3f}, range {z['end'].min():.3f} to {z['end'].max():.3f}\n\nFinished networks, the first {n}. True accuracy {a.mean():.4f} sd {a.std(ddof=1):.4f}")
for k, v in at.items(): print(f"  {name[k]:20s} calculated {v.mean():.4f} sd {v.std(ddof=1):.4f}   r with true {ci(r, v, a, p=2)}   rms error {rms(v, a):.4f}   mean error {(v - a).mean():+.4f}")
print(f"\nBy age, {N} networks. r of the calculated with the true accuracy at that age, and the calculated level")
for j, t in enumerate(z["ages"]): print(f"  {t:7d}  true {z['acc'][:, j].mean():.3f}   " + "   ".join(f"{name[k]} {ci(r, by[k][:, j], z['acc'][:, j], p=2)} {by[k][:, j].mean():.3f}" for k in (0, 2, 3)))
q0, q4 = boot(r, at[0], a), boot(r, four, a); print()
say("1. PRIMARY. Four leaders see luck, ordinary deduction does not", f"r {r(four, a):+.3f} [{q4[0]:+.3f}, {q4[1]:+.3f}], predicted at least .75 with the interval above .60. ordinary {r(at[0], a):+.3f} [{q0[0]:+.3f}, {q0[1]:+.3f}], predicted at most .20", r(four, a) >= .75 and q4[0] >= .6 and r(at[0], a) <= .2)
R, B = [r(at[k], a) for k in (2, 3, 4)], [abs((at[k] - a).mean()) for k in (2, 3, 4)]; say("2. Every added place helps", f"r {R[0]:.3f}, {R[1]:.3f}, {R[2]:.3f}. mean error {B[0]:.3f}, {B[1]:.3f}, {B[2]:.3f}. predicted rising and falling", R[0] < R[1] < R[2] and B[0] > B[1] > B[2])
say("3. The level is close", f"rms error {rms(four, a):.4f}, predicted at most .035. ordinary {rms(at[0], a):.4f}, predicted at least .40", rms(four, a) <= .035 and rms(at[0], a) >= .4)
w = np.argsort(z["now"])[: len(z["now"]) // 3]; m = len(w); T = z["hacc"][1][w] - z["hacc"][0][w]; H = {0: s["heat0"], 2: s["heat2"].sum(1), 3: s["heat3"].sum(1), 4: heat4}; G = {k: v[m:] - v[:m] for k, v in H.items()}; g4, g0 = boot(mean, G[4]), boot(mean, G[0])
say("4. They notice a rescue", f"weakest {m} of {len(z['now'])} heated: true {ci(mean, T)}. " + ". ".join(f"{name[k]} {ci(mean, G[k])}" for k in G) + ". predicted for four an interval above zero and .5 to 2 times the true gain, for ordinary an interval not above zero", g4[0] > 0 and .5 <= G[4].mean() / T.mean() <= 2 and g0[0] <= 0)
b, v = z["nacc"][1:], noise4[1:]; say("5. They follow ARC's test, noisy copies of its example", f"24 new directions, sd .004, true {b.mean():.3f} sd {b.std(ddof=1):.3f}: r {ci(r, v, b)}, predicted at least .93. mean error {(v - b).mean():+.3f}, spread of the error {np.std(v - b):.4f}, predicted at most .025. clean example {noise4[0]:.3f}, true {z['nacc'][0]:.3f}. three leaders r {r(s['noise3'].sum(1)[1:], b):+.3f}, two {r(s['noise2'].sum(1)[1:], b):+.3f}, ordinary {r(s['noise0'][1:], b):+.3f}", r(v, b) >= .93 and np.std(v - b) <= .025)
x = get("ladder"); x = {k: x[k][0].sum(1) for k in x if k not in ("modes", "at")}; t = x["none"]; c = {k: r(u, t) for k, u in x.items() if k != "none"}; print(f"\nBest case with exact steps, {len(t)} networks: " + ", ".join(f"{k} {u.mean():.3f} r {r(u, t):+.2f}" for k, u in x.items()))
say("6. Neither order nor signs suffice alone", f"order {c['order3']:+.2f}, signs {c['gauss3+sign']:+.2f}, predicted at most .25. both {c['order3+sign']:+.2f}, predicted at least .50", c["order3"] <= .25 and c["gauss3+sign"] <= .25 and c["order3+sign"] >= .5)
base = x["order3+sign"]; D = {k: (x[k].mean() - base.mean(), c[k] - c["order3+sign"]) for k in ("order3+sign+on", "order5p3+sign")}; say("7. With order and signs known, on/off states and more values add nothing", "change in level and r: " + ", ".join(f"{k} {u:+.3f} {y:+.2f}" for k, (u, y) in D.items()) + ". predicted under .02 and under .10", all(abs(u) < .02 and abs(y) < .1 for u, y in D.values()))
S = [get(f"switches{j}")["v"] for j in range(A)]; dec, und = [u[:, 4].mean() for u in S], [(u[:, 0] - u[:, 4]).mean() for u in S]; say("8. In the blind window training adds only switches thrown by arrival order", "by age " + ", ".join(f"{t:,}: decided {i:.3f} undecided {j:.3f}" for t, i, j in zip(z["ages"], dec, und)) + f". from 8,192 to 32,768 decided {dec[2] - dec[0]:+.3f}, predicted at least +.07, undecided {und[2] - und[0]:+.3f}, predicted within .015 of zero", dec[2] - dec[0] >= .07 and abs(und[2] - und[0]) < .015)
def work(K):  # multiply-adds of one estimate as coded, a normal density or integral counted as ten
    c = 0
    for t in range(10):
        k, k1 = min(t, K), min(t + 1, K); c += len(L.places(t, k)[0]) * (k + 1) * (2 * 16**3 + 256 * (k + 1))
        for u, ch, par in L.moves(t, K):
            for c1 in range(k1 + 1):
                f = lambda J: L.fine(t + 1, k1, c1, J)
                for _, V0, *_ in L.rules(t, K, u, c1, f(3), 2, f(3)) if t == 9 else L.rules(t, K, u, c1, f(3) if t + 1 > K else 4): c += par.size * len(V0) * (16 * (k + 1) + 16 * 25 + (16 * (k1 + 1) + 5 * 256 if t < 9 else 4 * 9 * 16 * 18 + 2000))
    return c
print("\nWork of one estimate in forward passes of the network: " + ", ".join(f"{name[K]} {work(K) / 2880:.2g}" for K in (2, 3, 4)) + f". Sampling with as many inputs would err by {np.sqrt((a * (1 - a)).mean() / (work(4) / 2880)):.1e} at four leaders, so this is no match for sampling at equal work")
print(f"\n{sum(ok)} of {len(ok)} predictions held. " + ("SUPPORTED" if ok[0] and sum(ok[1:]) >= 5 else "REFUTED" if r(four, a) < .5 or r(at[0], a) > r(four, a) - .2 else "MIXED"))
