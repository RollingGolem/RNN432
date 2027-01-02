"""usage: score.py OUT   All arms on the networks of OUT/fresh.npz and OUT/long.npz and on ARC's six, then the registered predictions, once.
free    az.deduce.along: the state at the later leader deduced for its whole order, the boundary followed along the gap. SIZES ties with SALTS salts
run     the same ties with the network run up to there, which is az.reading.reading
lines   the first again at 2^13 ties with no bend kept
fixed   az.deduce.accuracy, every step deduced at a fixed gap, half as many cells as ties, for about the same work
Work is every product in passes of 2,880. Squared errors are over that of independent samples for the same work, p (1 - p) / passes, both summed over networks. Intervals resample networks."""
import subprocess, sys, time
import numpy as np, torch as th
sys.path.insert(0, ".")
from az import deduce as Q, herd, model, reading as R
SIZES, SALTS, PASS, NAMES = [2**k for k in (9, 11, 13, 15, 17)], (32, 16, 8, 4, 2), 2880, ("fresh", "long", "arc"); o = sys.argv[1]; th.set_grad_enabled(False); t0 = time.time(); W = {p: th.as_tensor(np.load(f"{o}/{p}.npz")["W"][:, -1], device="cuda").float() for p in NAMES[:2]}; W["arc"] = th.as_tensor(np.stack([np.concatenate([q.ravel() for q in model.load(n)]) for n in ("example", "s0", "s1", "s2", "s3", "s4")]), device="cuda").float()
def arms(W):
    out = {k: [] for k in ("free", "run", "fixed", "lines", "bends")}; work = {k: [] for k in ("free", "run", "fixed")}
    def add(k, f): v, w = R.counted(f); out[k][-1].append(1 - v.cpu().numpy()); work[k][-1].append(w / len(W))
    for n, many in zip(SIZES, SALTS):
        for k in ("free", "run", "fixed"): out[k].append([]); work[k].append([])
        for salt in range(1000, 1000 + many):
            add("free", lambda: Q.along(W, n, salt)); add("run", lambda: R.reading(W, n, salt)); cells = Q.cells(n // 2, Q.halvings(n // 2), salt); add("fixed", lambda: 1 - Q.errors(W, cells)[0])
        ties, means = Q.families(n, 1000); got = [Q.held(w, ties[0], means, 1.5 / n**.5) for w in W]; out["bends"].append([b / n for _, b in got])
        if n == 2**13: out["lines"] = [[1 - R.follow(w, Q.families(n, s)[0], given=Q.held(w, Q.families(n, s)[0][0], Q.families(n, s)[1], 1.5 / n**.5, 0)[0])[0].item() for w in W] for s in range(1000, 1000 + many)]
    return {k: [np.array(x) for x in v] for k, v in out.items()}, {k: np.array([np.mean(x) for x in v]) for k, v in work.items()}
true = {p: 1 - np.mean([herd.accuracy(w, 2**30, 850000 + i) for i in range(4)], 0) for p, w in W.items()}; got = {p: arms(w) for p, w in W.items()}; print(f"{sum(map(len, W.values()))} networks, {time.time() - t0:.0f} s")
G = np.random.default_rng(0); new = NAMES[:2]; show = lambda x, f="%.2f": ", ".join(f % v for v in x); held = []
def say(ok, title, text): held.append(bool(ok)); print(f"{'HELD  ' if ok else 'FAILED'} {len(held)}. {title}\n         {text}")
def table(k, i, panels=new): e = np.concatenate([((got[p][0][k][i] - true[p])**2).mean(0) for p in panels]); q = np.concatenate([true[p] * (1 - true[p]) / got[p][1][k][i] for p in panels]); return e, q
def ratio(k, i, panels=new): e, q = table(k, i, panels); return e.sum() / q.sum()
def ci(k, i, over=None):
    (e, q), x = table(k, i), G.integers(0, sum(len(true[p]) for p in new), (4000, sum(len(true[p]) for p in new))); r = e[x].sum(1) / q[x].sum(1)
    if over: (f, u) = table(over, i); r = r / (f[x].sum(1) / u[x].sum(1))
    return "[%.2f, %.2f]" % tuple(np.percentile(r, [2.5, 97.5]))
five = range(len(SIZES)); passes = [np.mean([got[p][1]["free"][i] for p in new]) for i in five]; free = [ratio("free", i) for i in five]; rel = lambda k, i, p: (got[p][0][k][i].mean(0) - got[p][0]["run"][i].mean(0)) / true[p]; both = lambda f, *a: np.concatenate([f(*a, p) for p in new])
say(max(free) < 1 and np.exp(np.log(free).mean()) <= .75, "PRIMARY. With the gap left free it beats sampling at every size", f"{show(SIZES, '%d')} ties, {show(passes, '%.3g')} passes: squared error over that of independent samples {show(free)}, intervals {' '.join(ci('free', i) for i in five)}. Medians {show([np.median(np.divide(*table('free', i))) for i in five])}. 131,072 updates {show([ratio('free', i, ['fresh']) for i in five])}, 1,048,576 {show([ratio('free', i, ['long']) for i in five])}. predicted below 1 at each and at most .75 in their geometric mean")
f = [free[i] / ratio("fixed", i) for i in five]; say(max(f) <= 1 / 3, "PRIMARY. The free gap is what does it", f"the same over that of cells at a fixed gap for about the same work {show(f, '%.3f')}, intervals {' '.join(ci('free', i, 'fixed') for i in five)}. Theirs over sampling {show([ratio('fixed', i) for i in five])}. predicted at most a third at each")
m, s = [both(rel, "free", i).mean() for i in five], [np.sqrt((both(rel, "free", i)**2).mean()) for i in five]; say(s[2] <= .01 and s[3] <= .007 and s[4] <= .004, "Forms of a whole order stand in for the run up to the later leader", f"error rate on the same ties over that with the network run there, less one: mean {show(m, '%+.4f')}, rms over networks {show(s, '%.4f')}. predicted an rms of at most .01, .007 and .004 at the last three")
k = [np.mean([b for p in new for b in got[p][0]["bends"][i]]) for i in five]; l = np.concatenate([(got[p][0]["lines"].mean(0) if hasattr(got[p][0]["lines"], "mean") else np.mean(got[p][0]["lines"], 0)) / got[p][0]["run"][2].mean(0) - 1 for p in new]); r = np.sqrt((l**2).mean()); say(k[2] <= 8 and r >= 3 * s[2], "A few neurons have to keep their bend", f"bends kept a family {show(k, '%.1f')}. With none of them at 8,192 ties the rate is off by {l.mean():+.4f} in the mean and {r:.4f} rms. predicted at most 8 at 8,192 ties, and at least 3 times the rms without them")
c = [free[i] / ratio("run", i) for i in five]; say(1.3 <= min(c) and max(c) <= 9, "What it costs not to run the network there", f"squared error for the same work over that of a reading that runs it {show(c)}. That reading over sampling {show([ratio('run', i) for i in five])}. predicted between 1.3 and 9")
a = [ratio("free", i, ["arc"]) for i in five]; say(sum(x < 1 for x in a) >= 4, "ARC's six", f"squared error over sampling's {show(a)}. predicted below 1 at four of five sizes at least")
e = {p: [np.sqrt(((got[p][0]["free"][i] - true[p])**2).mean()) for i in five] for p in NAMES}; say(all(x > y for p in new for x, y in zip(e[p], e[p][1:])), "It converges", "rms error " + "; ".join(f"{p} {show(e[p], '%.5f')}" for p in NAMES) + ". predicted falling at every step on both new groups")
t = subprocess.run([sys.executable, __file__.replace("score.py", "recount.py"), "example", "s1", "s2"], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": "."}).stdout; import re; x = re.findall(r"kernel counts (\d+), plain Python (\d+)", t); say(len(x) == 3 and all(u == v for u, v in x), "The count, product by product", t.strip().replace("\n", "\n         ") + "\n         predicted equal")
print(f"\n{sum(held)} of {len(held)} predictions held. {'SUPPORTED' if held[0] and held[1] and sum(held) >= 6 else 'REFUTED' if not held[0] and not held[1] else 'MIXED'}"); z = []
for w in th.cat([W[p] for p in new]):
    h, n, x = th.zeros(2**16, 16, device="cuda"), 160., th.randn(2**16, 10, device="cuda", generator=th.Generator(device="cuda").manual_seed(0))
    for t in range(10): h = (h @ w[16:272].view(16, 16).T + x[:, t:t + 1] * w[:16]).clamp(min=0); n += (16 if t < 9 else 10) * (h > 0).float().sum(1).mean().item()
    z.append(n / PASS)
print(f"\nEXPLORATORY. The deduced part skips products by zero. If sampling did, its pass would cost {np.mean(z):.2f} of one and the first line read {show([v / np.mean(z) for v in free])}.\n\nROWS   error rate | " + " | ".join(f"{n} ties, mean of {m} salts" for n, m in zip(SIZES, SALTS)))
for p in NAMES:
    for j, y in enumerate(true[p]): print(f"{p:5s} {j:2d} {y:.6f} | " + " ".join(f"{got[p][0]['free'][i][:, j].mean():.6f}" for i in five))
