"""usage: level.py PANEL OUT.npz parts NETWORK...   Calculated accuracy of clean networks with parts of the calculation left out.
       level.py PANEL OUT.npz follow SD COPIES NETWORK...   The whole calculation run on noisy copies one by one, against their true accuracy."""
import sys, time
import numpy as np, torch as th, calc, score
panel, out, mode, rest = np.load(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]; D = calc.D; t0 = time.time(); everything = calc.functions, calc.CUTS
def without_lower(n, V, low, s, K): f = everything[0](n, V, low, s, K); f[:, 1 + len(calc.products(K)):] = 0; return f
if mode == "parts":
    W = th.stack([score.network(panel, n) for n in rest]); true = score.truth(W, 77, n=2**22).cpu().numpy(); table = {}; print(f"{'':52s}", *[f"{n:>7s}" for n in rest]); print(f"{'true accuracy':52s}", *[f"{v:7.4f}" for v in true])
    for K in (3, 4):
        for name, f, cuts in (("order and signs", without_lower, ()), ("and a term for every lower input", everything[0], ()), ("and how close neighbouring leaders are", *everything)):
            calc.functions, calc.CUTS = f, cuts; calc.ways.cache_clear(); calc.frame.cache_clear(); v = th.cat([calc.accuracy(w, K) for w in W.split(1)]).cpu().numpy(); e = v - true; table[f"{K} {name}"] = v; print(f"{K} leaders, {name:42s}", *[f"{q:+7.4f}" for q in e], f"  mean {e.mean():+.4f} rms {np.sqrt((e**2).mean()):.4f} r {np.corrcoef(v, true)[0, 1]:.3f}  {time.time() - t0:.0f}s", flush=True)
    np.savez(out, names=rest, true=true, **table)
else:
    sd, copies = float(rest[0]), int(rest[1]); keep = {}
    for name in rest[2:]:
        W = score.network(panel, name); d = th.randn(copies, 432, generator=th.Generator(device=D).manual_seed(2 * 10**6 + (int(name) if name.isdigit() else 999)), device=D) * sd; y = score.truth(W + d, 78, n=2**22).cpu().numpy(); v = th.cat([calc.accuracy(w) for w in (W + d).split(1)]).cpu().numpy(); e = v - y; keep[name] = np.stack([v, y])
        print(f"{name:>8s} {copies} copies at noise {sd}: true {y.mean():.4f} spread {y.std():.4f} | calculated: mean error {e.mean():+.4f}, spread of the error {e.std():.4f}, rms {np.sqrt((e**2).mean()):.4f}, r {np.corrcoef(v, y)[0, 1]:.4f}  {time.time() - t0:.0f}s", flush=True)
    np.savez(out, sd=sd, **keep)
