"""usage: lawlong.py SCHED.npz [FRONTIER.npz]   The plain power law, fitted on budgets to 32,768 with 5% warmup, against budgets up to 32 times longer."""
import sys
import numpy as np
z = np.load(sys.argv[1]); R = z["recipes"]; X = sorted(int(k[1:]) for k in z.files if k.startswith("x")); i = [k for k, (p, w) in enumerate(R) if w == .05]
e = np.concatenate([1 - z[f"x{x}"][i].mean(1) for x in X]).astype(float); M = np.array([[1, np.log(x), np.log(R[k][0])] for x in X for k in i]); c, *_ = np.linalg.lstsq(M, np.log(e), rcond=None)
law = lambda x, p: float(np.exp(c @ [1, np.log(x), np.log(p)])); print(f"error = {np.exp(c[0]):.3f} updates^{c[1]:.3f} peak^{c[2]:.3f}, miss of log error {np.sqrt(np.mean((np.log(e) - M @ c) ** 2)):.3f} on {len(e)} schedules")
if len(sys.argv) < 3:
    for x in (65536, 131072, 262144, 2**20): print(f"{x:9,d}  " + "   ".join(f"{p:g}: {1 - law(x, p):.3f}" for p in (.01, .02, .03, .06)))
else:
    y = np.load(sys.argv[2]); off = []
    for k in sorted(int(f[3:]) for f in y.files if f.startswith("acc")):
        for j, p in enumerate(y["peaks"]):
            a = y[f"acc{k}"][j].astype(float); g = law(2**k, p); n = len(a); s = a.std(ddof=1) / n**.5; tag = ""
            if p <= .0301 and k <= 18: off.append(abs(np.log((1 - a.mean()) / g))); tag = "  registered"
            print(f"{2**k:9,d} updates, peak {p:g}: law {1 - g:.3f}, found {a.mean():.3f} +- {1.96 * s:.3f}, sd {a.std(ddof=1):.3f}, median {np.median(a):.3f}, best {a.max():.3f}, worst {a.min():.3f}, largest last {y[f'last{k}'][j].mean():.3f}{tag}")
    top = y["acc18"][list(np.round(y["peaks"], 4)).index(.03)].mean(); good = np.sum(np.array(off) < np.log(1.2)); print(f"{'HELD  ' if good >= 7 and top >= .94 else 'FAILED'} 4. The power law reaches budgets 8 times longer: error within 20% in {good} of {len(off)}, predicted at least 7. accuracy at 262,144 with peak .03 {top:.3f}, predicted at least .94")
