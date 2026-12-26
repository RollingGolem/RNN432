"""usage: meltscore.py MELT.npz   Score the registered test of reheating (melt.py FIRST=6455000 HEAT=(.04,)). Thirds are by accuracy when the heat starts."""
import sys
import numpy as np
z = np.load(sys.argv[1]); N = len(z["seeds"]); k = list(np.round(z["heat"], 4)).index(.04); A, B, x, y = z["base"][:N, 1], z["base"][N:, 1], z["acc"][k, 0, :, 1], z["acc"][k, 1, :, 1]; d = ((x + y) - (A + B)).astype(float) / 2; I = np.random.default_rng(6455).integers(0, N, (10000, N)); third = np.argsort(np.argsort(z["now"])) * 3 // N; r = lambda a, b: np.corrcoef(a, b)[0, 1]
def ci(v): n = len(v); return "{:+.4f} [{:+.4f}, {:+.4f}]".format(v.mean(), *np.quantile(v[np.random.default_rng(1).integers(0, n, (10000, n))].mean(1), [.025, .975]))
low = np.quantile(d[I].mean(1), .025); l = z["last"][k, :, :, 1].mean() - z["last0"][:, 1].mean(); keep, twin, spread = (r(x, A) + r(y, B)) / 2, r(x, y), x.std(ddof=1) / A.std(ddof=1); ok = []
def say(name, text, held): ok.append(held); print(f"{'HELD  ' if held else 'FAILED'} {name}: {text}")
print(f"{N} fresh networks of age 32,768, never reheated {A.mean():.3f} sd {A.std(ddof=1):.3f}, copies on other data r {r(A, B):+.2f}. reheated at .04 {x.mean():.3f} sd {x.std(ddof=1):.3f}")
say("1. Heat raises the end of settled networks", f"{ci(d)}, predicted at least +.02 with the interval above zero", d.mean() >= .02 and low > 0)
say("2. It frees the poor and spares the rich", f"poor third {ci(d[third == 0])}, predicted at least +.045. rich third {ci(d[third == 2])}, predicted between -.01 and +.015", d[third == 0].mean() >= .045 and -.01 <= d[third == 2].mean() <= .015)
say("3. It shrinks luck", f"spread x{spread:.2f}, predicted at most .7", spread <= .7)
say("4. The end is dealt again, by the network and not by the data", f"r with never reheated {keep:+.2f}, predicted at most .5. r between copies on two data {twin:+.2f}, predicted at least .7", keep <= .5 and twin >= .7)
say("5. The skill at a last maximum carries it", f"{l:+.3f}, predicted at least +.07", l >= .07); print(f"\n{sum(ok)} of 5 predictions held")
