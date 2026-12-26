"""usage: talent.py FULL.npz   After the forks, is a network its own constant plus one common curve? 64 whole lives, averaged weights."""
import sys
import numpy as np
z = np.load(sys.argv[1]); at = np.array(z["at"]); V = z["avg"].astype(float); rate = lambda t: .01 * np.minimum(t / 16384, 1) * np.maximum(.01 ** (2 * t / 2**20), .01)
for a0 in (8192, 16384, 32768, 65536):
    k = at >= a0; M = V[:, k]; E = np.log(1 - M); rows = []
    for name, Y, back in (("own constant + common curve (accuracy)", M, lambda y: y), ("own factor x common curve (log error)", E, lambda y: 1 - np.exp(y))):
        P = Y.mean(1, keepdims=True) + Y.mean(0, keepdims=True) - Y.mean(); rows.append((name, np.sqrt(((back(P) - M) ** 2).mean()), 1 - ((back(P) - M) ** 2).sum() / ((M - M.mean(0)) ** 2).sum()))
    print(f"from {a0:,}: sd between networks {M.std(0, ddof=1).mean():.3f}. " + "   ".join(f"{n}: miss {m:.4f}, explains {r:.2f} of the spread" for n, m, r in rows))
c = np.cumsum(rate(np.arange(2**20))); c2 = np.cumsum(rate(np.arange(2**20)) ** 2); m = 1 - V.mean(0); k = at >= 8192
print("age, distance, heat, mean error: " + "  ".join(f"{a}:{c[a - 1]:.0f},{c2[a - 1]:.2f},{e:.3f}" for a, e in zip(at[k][::4], m[k][::4])))
for name, cc in (("updates", at.astype(float)), ("distance", c[at - 1]), ("heat", c2[at - 1])):
    x, y = np.log(cc[k]), np.log(m[k]); b, a = np.polyfit(x, y, 1); print(f"error as a power of {name}: exponent {b:.3f}, rms miss of log error {np.sqrt(np.mean((y - a - b * x) ** 2)):.3f}")
