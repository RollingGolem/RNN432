"""usage: early.py FULL.npz   Does early speed rank the end? Time to 75% and accuracy near 16,384 against the end, 64 whole lives."""
import sys
import numpy as np
z = np.load(sys.argv[1]); at = np.log2(z['at'].astype(float)); A = z['acc'].astype(float); end = z['cooled'][:, -1].astype(float); T = []
for a in A:
    k = np.argmax(a >= .75); T.append(at[k - 1] + (at[k] - at[k - 1]) * (.75 - a[k - 1]) / (a[k] - a[k - 1]) if a.max() >= .75 else np.nan)
T = np.array(T); r = lambda a, b: np.corrcoef(a, b)[0, 1]; I = np.random.default_rng(0).integers(0, 64, (4000, 64)); m = A[:, (z['at'] >= 12288) & (z['at'] <= 16384)].mean(1)
print('64 whole lives. log time to 75%% against the end r %+.2f [%+.2f, %+.2f], median time %d' % (r(-T, end), *np.quantile([r(-T[i], end[i]) for i in I], [.025, .975]), 2 ** np.median(T))); print('accuracy near 16,384 against the end r %+.2f [%+.2f, %+.2f]' % (r(m, end), *np.quantile([r(m[i], end[i]) for i in I], [.025, .975])))
