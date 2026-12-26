"""The clock law. log(1 - accuracy) is a quadratic in log(sum of rate^p) for any schedule that ends at rate zero."""
import numpy as np


def schedule(k, budgets=(2048, 4096, 8192, 16384, 32768), low=.001, high=.03):
    """Random schedule number k: budget and a rate by update. Four random rates joined in log space, then a linear fall to zero over the last 10-40%."""
    g = np.random.default_rng([2025, 12, k]); x = budgets[k % len(budgets)]; end = g.uniform(.1, .4); knots = np.sort(np.r_[0, g.uniform(0, 1, 2), 1]) * x; rates = np.exp(g.uniform(np.log(low), np.log(high), 4))
    return x, lambda t: np.exp(np.interp(t, knots, np.log(rates))) * np.clip((x - np.asarray(t, float)) / (end * x), 0, 1)


def clock(x, rate, p):
    r = np.broadcast_to(rate(np.arange(x)), (x,)); return float((r[r > 0] ** p).sum())


def fit(points, error, p, degree=2):
    """points are (updates, rate function). Returns coefficients and the rms miss of log error."""
    u, y = np.log([clock(x, r, p) for x, r in points]), np.log(error); c = np.polyfit(u, y, degree); return c, float(np.sqrt(np.mean((np.polyval(c, u) - y) ** 2)))
