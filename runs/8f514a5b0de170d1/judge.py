"""usage: judge.py OUT.npz   Scores the five predictions of round two from the file along.py leaves. Intervals resample networks."""
import sys
import numpy as np
X = np.load(sys.argv[1])["rows"]; held = []; G = np.random.default_rng(0); med = np.median; BIAS, LEFT, R, WORTH = range(4); early, during, after, half = (X[:, i:i + 4] for i in (2, 8, 12, 16)); error = lambda q: np.hypot(q[:, BIAS], q[:, LEFT])
def ci(x): return "[%.3g, %.3g]" % tuple(np.percentile([med(x[G.integers(0, len(x), len(x))]) for _ in range(4000)], [2.5, 97.5]))
def say(ok, title, text): held.append(bool(ok)); print(f"{'HELD  ' if ok else 'FAILED'} {len(held)}. {title}\n         {text}")
q = after[:, WORTH] / during[:, WORTH]; say(med(q) <= 2, "PRIMARY. A note kept during training errs little more than one written after it", f"mean squared error, during over after: median {med(q):.2f} {ci(q)}, {q.min():.2f} to {q.max():.2f} on {len(q)} networks. predicted at most 2")
w = during[:, WORTH]; say(med(w) >= 3500 and w.min() >= 1000, "It replaces sampling", f"worth median {med(w):.0f} inputs {ci(w)}, lowest {w.min():.0f}, highest {w.max():.0f}. After training {med(after[:, WORTH]):.0f}. predicted a median of at least 3,500 and none under 1,000")
r = during[:, R]; say(med(r) >= .95, "It tells one noisy copy from another", f"r with the truth, median {med(r):.3f} {ci(r)}, lowest {r.min():.3f}. After training {med(after[:, R]):.3f}. rms error median {med(error(during)):.4f} and {med(error(after)):.4f}. predicted at least .95")
q = early[:, WORTH] / w; say(med(q) >= .5, "It is there on the way", f"worth at three quarters of training, on half the slopes, over worth at the end: median {med(q):.2f} {ci(q)}, median worth {med(early[:, WORTH]):.0f}. predicted at least .5")
q = w / half[:, WORTH]; say(med(q) >= 2, "A note left alone since half time errs more", f"mean squared error, half over during: median {med(q):.2f} {ci(q)}, {q.min():.2f} to {q.max():.2f}, worth median {med(half[:, WORTH]):.0f}. predicted at least 2")
print(f"\n{sum(held)} of {len(held)} predictions held. {'SUPPORTED' if held[0] and sum(held) >= 4 else 'REFUTED' if med(after[:, WORTH] / w) > 3 else 'MIXED'}")
