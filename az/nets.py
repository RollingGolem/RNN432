"""Networks to score ideas on, as rows of 432 weights a (16), R (16 x 16), O (10 x 16), and how often they are wrong.

From h = 0 a network takes ten normal inputs x one by one, h = ReLU(R h + a x). It is right if the largest of its scores O h is at the place of the second largest input.
It is wrong at level c if another score leads the right one by c |x| or more. Level 0 is the error rate, high levels are failures too rare to sample.

python -m az.nets measures ARC's six again, in 40 s.
"""
from pathlib import Path

import numpy as np
import torch as th

FILE = Path(__file__).parent.parent / "data" / "arc.npz"
LEVELS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)


def arc():
    """ARC's example and its seeds s0 to s4: names, weights (6, 432) and chances to be wrong (6, LEVELS)."""
    z = np.load(FILE)
    return list(z["names"]), th.as_tensor(z["W"], device="cuda").float(), th.as_tensor(z["wrong"], device="cuda")


def fresh(n=12, seed=0, long=0):
    """ARC's recipe for 131,072 updates, the last long networks for 1,048,576. Batches of 12 keep the training arithmetic the same."""
    from az import herd

    batches = []
    for start, stop, steps in ((0, n - long, 2**17), (n - long, n, 2**20)):
        for i in range(start, stop, 12):
            batches.append(th.as_tensor(herd.train(np.arange(i, min(i + 12, stop)) + seed, steps), device="cuda"))
    W = th.cat(batches)
    return [f"new {i}" for i in range(n)], W, th.as_tensor(herd.wrong(W, 2**32, 1, LEVELS), device="cuda")


if __name__ == "__main__":
    from az import herd

    names, W, _ = arc()
    np.savez(FILE, names=names, W=np.load(FILE)["W"], wrong=herd.wrong(W, 2**35, 7, LEVELS).get())
