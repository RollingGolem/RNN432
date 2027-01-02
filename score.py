"""Score ideas on ARC's questions against random sampling with the same work. Without NAMES it scores what is best so far.

uv run score.py accuracy [NAMES]   functions f(W, n, salt) that give the accuracy of networks W (networks, 432), for work that grows with n
uv run score.py rare [NAMES]       functions f(W, n, salt, levels) that give their chances of confident errors (networks, levels)
uv run score.py advice [NAMES]     modules with write(W), bytes on one network, and read(bytes, W, d), the accuracy of every W + d (changes, 432)

--fresh takes 12 networks grown on the spot instead of ARC's six. Nobody has seen them, so no idea can be tuned to them. --seed N grows the same ones again.
NAMES are import paths such as az.deduce.along or ideas.mine.f. Kernels count their own work, an idea in plain torch adds its multiply-adds to az.reading.WORK.
"""
import argparse
import time
from importlib import import_module

import numpy as np
import torch as th

from az import herd, nets
from az.reading import counted

BEST = dict(accuracy=["az.reading.reading", "az.deduce.along", "az.deduce.accuracy"], rare=["az.deduce.rare"], advice=["az.note", "az.advice"])
SALTS, SECONDS = 8, 1.5  # repeats at every size, and how long an idea may have taken before it goes one size up
NOISE, COPIES = (0.0005, 0.001, 0.002, 0.004), 128  # on all weights


def ladder(name, W, *more):
    """Estimates of f for rising n (salts, networks, ...), with their passes a network, until the time is up."""
    module, f = name.rsplit(".", 1)
    f, n, begun = getattr(import_module(module), f), 2**9, time.time()
    while time.time() - begun < SECONDS and n <= 2**21:
        got, passes = counted(lambda: th.stack([f(W, n, salt, *more).double() for salt in range(SALTS)]))
        yield n, got, max(passes / SALTS / len(W), 1e-9)
        n *= 4


def accuracy(names, labels, W, wrong):
    p = wrong[:, 0]
    for name in names:
        print(f"\n{name}\n{'n':>9} {'passes':>9} {'rms error':>10}   squared error over sampling's")
        for n, got, passes in ladder(name, W):
            e, fair = (1 - got - p).square().mean(0), p * (1 - p) / passes
            some = th.randint(len(p), (4000, len(p)), device=p.device)
            low, high = (e[some].sum(1) / fair[some].sum(1)).quantile(th.tensor([0.025, 0.975], device=p.device).double())
            worst = (e / fair).argmax()
            print(f"{n:9d} {passes:9.2g} {e.mean().sqrt():10.6f}   {e.sum() / fair.sum():.3f} [{low:.3f}, {high:.3f}], worst {(e / fair)[worst]:.3f} on {labels[worst]}", flush=True)


def rare(names, labels, W, wrong):
    wrong = wrong.where(wrong > 3e-8, th.nan)  # what the truth has seen too seldom does not count
    print("chances, medians: " + ", ".join(f"level {c:g} {p:.1e}" for c, p in zip(nets.LEVELS, wrong.nanquantile(0.5, 0))))
    for name in names:
        print(f"\n{name}\n{'n':>9} {'passes':>9}   relative rms error by level (squared error over sampling's, where the error is below a half)")
        for n, got, passes in ladder(name, W, nets.LEVELS):
            e, fair = (got / wrong - 1).square().mean(0).nanmean(0), ((1 - wrong) / wrong / passes).nanmean(0)
            print(f"{n:9d} {passes:9.2g}   " + " ".join(f"{a:6.3f} {f'({b:.2g})' if a < 0.5 else '':7}" for a, b in zip(e.sqrt(), e / fair)), flush=True)


def advice(names, labels, W, wrong):
    g, tests = th.Generator(device=W.device).manual_seed(1), []
    for w, p in zip(W, wrong[:, 0]):  # all copies see the same inputs as their network, so what is left is the noise of a change
        d = th.randn(len(NOISE) * COPIES, 432, generator=g, device=W.device) * th.tensor(NOISE, device=W.device).repeat_interleave(COPIES)[:, None]
        all_ = th.as_tensor(herd.wrong(th.cat([w[None], w + d]), 2**23), device=W.device)[:, 0]
        tests.append((d, 1 - (p + all_[1:] - all_[0])))
    for name in names:
        module, rows, begun = import_module(name), [], time.time()
        for w, (d, true) in zip(W, tests):
            data, passes = counted(module.write, w)
            e, fair = (x.view(len(NOISE), -1).mean(1) for x in ((module.read(data, w, d) - true).square(), true * (1 - true)))
            rows.append((len(data), passes, e, fair / e))
        e, worth = (th.stack([r[k] for r in rows]) for k in (2, 3))
        print(f"\n{name}: {max(r[0] for r in rows)} bytes at most, {np.median([r[1] for r in rows]):.2g} passes and {(time.time() - begun) / len(W):.1f} s to write")
        for i, sd in enumerate(NOISE):
            print(f"  noise {sd:.4f}: rms error {e[:, i].mean().sqrt():.5f}, worth {worth[:, i].quantile(0.5):,.0f} sampled inputs in the median, {worth[:, i].min():,.0f} on {labels[worth[:, i].argmin()]}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("question", choices=BEST)
    a.add_argument("names", nargs="*")
    a.add_argument("--fresh", action="store_true")
    a.add_argument("--seed", type=int, default=int(time.time()))
    a = a.parse_args()
    if a.fresh:
        print(f"networks grown from --seed {a.seed}")
    with th.no_grad():
        globals()[a.question](a.names or BEST[a.question], *(nets.fresh(seed=a.seed) if a.fresh else nets.arc()))
