"""Score ideas on ARC's questions against random sampling with the same work. Without NAMES it scores what is best so far.

uv run score.py accuracy [NAMES]   functions f(W, n, salt) that give the accuracy of networks W (networks, 432), for work that grows with n
uv run score.py rare [NAMES]       functions f(W, n, salt, levels) that give their chances of confident errors (networks, levels)
uv run score.py advice [NAMES]     modules with write(W), bytes on one network, and read(bytes, W, d), the accuracy of every W + d (changes, 432)

--fresh grows 12 networks instead of using ARC's six. --seed N grows the same ones again.
NAMES are import paths such as az.cones.accuracy or ideas.mine.f. Kernels count their own work, an idea in plain torch adds its multiply-adds to az.reading.WORK.
"""
import argparse
import time
from importlib import import_module

import numpy as np
import torch as th

from az import herd, nets
from az.reading import counted

BEST = {"accuracy": ["az.cones.accuracy"], "rare": ["az.deduce.rare"], "advice": ["az.advice"]}
SALTS, SECONDS = 8, 1.5  # repeats at every size, and how long an idea may have taken before it goes one size up
NOISE, COPIES = (0.0005, 0.001, 0.002, 0.004), 128  # on all weights


def ladder(name, W, *more, through=None, step=4):
    """Estimates of f for rising n (salts, networks, ...), with their passes a network, until the time is up."""
    module, f = name.rsplit(".", 1)
    f, n, begun = getattr(import_module(module), f), 2**9, time.time()
    repeats = 1 if getattr(f, "deterministic", False) else SALTS
    while n <= (through or 2**21) and (through is not None or time.time() - begun < SECONDS):
        got, passes = counted(lambda n=n: th.stack([f(W, n, salt, *more).double() for salt in range(repeats)]))
        yield n, got, max(passes / repeats / len(W), 1e-9)
        n *= step


def ratio(e, fair):
    """Ratio of mean squared errors and a 95% interval resampling whole networks."""
    i = th.randint(len(e), (4000, len(e)), device=e.device, generator=th.Generator(device=e.device).manual_seed(0))
    low, high = (e[i].sum(1) / fair[i].sum(1)).quantile(e.new_tensor([0.025, 0.975]))
    fmt = ".3f" if high >= 0.01 else ".2g"
    return f"{e.sum() / fair.sum():{fmt}} [{low:{fmt}}, {high:{fmt}}]"


def accuracy(names, labels, W, wrong, through=None, step=4):
    p = wrong[:, 0]
    for name in names:
        runs = {"az.reading.reading": " (runs at ties)", "az.sheet.accuracy": " (Sobol bands)"}.get(name, "")
        print(f"\n{name}{runs}\n{'n':>9} {'passes':>10} {'bias':>10} {'rms error':>10}   squared error over sampling's")
        for n, got, passes in ladder(name, W, through=through, step=step):
            diff = got - (1 - p)
            e, fair = diff.square().mean(0), p * (1 - p) / passes
            worst = (e / fair).argmax()
            print(f"{n:9d} {passes:10.1f} {diff.mean():+10.6f} {e.mean().sqrt():10.6f}   {ratio(e, fair)}, worst {(e / fair)[worst]:.3f} on {labels[worst]}", flush=True)


def rare(names, labels, W, wrong, through=None):
    wrong = wrong.where(wrong > 3e-8, th.nan)  # what the truth has seen too seldom does not count
    print("chances, medians: " + ", ".join(f"level {c:g} {p:.1e}" for c, p in zip(nets.LEVELS, wrong.nanquantile(0.5, 0))))
    for name in names:
        print(f"\n{name}\n{'n':>9} {'passes':>9}   relative rms error by level (squared error over sampling's, where the error is below a half)")
        for n, got, passes in ladder(name, W, nets.LEVELS, through=through):
            e, fair = (got / wrong - 1).square().mean(0).nanmean(0), ((1 - wrong) / wrong / passes).nanmean(0)
            print(f"{n:9d} {passes:9.2g}   " + " ".join(f"{a:6.3f} {f'({b:.2g})' if a < 0.5 else '':7}" for a, b in zip(e.sqrt(), e / fair)), flush=True)


def advice(names, labels, W, wrong, passes=(), single=False, truth=2**23):
    g, tests = th.Generator(device=W.device).manual_seed(1), []
    groups = {f"noise {sd:.4f}": COPIES for sd in NOISE}
    if single:
        groups["one weight +.02"] = 432
    for w, p in zip(W, wrong[:, 0]):  # use common inputs for both sides of a change
        d = th.randn(len(NOISE) * COPIES, 432, generator=g, device=W.device) * th.tensor(NOISE, device=W.device).repeat_interleave(COPIES)[:, None]
        if single:
            d = th.cat([d, 0.02 * th.eye(432, device=W.device)])
        all_ = th.as_tensor(herd.wrong(th.cat([w[None], w + d]), truth), device=W.device)[:, 0]
        tests.append((d, 1 - (p + all_[1:] - all_[0])))

    for name in names:
        module, begun = import_module(name), time.time()
        notes, work = zip(*(counted(module.write, w) for w in W))
        seconds = (time.time() - begun) / len(W)
        runs = " (runs and fits changed copies)" if name == "az.note" else ""
        print(f"\n{name}{runs}   {max(map(len, notes))} bytes at most, {np.median(work):.3g} passes in the median, {max(work):.3g} at most and {seconds:.1f} s to write", flush=True)
        one = [counted(module.read, note, w, d[:1])[1] for w, note, (d, _) in zip(W, notes, tests)]
        print(f"  {np.mean(one):.2f} passes to read once including setup. Below, work per change in a batch.")
        print("  change              passes     rms error     worth in samples (median, worst)    squared error over sampling's")
        for extra in (0, *(passes if hasattr(module, "estimate") else ())):
            start = 0
            for kind, size in groups.items():
                use = slice(start, start + size)
                start += size
                errors, fair, cost = [], [], 0
                for w, note, (d, true) in zip(W, notes, tests):
                    if extra:
                        got, used = counted(module.estimate, w, note, d[use], extra)
                    else:
                        got, used = counted(module.read, note, w, d[use])
                    errors.append((got - true[use]).square().mean())
                    fair.append((true[use] * (1 - true[use])).mean())
                    cost += used / size
                cost /= len(W)
                e, f = th.stack(errors), th.stack(fair)
                worth = f / e
                bad = worth.argmin()
                print(f"  {kind:16}  {cost:9,.2f}     {e.mean().sqrt():.6f}   {worth.quantile(0.5):>11,.0f}   {worth[bad]:>10,.0f} on {labels[bad]:9}    {ratio(e, f / cost)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", choices=BEST)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--fresh", type=int, nargs="?", const=12, metavar="N", help="grow N new networks (default 12)")
    parser.add_argument("--long", type=int, default=0, metavar="K", help="give the last K fresh networks the full 1,048,576 updates")
    parser.add_argument("--seed", type=int, default=int(time.time()))
    parser.add_argument("--through", type=int, help="score the accuracy or rare ladder through n, ignoring the time limit")
    parser.add_argument("--step", type=int, choices=(2, 4), default=4, help="multiply n by this at each accuracy step (default 4)")
    parser.add_argument("--passes", type=int, nargs="+", default=[], help="also refine advice with estimate(W, bytes, d, passes) at these work targets")
    parser.add_argument("--single", action="store_true", help="also change each weight in turn by .02")
    parser.add_argument("--truth", type=int, default=2**23, help="inputs for measuring the effect of each change")
    a = parser.parse_args()
    if (a.fresh is not None and a.fresh < 1) or not 0 <= a.long <= (a.fresh or 0):
        parser.error("use --fresh N with N positive and 0 <= --long <= N")
    if a.question != "advice" and (a.single or a.passes):
        parser.error("--passes and --single are for advice")
    if a.question != "accuracy" and a.step != 4:
        parser.error("--step is for accuracy")
    if a.truth < 1 or any(p < 1 for p in a.passes) or (a.through is not None and a.through < 512):
        parser.error("use positive --truth and --passes, and --through of at least 512")
    if a.fresh:
        print(f"networks grown from --seed {a.seed}")
    with th.no_grad():
        batch = nets.fresh(a.fresh, a.seed, a.long) if a.fresh else nets.arc()
        args = {"advice": (a.passes, a.single, a.truth), "accuracy": (a.through, a.step), "rare": (a.through,)}[a.question]
        globals()[a.question](a.names or BEST[a.question], *batch, *args)
