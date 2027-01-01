"""usage: compare.py PANEL OUT.npz ARM NETWORK...   One arm of the test for each network, a row of the panel or one of ARC's names (PANEL -).
truth   accuracy of the network on 2^32 inputs and of all its changed copies: 512 noisy ones at each of four noise levels, 128 of each kind of edit. Their change is counted on 2^24 inputs that all share with the network
new     the note: its answers for these copies and for no change, bytes, passes an answer and passes to write
old     the earlier note, written for noise .002, answers for the same copies. Run with the library of that study on the path
clean   the pure reading with 32, 64, 128 and 256 points a group, with 128 and two other salts, its passes
single  the pure reading of 64 noisy copies run one by one, sd .002, and their accuracy on 2^30 inputs"""
import sys, time
import numpy as np, torch as th
D = "cuda"; NOISE = .0005, .001, .002, .004; EDITS = "rank one", "one unit's inputs", "one unit's outputs", "answers only", "a twentieth of the weights", "rounding", "gain"
def network(panel, name):
    from az import model
    return th.as_tensor(panel["W"][-1, int(name)] if panel is not None else np.concatenate([p.ravel() for p in model.load(name)]), device=D).float()
def copies(W, seed, each=512, few=128):
    """Changes of all weights but the 16 input weights, (4 x each + edits x few, 432). An edit has the size of noise .001 on all of them."""
    g = th.Generator(device=D).manual_seed(seed); draw = lambda *n: th.randn(*n, generator=g, device=D); pick = lambda n: th.randint(n, (few,), generator=g, device=D); noise = th.cat([s * draw(each, 432) for s in NOISE]); noise[:, :16] = 0
    rows, E, k = th.arange(few, device=D), th.zeros(len(EDITS), few, 27, 16, device=D), pick(26) + 1
    E[0, :, 1:17] = draw(few, 16, 1) * draw(few, 1, 16); E[1, rows, k] = draw(few, 16); E[2, rows, 1:, pick(16)] = draw(few, 26); E[3, :, 17:] = draw(few, 10, 16); E[4, :, 1:] = draw(few, 26, 16) * (th.rand(few, 26, 16, generator=g, device=D) < .05)
    w, step = W.view(27, 16)[1:], .001 * 12**.5; off = th.rand(few, 1, 1, generator=g, device=D); E[5, :, 1:] = ((w / step + off).round() - off) * step - w; E[6, :, 1:17] = draw(few, 1, 1).sign() * W[16:272].view(16, 16)
    E = E.flatten(2); size = E.norm(dim=2, keepdim=True).clamp(min=1e-9); E = th.where(th.arange(len(EDITS), device=D)[:, None, None] == 5, E, E / size * .001 * 416**.5); return th.cat([noise, E.flatten(0, 1)])
def truth(W, seed):
    from az import herd
    d = copies(W, seed); clean = np.mean([herd.accuracy(W[None], 2**30, seed + 20 + i)[0] for i in range(4)]); y = np.concatenate([herd.accuracy(th.cat([W[None], W + e]), 2**24, seed + 2 + i) for i, e in enumerate(d.split(1024))]); first = np.arange(0, len(y), 1025); base = np.repeat(y[first], np.diff(np.append(first, len(y))) - 1); return dict(clean=clean, y=np.delete(y, first) - base + clean)
def new(W, seed):
    from az import note; from tally import counted
    data, work = counted(note.write, W); return dict(p=note.read(data, th.cat([0 * W[None], copies(W, seed)])).cpu().numpy(), bytes=len(data), cost=note.cost(data), work=work, data=np.frombuffer(data.ljust(1728, b"\0"), np.uint8))
def old(W, seed):
    from az import note, reading
    data, work = reading.counted(note.write, W, .002); return dict(p=note.read(data, th.cat([0 * W[None], copies(W, seed)]) / .002).cpu().numpy(), bytes=len(data), cost=note.cost(data), work=work)
def clean(W, seed):
    from az.reading import reading; from tally import counted
    (main, work), rest = counted(lambda: reading(W).item()), [reading(W, **k).item() for k in (dict(points=32), dict(points=64), dict(points=256), dict(salt=1), dict(salt=2))]; return dict(r32=rest[0], r64=rest[1], r128=main, r256=rest[2], salt1=rest[3], salt2=rest[4], work=work)
def single(W, seed):
    from az import herd; from az.reading import reading
    X = W + .002 * th.randn(64, 432, generator=th.Generator(device=D).manual_seed(seed + 9), device=D); return dict(p=reading(X).cpu().numpy(), y=herd.accuracy(X, 2**30, seed + 10))
if __name__ == "__main__":
    panel, arm, rows = None if sys.argv[1] == "-" else np.load(sys.argv[1]), sys.argv[3], []; base = 12 * 10**7 + 100 * (0 if panel is None else int(panel["seeds"][0])); th.set_grad_enabled(False)
    for name in sys.argv[4:]:
        W = network(panel, name); t = time.time(); rows.append(globals()[arm](W, base + 100 * (int(name) if name.isdigit() else 900 + sum(map(ord, name))))); print(arm, name, {k: (float("%.6g" % x) if np.ndim(x) == 0 else np.shape(x)) for k, x in rows[-1].items()}, f"{time.time() - t:.1f}s", flush=True)
    np.savez(sys.argv[2], names=sys.argv[4:], **{k: np.array([r[k] for r in rows]) for k in rows[0]})
