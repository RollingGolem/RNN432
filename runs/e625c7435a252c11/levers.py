"""An atlas of levers. Every lever acts on the same starts and the same data as an untouched twin.
Two numbers per lever: how far it moves the average, and how much of each network's individual fate survives it."""
import numpy as np
import az.herd as H

IN, REC, OUT = slice(0, 16), slice(16, 272), slice(272, 432)
arc = H.arc_rate


def births(W, g):
    """Changes to the start. W is (n, 432)."""
    n = len(W)
    f = lambda **k: scale(W, **k)

    def scale(W, i=1, r=1, o=1):
        V = W.copy(); V[:, IN] *= i; V[:, REC] *= r; V[:, OUT] *= o; return V

    def recurrent(M):
        V = W.copy(); V[:, REC] = M.reshape(n, 256); return V
    Q = np.linalg.qr(g.standard_normal((n, 16, 16)))[0]
    R = W[:, REC].reshape(n, 16, 16)
    shift = np.eye(16, k=-1)
    I = np.eye(16)
    a = np.abs(W[:, IN])
    signs = lambda s: np.concatenate([a * s, W[:, 16:]], 1)
    dup = W.copy(); R2 = R.copy(); O2 = W[:, OUT].reshape(n, 10, 16).copy()
    dup[:, 8:16] = dup[:, :8]; R2[:, 8:] = R2[:, :8]; R2 = R2 / 1; dup[:, REC] = R2.reshape(n, 256)
    return {
        "birth: all weights x1/4": f(i=.25, r=.25, o=.25), "birth: all weights x1/2": f(i=.5, r=.5, o=.5), "birth: all weights x2": f(i=2, r=2, o=2),
        "birth: recurrent x0": f(r=0), "birth: recurrent x1/2": f(r=.5), "birth: recurrent x2": f(r=2),
        "birth: input x1/4": f(i=.25), "birth: input x4": f(i=4), "birth: output x1/4": f(o=.25), "birth: output x4": f(o=4), "birth: output x0": f(o=0),
        "birth: normal instead of uniform": (g.standard_normal(W.shape) * 0.25 / 3**.5),
        "birth: redraw 1% of variance": .99**.5 * W + .1 * g.uniform(-.25, .25, W.shape), "birth: redraw everything": g.uniform(-.25, .25, W.shape),
        "birth: orthogonal recurrent, gain .58": recurrent(.577 * Q), "birth: orthogonal recurrent, gain 1": recurrent(Q),
        "birth: half identity added": recurrent(R + .5 * I), "birth: identity added": recurrent(R + I),
        "birth: delay line added, gain .5": recurrent(R + .5 * shift), "birth: delay line added, gain 1": recurrent(R + shift),
        "birth: all inputs positive": signs(1), "birth: all inputs negative": signs(-1), "birth: inputs alternate in sign": signs(np.tile([1, -1], 8)),
        "birth: 8 units and their copies": dup,
    }


def recipes():
    """Changes to the way it is taught, for the whole life. Batch size and frozen weights are handled by the caller."""
    k = lambda f: H.recipe(lambda t: f(np.asarray(t, float)))
    warm = lambda w: k(lambda t: .01 * np.minimum(t / w, 1) * np.maximum(.01 ** (2 * t / 1048576), .01))
    out = {f"rate x{v:g}": k(lambda t, v=v: v * arc(t)) for v in (.1, .25, .5, 2, 4)}
    out |= {f"warmup {w:,}": warm(w) for w in (64, 1024, 4096, 65536)}
    out |= {"rate falls to 0 by 16,384": k(lambda t: .01 * np.minimum(t / 1024, 1) * np.maximum(0, 1 - t / 16384)),
            "ARC rate, last 2,048 updates cool to 0": k(lambda t: arc(t) * np.clip((16384 - t) / 2048, 0, 1))}
    out |= {f"momentum {b:g}": H.recipe(b1=b) for b in (0, .5, .95, .99)}
    out |= {f"scale memory {b:g}": H.recipe(b2=b) for b in (.9, .99, .9999)}
    out |= {f"epsilon {e:g}": H.recipe(eps=e) for e in (1e-5, 1e-4, 1e-3)}
    out |= {f"weight decay {d:g}": H.recipe(decay=d) for d in (0, .03, .3)}
    out |= {f"label smoothing {s:g}": H.recipe(smooth=s) for s in (.05, .2)}
    return out


def summary(name, L, L0, g=np.random.default_rng(0)):
    """Mean change with its interval, spread ratio and identity kept, relative to an untouched copy on other data."""
    n = len(L); d = L - L0; i = g.integers(0, n, (2000, n))
    r = lambda a, b: np.corrcoef(a, b)[0, 1]
    q = np.quantile(d[i].mean(1), [.025, .975])
    return f"{name:44s} {L.mean():.3f}  {d.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]  spread x{L.std() / L0.std():.2f}  identity {r(L, L0):+.2f}"
