"""Replace units of a network by designed or random ones. The give() of study `referees`, unchanged."""
import numpy as np

g = np.random.default_rng(5771000)
X = g.standard_normal((1500, 10))


def walk(w, x=X):
    """States after every step, for networks w (n, 432)."""
    a, R = w[:, :16].astype(float), w[:, 16:272].reshape(-1, 16, 16).astype(float)
    h, out = np.zeros((len(w), len(x), 16)), []
    for v in x.T:
        h = np.maximum(h @ R.swapaxes(1, 2) + v[None, :, None] * a[:, None], 0)
        out.append(h)
    return np.stack(out, 1)


def voice(w, h):
    O = w[:, 272:].reshape(-1, 10, 16)
    return h[:, -1].std(1) * np.linalg.norm(O - O.mean(1, keepdims=True), axis=1)


def give(S, kinds, rng):
    """Copy of S (networks, 3, 432) with one unit replaced per entry of kinds."""
    S = S.copy()
    taken = np.zeros((len(S), 16), bool)
    lead = np.maximum.accumulate(X, 1)[:, 1:9]
    for kind in kinds:
        for s in range(0, len(S), 128):
            w = S[s : s + 128, 0]
            h = walk(w)
            e = voice(w, h)
            e[taken[s : s + 128]] = np.inf
            for n, u in enumerate(e.argmin(1)):
                st, k = S[s + n], slice(None)
                H = h[n, 1:9].transpose(1, 0, 2).reshape(-1, 16).copy()
                H[:, u] = 0
                b = np.linalg.lstsq(H.T @ H + 1e-6 * np.trace(H.T @ H) / 16 * np.eye(16), H.T @ lead.reshape(-1), rcond=None)[0]
                sign = {"referee": -1.0, "cheerleader": 1.0}.get(kind)
                if sign is None:
                    a, row = rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25, 16)
                else:
                    z = np.maximum(h[n, 8] @ (b * (np.arange(16) != u)) + sign * X[:, 9], 0)
                    c = np.median(h[n, 9].std(0)) / z.std()
                    a, row = sign * c, c * b
                    row[u] = 0
                R, O = st[0, 16:272].reshape(16, 16), st[0, 272:].reshape(10, 16)
                R[:, u], O[:, u] = 0, 0
                st[0, u], R[u] = a, row
                for q in (1, 2):
                    fill = (lambda p: 0) if q == 1 else np.median
                    A, B, C = st[q, :16], st[q, 16:272].reshape(16, 16), st[q, 272:].reshape(10, 16)
                    A[u] = fill(A)
                    v = fill(B)
                    B[u], B[:, u] = v, v
                    C[:, u] = fill(C)
                taken[s + n, u] = True
    return S
