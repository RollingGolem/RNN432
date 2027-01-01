"""F(y) = level + slope . y - 1/2 sum curve_k y_k^2 - sum_j height_j (sqrt(1 + (fold_j . y + place_j)^2) - sqrt(1 + place_j^2)), fitted to values and slopes by damped Gauss-Newton steps."""
import torch as th
def answer(p, y): w, b, a, s, h, c = p; t = y @ w.T + b; r = th.sqrt(1 + t * t); return c + y @ s - y * y @ h / 2 - (r - th.sqrt(1 + b * b)) @ a, s - y * h - (a * t / r) @ w
def normal(p, y, v, g):
    """Half the squared miss, its gradient and its Gauss-Newton matrix, mean over samples. Sums over the slopes' components are done in closed form, so nothing of size samples x components x parameters is built."""
    w, b, a, s, h, c = p; n, q = y.shape; F = len(b); t = y @ w.T + b; r = th.sqrt(1 + t * t); r0 = th.sqrt(1 + b * b); G = t / r; A, B, C, R = a * G, a * r**-3, a * (G - b / r0), r - r0; e = c + y @ s - y * y @ h / 2 - R @ a - v; E = s - y * h - A @ w - g; Ew = E @ w.T; W = w @ w.T; one = th.eye(q, dtype=y.dtype, device=y.device); y2 = y * y / 2
    i, j = th.triu_indices(F, F, device=y.device); k, l = th.triu_indices(q, q, device=y.device); X = (A[:, i] * A[:, j] + B[:, i] * B[:, j] * W[i, j]).T @ (y[:, k] * y[:, l]); M = y.new_zeros(F, F, q, q); M[i[:, None], j[:, None], k, l] = X; M[i[:, None], j[:, None], l, k] = X; M[j[:, None], i[:, None], k, l] = X; M[j[:, None], i[:, None], l, k] = X; AA = A.T @ A
    BAy = th.einsum("nja,nb->jab", B[:, :, None] * A[:, None], y); ww = M.permute(0, 2, 1, 3) + th.einsum("jab,jc->jbac", BAy, w) + th.einsum("jab,jc->acjb", BAy, w) + AA[:, None, :, None] * one[None, :, None]  # (j, l, j', l')
    Ay, By = A.T @ y, B.T @ y; mix = lambda U, V: th.einsum("nj,nl,nk->jlk", A, y, U) + th.einsum("nj,nl,nk->jlk", B, y, V) * W[:, None] + (A.T @ V)[:, None] * w.T[None]
    wb, wa = mix(C, B), mix(R, G); ws = -th.einsum("nj,nl,nk->jlk", A, y, y) - By[:, :, None] * w[:, None] - one * A.sum(0)[:, None, None]; wh = th.einsum("nj,nl,nk->jlk", A, y, y2) + th.einsum("nj,nl,nk->jlk", B, y, y) * w[:, None] + one * Ay[:, :, None]
    bs, as_ = -C.T @ y - B.sum(0)[:, None] * w, -R.T @ y - G.sum(0)[:, None] * w; bh, ah = C.T @ y2 + By * w, R.T @ y2 + (G.T @ y) * w; flat = lambda x: x.reshape(F * q, -1); col = lambda x: -x.sum(0)[:, None]
    H = th.cat([th.cat([ww.reshape(F * q, F * q), flat(wb), flat(wa), flat(ws), flat(wh), -flat(Ay)], 1), th.cat([flat(wb).T, C.T @ C + (B.T @ B) * W, C.T @ R + (B.T @ G) * W, bs, bh, col(C)], 1), th.cat([flat(wa).T, (C.T @ R + (B.T @ G) * W).T, R.T @ R + (G.T @ G) * W, as_, ah, col(R)], 1),
                th.cat([flat(ws).T, bs.T, as_.T, y.T @ y + n * one, -y.T @ y2 - th.diag(y.sum(0)), y.sum(0)[:, None]], 1), th.cat([flat(wh).T, bh.T, ah.T, (-y.T @ y2 - th.diag(y.sum(0))).T, y2.T @ y2 + th.diag(2 * y2.sum(0)), col(y2)], 1), th.cat([-flat(Ay), -C.sum(0)[:, None], -R.sum(0)[:, None], y.sum(0)[:, None], -y2.sum(0)[:, None], y.new_full((1, 1), n)]).T])
    d = th.cat([(-(A * e[:, None] + B * Ew).T @ y - A.T @ E).flatten(), -C.T @ e - (B * Ew).sum(0), -R.T @ e - (G * Ew).sum(0), y.T @ e + E.sum(0), -y2.T @ e - (E * y).sum(0), e.sum()[None]]); return ((e @ e + (E * E).sum()) / n).item(), d / n, H / n
PRIOR = 1e-4, 1e-4, 1e-2, 1e-9, 1e-3, 1e-9  # a small cost on size keeps far folds from going wild
def fitted(p, y, v, g, moving, steps):
    sizes = [x.numel() for x in p]; cut = lambda z: [x.view(q.shape) for x, q in zip(z.split(sizes), p)]; free = th.cat([th.full((n,), i in moving, device=y.device) for i, n in enumerate(sizes)]); prior = th.cat([y.new_full((n,), q * q) for n, q in zip(sizes, PRIOR)]); z = th.cat([x.flatten() for x in p]); damp = .01
    def at(z): f, d, H = normal(cut(z), y, v, g); return f + (prior * z) @ z, d + prior * z, H + th.diag(prior)
    f, d, H = at(z)
    for _ in range(steps):
        K = H[free][:, free]; scale = K.diagonal()
        while damp < 1e9:
            new = z.clone(); new[free] -= th.linalg.solve(K + th.diag(damp * scale + 1e-10 * scale.max()), d[free]); got = at(new)
            if got[0] < f: break
            damp *= 4
        else: break
        done = got[0] > (1 - 1e-4) * f; z, (f, d, H), damp = new, got, max(damp / 3, 1e-9)
        if done: break
    return cut(z)
if __name__ == "__main__":  # the closed form against the plain one
    th.manual_seed(0); q, F, n = 4, 3, 50; y, v, g = th.randn(n, q).double(), th.randn(n).double(), th.randn(n, q).double(); p = [th.randn(*s).double() for s in ((F, q), (F,), (F,), (q,), (q,), (1,))]; sizes = [x.numel() for x in p]; z = th.cat([x.flatten() for x in p])
    def miss(z): a, b = answer([x.view(k.shape) for x, k in zip(z.split(sizes), p)], y); return th.cat([a - v, (b - g).flatten()])
    J, e = th.func.jacfwd(miss)(z), miss(z); f, d, H = normal(p, y, v, g); print("largest difference: miss %.1e, gradient %.1e, matrix %.1e" % (abs(e @ e / n - f), abs(J.T @ e / n - d).max(), abs(J.T @ J / n - H).max()))
