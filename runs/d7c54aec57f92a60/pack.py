"""A range coder for arrays of whole numbers. Every number follows a two-sided geometric law whose width is a sum of one part for each place along the axes named. The length of the string is the size of what it holds."""
import numpy as np
TOP, WIDE, FAR = 1 << 16, 46, 1 << 15
def law(width): s = 2 ** (width / 4 - 2); M = min(6000, int(12 * s) + 2); p = np.exp(-abs(np.arange(-M, M + 1)) / s); c = np.maximum(1, np.floor(p / p.sum() * (TOP - 2 * M - 1))).astype(int); c[M] += TOP - c.sum(); return M, np.concatenate([[0], np.cumsum(c)])
LAWS = [law(w) for w in range(WIDE)]; COST = np.full((WIDE, FAR), 1e6)  # bits of a number by its size, under every width
for w, (M, c) in enumerate(LAWS): COST[w, :M + 1] = np.log2(TOP / np.diff(c))[M:]
def widths(z, axes):
    """The width of every number, and its parts."""
    z = np.minimum(abs(z), FAR - 1); bits = COST[:, z]; at = np.indices(z.shape, sparse=True); line = lambda a: tuple(-1 if b == a else 1 for b in range(z.ndim)); fit = lambda w: np.clip(w, 0, WIDE - 1); shifts = np.arange(-31, 32).reshape(-1, *(1,) * z.ndim); base = int(bits.sum(tuple(range(1, z.ndim + 1))).argmin()); parts = {a: 0 * at[a] for a in axes}
    for _ in range(3 if len(axes) > 1 else len(axes)):
        for a in axes: others = base + sum(p for b, p in parts.items() if b != a); parts[a] = shifts.ravel()[bits[(fit(others + shifts), *at)].sum(tuple(b + 1 for b in range(z.ndim) if b != a)).argmin(0)].reshape(line(a))
    return np.broadcast_to(fit(base + sum(parts.values())), z.shape), base, [p.ravel() for p in parts.values()]
def items(z, axes): w, base, parts = widths(z, axes); return [(None, base, WIDE), *(x for p in parts for x in items(p, ())), (w, z)]
def bits(z, axes): return sum(np.log2(i[2]) if i[0] is None else COST[i[0], np.minimum(abs(i[1]), FAR - 1)].sum() for i in items(z, axes))
def near(x, axes, worth=.12):
    """Whole numbers near x, a cheaper one where it is nearly as near."""
    z = np.rint(x).astype(int)
    for _ in range(2): w = widths(z, axes)[0]; low = np.trunc(x); z = np.stack([0 * low, low, low + np.sign(x)]).astype(int); z = np.take_along_axis(z, ((x - z) ** 2 + worth * COST[w, np.minimum(abs(z), FAR - 1)]).argmin(0)[None], 0)[0]
    return z
def encode(parts):
    """parts: arrays with the axes along which widths vary, or (None, number, limit)."""
    low, size, n = 0, 1 << 48, 0
    for i in (x for p in parts for x in ([p] if p[0] is None else items(*p))):
        for a, b, total in ([(int(i[1]), int(i[1]) + 1, i[2])] if i[0] is None else [(int(LAWS[w][1][x + LAWS[w][0]]), int(LAWS[w][1][x + LAWS[w][0] + 1]), TOP) for w, x in zip(i[0].flat, i[1].flat)]):
            r = size // total; low, size = low + a * r, (b - a) * r
            while size < 1 << 32: low, size, n = low << 8, size << 8, n + 1
    cut = size.bit_length() - 1; return ((low + size - 1 >> cut) << cut).to_bytes(6 + n, "big").rstrip(b"\0")
class Reader:
    def __init__(s, data): s.data, s.at, s.code, s.size = data + bytes(8), 6, int.from_bytes((data + bytes(8))[:6], "big"), 1 << 48
    def take(s, cum, total):
        r = s.size // total; i = int(np.searchsorted(cum, min(s.code // r, total - 1), side="right")) - 1; s.code -= int(cum[i]) * r; s.size = int(cum[i + 1] - cum[i]) * r
        while s.size < 1 << 32: s.code = s.code << 8 | (s.data[s.at] if s.at < len(s.data) else 0); s.size <<= 8; s.at += 1
        return i
    def number(s, limit): return s.take(np.arange(limit + 1), limit)
    def array(s, shape, axes=()): w = s.number(WIDE) + sum(s.array(shape[a]).reshape([-1 if b == a else 1 for b in range(len(shape))]) for a in axes); shape = np.atleast_1d(shape); return np.array([s.take(LAWS[w][1], TOP) - LAWS[w][0] for w in np.broadcast_to(np.clip(w, 0, WIDE - 1), shape).flat]).reshape(shape)
if __name__ == "__main__":  # what goes in comes out
    R = np.random.default_rng(0); z = (R.laplace(size=(5, 7, 3)) * 9 * R.random((5, 1, 1)) * R.random((1, 7, 1))).round().astype(int); q = R.integers(-4, 5, 6); data = encode([(z, (0, 1, 2)), (None, 5, 9), (q, ())]); r = Reader(data); print("same:", (r.array(z.shape, (0, 1, 2)) == z).all(), r.number(9) == 5, (r.array(6) == q).all(), "| bytes", len(data), "counted", round((bits(z, (0, 1, 2)) + np.log2(9) + bits(q, ())) / 8, 1))
