"""A range coder for whole numbers, each under a two-sided geometric law with one of WIDE widths. The length of the string is the size of what it holds."""
import numpy as np
TOP, WIDE = 1 << 16, 46
def law(width):
    s = 2 ** (width / 4 - 2); M = min(6000, int(12 * s) + 2); p = np.exp(-abs(np.arange(-M, M + 1)) / s); c = np.maximum(1, np.floor(p / p.sum() * (TOP - 2 * M - 1))).astype(int); c[M] += TOP - c.sum(); return M, np.concatenate([[0], np.cumsum(c)])
LAWS = [law(w) for w in range(WIDE)]; BITS = [np.log2(TOP / np.diff(c)) for _, c in LAWS]
def price(v, w): M = LAWS[w][0]; return BITS[w][v + M].sum() if abs(v).max() <= M else 1e6
def best(v): return min(range(WIDE), key=lambda w: price(v, w))
def encode(items):
    """items: (width, whole numbers) or (None, number, limit)."""
    low, size, n = 0, 1 << 48, 0
    for w, v, *limit in items:
        for a, b, total in ([(int(v), int(v) + 1, limit[0])] if w is None else [(int(LAWS[w][1][x + LAWS[w][0]]), int(LAWS[w][1][x + LAWS[w][0] + 1]), TOP) for x in np.ravel(v)]):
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
    def numbers(s, n, w): return np.array([s.take(LAWS[w][1], TOP) - LAWS[w][0] for _ in range(n)])
