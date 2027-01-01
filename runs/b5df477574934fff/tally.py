"""Counts the multiply-adds of what runs, both sides of every derivative included.

The kernels count themselves while they run (az/reading.py, WORK), and the fit of a note adds what it takes. Torch's operations are added by its own counters, every product, quotient, power or root of single
numbers as one, every exponential, logarithm or normal integral as ten. Tables are the same for all networks and not counted, so a first call builds them.
usage: tally.py NAME...   Recounts product by product. Lines of the GPU kernel in plain Python, and the C++ fit in a build whose numbers count their own products."""
import ctypes, math, os, subprocess, sys, tempfile
import numpy as np, torch as th
from scipy.special import ndtr
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode
ONE, TEN, PASS = {"mul", "mul_", "div", "div_", "pow", "square", "sqrt", "rsqrt", "reciprocal", "addcmul", "addcdiv"}, {"exp", "log", "log2", "log1p", "special_ndtr", "special_ndtri", "erf"}, 2880
class Single(TorchDispatchMode):
    n = 0
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out, name = func(*args, **(kwargs or {})), func.__name__.split(".")[0]; self.n += out.numel() * ((name in ONE) + 10 * (name in TEN)) if name in ONE | TEN else 0; return out
def counted(f, *a):
    """What f gives, and its work in forward passes of the network."""
    from az import reading as R
    before = R.WORK.item()
    with FlopCounterMode(display=False) as c, Single() as s: out = f(*a)
    return out, (R.WORK.item() - before + c.get_total_flops() / 2 + s.n) / PASS

class Count:
    n = 0
    def mul(c, a, b): r = np.multiply(a, b); c.n += r.size; return r
    def div(c, a, b): r = np.divide(a, b); c.n += r.size; return r
    def dot(c, A, x): c.n += A.size; return A @ x  # a matrix on a vector
    def ten(c, f, x): c.n += 10; return f(x)
def line(net, L, place, right, step=None):
    """One line of az/reading.cu in double precision. Its products, its part of the error and with a step its slopes."""
    c = Count(); net = net.astype(float); a, M, O = net[:16], net[16:272].reshape(16, 16), net[272:].reshape(10, 16); x, reach, mass, weight = L[:10].astype(float), L[10:12].astype(float), float(L[12]), float(L[13]); B, G = place, np.zeros(432); z0, v0 = np.zeros((10, 16)), np.zeros((10, 16))
    for t in range(10): z0[t] = c.mul(a, x[t]) + (c.dot(M, np.maximum(z0[t - 1], 0)) if t else 0)
    on0 = z0 > 0; s0 = c.dot(O, z0[9] * on0[9]); v0[B] = a
    def lean(t, v, on):
        for t in range(t, 9): v[t + 1] = c.dot(M, v[t] * on[t])
        return c.dot(O, v[9] * on[9])
    e0 = lean(B, v0, on0); good = 0.0
    if step: q = c.mul(s0, s0).sum(); m = s0.sum(); wide = c.mul(step, math.sqrt(max(q - c.mul(c.mul(.1, m), m), 0))) + 1e-9; c.n += 1  # the root
    for side in (0, 1):
        r, end, sg = right[side], reach[side], 1 if side else -1; z, v, s, e, on, at, op = z0.copy(), sg * v0, s0.copy(), sg * e0, on0.copy(), 0.0, None; spot = lambda u: x[B] + sg * u
        def close(u):
            nonlocal good, op
            if op is not None: good += abs(c.ten(ndtr, spot(u)) - c.ten(ndtr, spot(op)))
            op = None
        def turn(x0, x1, k):
            m, g = s[r] - s[k], e[r] - e[k]
            if g != 0: i = c.div(1, g); p, q = c.mul(-wide - m, i), c.mul(wide - m, i); x0, x1 = max(x0, min(p, q)), min(x1, max(p, q))
            elif abs(m) >= wide: return
            if x1 <= x0: return
            half, mid = c.mul(.5, x1 - x0), c.mul(.5, x1 + x0); f = c.mul(c.div(c.mul(weight, half), wide), .0207796); A = D = 0.0
            for j in (-1, 0, 1):
                u = mid + (c.mul(c.mul(j, .7745967), half)); t = c.div(m + c.mul(g, u), wide); tt = c.mul(t, t); d = spot(at + u); w = c.mul(c.mul(3 + c.mul(tt, c.mul(7, tt) - 10), 5. if j else 8.), c.ten(math.exp, c.mul(c.mul(-.5, d), d))); A += w; D += c.mul(w, u)
            A, D = c.mul(A, f), c.mul(D, f); h = (c.mul(A, z[9]) + c.mul(D, v[9])) * on[9]; l = (O[r] - O[k]) * on[9]; G[272 + 16 * r:288 + 16 * r] += h; G[272 + 16 * k:288 + 16 * k] -= h
            for t in range(9, -1, -1):
                y = c.mul(A, spot(at) if t == B else x[t]) + (sg * D if t == B else 0); G[:16] += c.mul(l, y)
                if t == 0: break
                moves = t > B; m_ = (on if moves else on0)[t - 1]; h = ((c.mul(A, z[t - 1]) + c.mul(D, v[t - 1])) if moves else c.mul(A, z0[t - 1])) * m_; G[16:272] += c.mul(np.repeat(l, 16), np.tile(h, 16)); l = c.dot(M.T, l) * m_
        while True:
            d, flip = end - at, None
            for t in range(B, 10):
                for i in range(16):
                    if (v[t, i] < 0) if on[t, i] else (v[t, i] > 0):
                        u = max(c.div(-z[t, i], v[t, i]), 0)
                        if u < d: d, flip = u, (t, i)
            lo, hi, lost, near, every = 0.0, d, False, True, True
            for k in range(10):
                if k == r: continue
                m, g = s[r] - s[k], e[r] - e[k]; m1 = m + c.mul(g, d)
                if m <= 0 and m1 <= 0: lost |= m < 0 or m1 < 0 or k < r
                elif m < 0 or m1 < 0:
                    u = c.div(-m, g)
                    if g > 0: lo = max(lo, u)
                    else: hi = min(hi, u)
                if step: near &= not (m < -wide and m1 < -wide); every &= m > wide and m1 > wide
            if lost or hi <= lo: close(at)
            else:
                if lo > 0: close(at); op = at + lo
                elif op is None: op = at
                if hi < d: close(at + hi)
            if step and near and not every:
                k = max((j for j in range(10) if j != r), key=lambda j: (s[j], e[j])); u = 0.0
                while True:
                    after, j1 = d, None
                    for j in range(10):
                        if j != r and e[j] > e[k]:
                            w = c.div(s[k] - s[j], e[j] - e[k])
                            if u < w < after: after, j1 = w, j
                    turn(u, after, k)
                    if j1 is None: break
                    u, k = after, j1
            if flip is None: close(end); break
            at += d; z[B:] += c.mul(d, v[B:]); s += c.mul(d, e); z[flip] = 0; on[flip] ^= True; e = lean(flip[0], v, on)
    return c.n + 1, weight * (mass - good), G

NUMBER = """#include <cmath>
#include <type_traits>
#include <cstddef>
static long long ops=0;
struct Num{ double x; Num()=default; template<class T,class=std::enable_if_t<std::is_arithmetic_v<T>>> Num(T t):x(t){} explicit operator int() const{ return (int)x; } };
static inline Num operator*(Num a,Num b){ ++ops; return Num(a.x*b.x); } static inline Num operator/(Num a,Num b){ ++ops; return Num(a.x/b.x); } static inline Num operator+(Num a,Num b){ return Num(a.x+b.x); } static inline Num operator-(Num a,Num b){ return Num(a.x-b.x); } static inline Num operator-(Num a){ return Num(-a.x); }
static inline Num&operator+=(Num&a,Num b){ a.x+=b.x; return a; } static inline Num&operator-=(Num&a,Num b){ a.x-=b.x; return a; } static inline Num&operator*=(Num&a,Num b){ ++ops; a.x*=b.x; return a; } static inline Num&operator/=(Num&a,Num b){ ++ops; a.x/=b.x; return a; } static inline bool operator<(Num a,Num b){ return a.x<b.x; } static inline bool operator>(Num a,Num b){ return a.x>b.x; }
struct V{ Num x[8]; }; static inline V operator-(Num a,V){ V r; for(Num&y:r.x) y=a; return r; } static inline V operator*(V a,const V&b){ for(int i=0;i<8;++i) a.x[i]=a.x[i]*b.x[i]; return a; } static inline V&operator+=(V&a,const V&b){ for(int i=0;i<8;++i) a.x[i]+=b.x[i]; return a; }
namespace std{ static inline Num sqrt(Num a){ ++ops; return Num(std::sqrt(a.x)); } static inline Num nearbyint(Num a){ return Num(std::nearbyint(a.x)); } static inline Num trunc(Num a){ return Num(std::trunc(a.x)); } }
extern "C" long long counted(){ return ops; }
"""
def fit(W):
    """What the fit says its normal equations take on copies of W, what numbers that count themselves say, and how far the two results are apart."""
    from az import note, reading as R
    text = open(note.__file__.replace(".py", ".cpp")).read(); cut = "typedef double V __attribute__((vector_size(64)));"; assert cut in text
    includes = "".join(l + "\n" for l in text.split("\n") if l.startswith("#include")); body = "\n".join(l for l in text.replace(cut, "").split("\n") if not l.startswith("#include") and not l.strip().startswith("#pragma")); import re
    with tempfile.TemporaryDirectory() as tmp:
        open(f"{tmp}/c.cpp", "w").write(includes + NUMBER + re.sub(r"\bdouble\b", "Num", body)); subprocess.run(["g++", "-std=c++17", "-O2", "-w", "-Wno-return-type-c-linkage", "-fPIC", "-shared", f"{tmp}/c.cpp", "-o", f"{tmp}/c.so"], check=True); lib = ctypes.CDLL(f"{tmp}/c.so")
    seen, real = [], note.normal
    def spy(z, data, H): seen.append((z.copy(), [x.copy() for x in data])) if not seen or len(data[0]) > len(seen[-1][1][0]) else None; return real(z, data, H)  # the last kept is the first on all copies
    note.normal = spy; note.write(W); note.normal = real; z, data = seen[-1]; n, H, K, d = len(data[0]), np.empty((len(z),) * 2), np.empty((len(z),) * 2), np.empty(len(z)); before = R.WORK.item(); miss, slope = real(z, data, H); said = R.WORK.item() - before
    lib.counted.restype = ctypes.c_longlong; p = lambda x: x.ctypes.data_as(ctypes.c_void_p); lib.note_normal(note.FOLDS, note.DIRECTIONS, data[1].shape[1], n, p(z), *map(p, data), p(d), p(K)); return said, lib.counted(), abs(H - K).max() / abs(H).max(), abs(d - slope).max() / abs(slope).max()

if __name__ == "__main__":
    sys.path.insert(0, "."); from az import model, reading as R; th.set_grad_enabled(False); lines = R.ties(2**13, 32)[0]
    for name in sys.argv[1:]:
        net = np.concatenate([p.ravel() for p in model.load(name)]).astype(np.float32); W = th.as_tensor(net, device="cuda")[None]; pick = np.sort(np.random.default_rng(0).choice(len(lines), 60, False))
        for what, slopes in (("a reading", False), ("with slopes", True)):
            rows = []
            for i in pick:
                (v, g), work = R.counted(R.follow, W, lines[i].view(1, 1, 16).contiguous(), None, slopes); I = lines[i].view(th.int32).tolist(); n, wrong, G = line(net, lines[i].cpu().numpy(), I[14], (I[15] & 255, I[15] >> 8 & 255), R.STEP if slopes else None); rows.append((round(work * PASS), n, abs(1 - v.item() - wrong), abs(g[0].cpu().numpy() - G).max() / max(abs(G).max(), 1e-12) if slopes else 0))
            o = np.array(rows); print(f"{name}, {what}: on 60 lines the kernel counts {o[:, 0].sum():.0f}, plain Python {o[:, 1].sum():.0f}, lines that differ {(o[:, 0] != o[:, 1]).sum()}. Largest gap of a line's error {o[:, 2].max():.1e}" + (f", of its slopes {o[:, 3].max():.1e}" if slopes else ""), flush=True)
        said, real, H, d = fit(W[0]); print(f"{name}, an evaluation of the fit: the note counts {said}, numbers that count themselves {real}, {said / real - 1:+.3%}. Gap of the matrix {H:.0e}, of the gradient {d:.0e}", flush=True)
