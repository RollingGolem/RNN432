"""Counts the multiply-adds of what runs, both sides of every derivative included. Products of matrices by torch's own counter, every product, quotient, power or root of single numbers as one, every exponential, logarithm or normal integral as ten,
solving n equations as n^3 / 3 + n^2 a right side, an inverse as n^3, singular values of m x n as 10 m n^2 for n <= m, eigenvectors as 10 n^3."""
import math
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode
ONE, TEN = {"mul", "mul_", "div", "div_", "pow", "square", "sqrt", "rsqrt", "reciprocal", "addcmul", "addcdiv"}, {"exp", "log", "log2", "special_ndtr", "special_erf", "erf", "atan", "tanh"}; PASS = 2880
def solved(name, x, y=None):
    """Work of one small linear system."""
    *b, m, n = x.shape; return math.prod(b) * (n**3 / 3 + y.numel() / math.prod(b) * n if "solve" in name else n**3 if "inv" in name else 10 * max(m, n) * min(m, n) ** 2)
class Single(TorchDispatchMode):
    n = 0
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {})); name = func.__name__.split(".")[0]
        if name in ONE: self.n += out.numel()
        elif name in TEN: self.n += 10 * out.numel()
        elif name in ("std", "var"): self.n += args[0].numel()
        elif name in ("_linalg_solve_ex", "linalg_inv_ex", "_linalg_svd", "_linalg_eigh"): self.n += solved(name, *(a for a in args[:2] if hasattr(a, "shape")))
        return out
def counted(f, *a):
    """What f gives, and its work in forward passes of the network."""
    with FlopCounterMode(display=False) as c, Single() as s: out = f(*a)
    return out, (c.get_total_flops() / 2 + s.n) / PASS
