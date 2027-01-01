"""Compile a local C++ kernel once per source text, flags and machine, outside the checkout, and load it."""
import ctypes
import hashlib
import os
import platform
import re
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

F32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
INT = ctypes.c_int
UINT = ctypes.c_uint
BUILT = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))/"rnn432"


def _text(path):
    """A source with every local file it includes."""
    text = path.read_text()
    return text + "".join(_text(path.parent/name) for name in re.findall(r'^\s*#include "(.+)"', text, re.M))


@cache
def kernel(source, symbol, arguments, *flags, result=None):
    source, command = Path(source).with_suffix(".cpp"), ["g++", "-std=c++17", "-O3", *flags, "-fPIC", "-shared"]
    lib = BUILT/f"{hashlib.sha256('|'.join([_text(source), *command, platform.node()]).encode()).hexdigest()[:24]}.so"
    if not lib.exists():
        BUILT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILT) as tmp:  # moved into place whole, so that processes may race
            subprocess.run([*command, source, "-o", f"{tmp}/kernel.so"], check=True)
            os.replace(f"{tmp}/kernel.so", lib)
    fn = getattr(ctypes.CDLL(str(lib)), symbol)
    fn.argtypes = arguments
    fn.restype = result
    return fn
