"""usage: calc.py PANEL.npz OUT.npz PART   Accuracy from the weights alone. PART: small (two and three leaders, and ordinary deduction, everywhere),
four:FROM:TO (four leaders on finished networks), rescue (four on the weakest third, cooled and heated), noise (four on noisy copies)."""
import sys, time, importlib.util
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
sys.path[:0] = [".", "runs/7e5263014253c0c0"]
def ordinary(F):  # covariance propagation by places of the running maximum and runner-up, parked/research/angles/adf.md
    s = importlib.util.spec_from_file_location("adf", "parked/az/estimators/adf.py"); adf = importlib.util.module_from_spec(s); s.loader.exec_module(adf); W = namedtuple("W", "Wi Wh Wo")
    return [adf.estimate(W(f[:16], f[16:272].reshape(16, 16), f[272:].reshape(10, 16)))[0] for f in np.asarray(F, float)]
def weak(z): return np.argsort(z["now"])[: len(z["now"]) // 3]
if __name__ == "__main__":
    z = np.load(sys.argv[1]); part, *at = sys.argv[3].split(":"); t = time.time(); o = {}
    import leaders as L
    f = lambda W, K: np.concatenate([L.accuracy(W[i:i + {2: 24, 3: 12, 4: 4}[K]], K=K, cells=True) for i in range(0, len(W), {2: 24, 3: 12, 4: 4}[K])]).reshape(len(W), 100)
    if part == "small":
        flat = z["W"].reshape(-1, 432); sets = {"ages": flat, "heat": z["hW"][:, weak(z)].reshape(-1, 432), "noise": z["noisy"]}
        with ProcessPoolExecutor(20, mp_context=mp.get_context("spawn")) as ex: jobs = {k: [ex.submit(ordinary, v[i:i + 16]) for i in range(0, len(v), 16)] for k, v in sets.items()}; o = {f"{k}{K}": f(v, K) for k, v in sets.items() for K in (2, 3)} | {k + "0": np.concatenate([j.result() for j in js]) for k, js in jobs.items()}
    if part == "four": o["finished4"] = f(z["W"][int(at[0]):int(at[1]), -1], 4)
    if part == "rescue": o["heat4"] = f(z["hW"][:, weak(z)].reshape(-1, 432), 4)
    if part == "noise": o["noise4"] = f(z["noisy"], 4)
    np.savez(sys.argv[2], **o); print(sys.argv[3], f"{time.time() - t:.0f}s", flush=True)
