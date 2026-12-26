"""Random schedules: accuracy at the end of each. Budgets run one after another, every schedule on the same starts."""
import sys, time
import numpy as np, cupy as cp
import az.herd as H
import law
G = globals().get
N, M, FIRST = G("N", 32), G("M", 100), G("FIRST", 6420000); BUDGETS = G("BUDGETS", (2048, 4096, 8192, 16384, 32768)); T0 = time.time(); seeds = FIRST + np.arange(N); W = H.birth(seeds); A = np.zeros((M, N))
for b, x in enumerate(BUDGETS):
    ks = [k for k in range(M) if k % len(BUDGETS) == b]; n = len(ks); own = np.tile(seeds, n)
    A[ks] = H.live(np.tile(H.fresh(W), (n, 1, 1)), own, end=x, checks=[x], recipes=[H.recipe(law.schedule(k, BUDGETS)[1]) for k in ks], group=np.repeat(np.arange(n), N), panel=own, n=32768, chunk=256)[0]["acc"][:, 0].reshape(n, N)
    print(f"{x:6,} updates: {n} schedules done   {time.time() - T0:.0f}s", flush=True)
np.savez(OUT + "/lawtest.npz", acc=A, seeds=seeds, budgets=BUDGETS)
