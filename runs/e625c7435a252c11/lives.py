"""Lives in bulk with their destiny: weights at four early ages, accuracy near 65,536 updates with raw and averaged weights."""
import sys, time
import numpy as np
import az.herd as H
N = globals().get("N", 4096); FIRST = globals().get("FIRST", 6100000); END = 2**16; T0 = time.time()
seeds = FIRST + np.arange(N); AGES = (2048, 4096, 8192, 16384); FIN = [END - 2048, END - 1024, END]
o, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=END, checks=[2048, 4096, 8192, 16384, 32768, *FIN], keep=AGES, n=8192, average=True, last=True, chunk=256)
np.savez(f"{OUT}/dlives-{FIRST}.npz", seeds=seeds, at=o["at"], ages=AGES, W=np.stack([kept[a][:, 0] for a in AGES], 1), **{k: v for k, v in o.items() if k != "at"})
D = o["avg_acc"][:, -3:].mean(1); r = lambda a: np.corrcoef(a, D)[0, 1]
print(f"{N} lives from {FIRST}. destiny {D.mean():.4f} sd {D.std():.4f}. own accuracy against destiny at " + ", ".join(f"{t}: {r(o['acc'][:, i]):+.2f}" for i, t in enumerate(o["at"][:5])) + f"   total {time.time() - T0:.0f}s")
