"""Reading against running: how cheap can a simulation from 8,192 be and still know a network's accuracy at 65,536?"""
import sys, time
import numpy as np
import az.herd as H
N = globals().get("N", 256); FIRST = 5945000; T0 = time.time(); seeds = FIRST + np.arange(N); END = globals().get("END", 65536); FIN = [END - 2048, END - 1024, END]
o, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=END, checks=FIN, keep=(4096, 8192), average=True, n=16384, chunk=256); D = o["avg_acc"].mean(1); out = {"D": D}
print(f"{N} lives, destiny {D.mean():.3f} sd {D.std():.4f}   {time.time() - T0:.0f}s", flush=True)
for age in (8192, 4096):
    for rows in (32, 64, 128, 256, 512, 1024):
        q = H.live(kept[age], seeds + 10**6, begin=age, end=END, checks=[16384, 32768, *FIN], rows=rows, average=True, n=16384, chunk=256, panel=seeds)[0]; V = q["avg_acc"]; L = V[:, -3:].mean(1); out[f"{age}-{rows}"] = V; r = lambda a: np.corrcoef(a, D)[0, 1]
        print(f"  from {age} on other data, {rows:4d} rows per update: r with destiny {r(L):+.2f} (R2 {r(L) ** 2:.2f}) for {rows / 1024 * (END - age) / END:6.1%} of a life. stopped at 32,768: {r(V[:, 1]):+.2f} for {rows / 1024 * (32768 - age) / END:5.1%}, at 16,384: {r(V[:, 0]):+.2f}. its own mean {L.mean():.3f}   {time.time() - T0:.0f}s", flush=True)
    np.savez(OUT + "/cheap2.npz", seeds=seeds, **out)
print(f"total {time.time() - T0:.0f}s")
