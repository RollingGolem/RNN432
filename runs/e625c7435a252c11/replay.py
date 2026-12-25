"""Replay the 192 lives of the destiny clock to recover their weights while their future was being sealed."""
import sys, time
import numpy as np
import az.herd as H
T0 = time.time(); seeds = 5960000 + np.arange(192); AGES = (0, 1024, 2048, 4096, 8192, 16384, 32768)
o, kept, _ = H.live(H.fresh(H.birth(seeds)), seeds, end=32768, checks=[4096, 8192, 16384, 32768], keep=AGES, last=True, chunk=256)
z = np.load(OUT + "/destiny.npz"); i = list(z["at"]).index(16384)
print("replay equals the first run at 16,384:", bool(np.allclose(o["acc"][:, 2], z["acc"][0, :, i], atol=1e-7)))
np.savez(OUT + "/replay.npz", ages=AGES, S=np.stack([kept[a][:, :3] for a in AGES], 1), acc=o["acc"], last=o["last_acc"])
print(f"total {time.time() - T0:.0f}s")
