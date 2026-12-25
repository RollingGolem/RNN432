"""usage: finish.py OUT   Grow the pushed networks of the registered test on the GPU."""
import sys
import numpy as np
import az.herd as H
D = sys.argv[1]; ids = np.arange(5851000, 5851048)
Z = [np.load(f"{D}/found-{b}.npz") for b in ids]; W, R = [z["W"] for z in Z], [z["R"] for z in Z]
A = np.stack([np.concatenate([w[None], z["s"][1:], w[None]]) for ws, z in zip(W, Z) for w in ws]).astype("f")
o, kept, _ = H.live(A, np.repeat(ids, 7), begin=4096, checks=range(4608, 16385, 512), keep=(6144, 8192)); a = o["acc"].reshape(48, 7, -1)
for i, b in enumerate(ids):
    k = slice(7 * i, 7 * i + 7); np.savez(f"{D}/push-{b}.npz", acc=a[i], R=R[i], W0=W[i], W1=kept[6144][k, 0], W2=kept[8192][k, 0])
