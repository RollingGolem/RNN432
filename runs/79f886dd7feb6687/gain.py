"""usage: gain.py OUT SCRIPTS   The fourteenth prediction, from the files of the test: a gain of the recurrent matrix, new note over the note of own-bends."""
import sys; import numpy as np
sys.path.insert(0, sys.argv[2]); from compare import EDITS
s = slice(4096 + 128 * EDITS.index("gain"), 4096 + 128 * (EDITS.index("gain") + 1)); r, e = [], []
for p in ("fresh", "long"):
    T, N, O = (np.load(f"{sys.argv[1]}/{a}_{p}.npz") for a in ("truth", "new", "old")); n, q = (x["p"][:, 1:][:, s] - T["y"][:, s] for x in (N, O)); r.append((n**2).mean(1) / (q**2).mean(1)); e.append(np.sqrt([(n**2).mean(1), (q**2).mean(1)]))
r, e = np.concatenate(r), np.concatenate(e, 1); ok = np.median(r) <= .1 and (r < 1).sum() >= 32
print(f"{'HELD  ' if ok else 'FAILED'} 14. A gain of the recurrent matrix, read at the network itself\n         squared error over that of the note of own-bends {np.median(r):.4f} in the median of the 34, at most {r.max():.2f}, lower on {(r < 1).sum()}. rms error in the median {np.median(e[0]):.5f}, that note {np.median(e[1]):.5f}. predicted at most .1, and lower on 32")
