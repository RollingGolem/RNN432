"""usage: after.py OUT   Two looks after the score. Older calculations on the same fresh networks, and the truth of score.py against the repo's own forward pass on other inputs."""
import importlib.util, sys
import numpy as np, torch as th, calc, score
from az import model
o = sys.argv[1]; panel, true, note = np.load(f"{o}/panel.npz"), np.load(f"{o}/parts.npz")["true"][1:], np.load(f"{o}/note2.npz"); W = panel["W"][:24, -1]; s = importlib.util.spec_from_file_location("old", "runs/7e5263014253c0c0/calc.py"); old = importlib.util.module_from_spec(s); s.loader.exec_module(old); pick = np.random.default_rng(0).integers(0, 24, (4000, 24))
for name, v in (("covariance propagation", np.array(old.ordinary(W))), ("four leaders of blind-spot", np.concatenate([calc.L.accuracy(W[i:i + 4], K=4) for i in range(0, 24, 4)]))): b = [np.corrcoef(v[k], true[k])[0, 1] for k in pick]; print(f"{name}: level {v.mean():.3f} for {true.mean():.3f}, r {np.corrcoef(v, true)[0, 1]:+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}], rms error {np.sqrt(((v - true)**2).mean()):.3f}")
gap = []
for row, name in ((0, "example"), (4, "3"), (16, "15")):
    d = th.randn(1024, 432, generator=th.Generator(device=calc.D).manual_seed(10**6 + (int(name) if name.isdigit() else 999)), device=calc.D)[:4] * .002; F = (score.network(panel, name) + d).cpu().numpy().astype(float); gap += list(model.accuracy([model.W(f[:16], f[16:272].reshape(16, 16), f[272:].reshape(10, 16)) for f in F], 2**21, seed=1, chunk=2**19) - note["answers"][row, 1, :4])
print(f"truth of 12 noisy copies, repo's forward pass on 2,097,152 other inputs minus score.py: largest difference {max(map(abs, gap)):.4f}, counting noise about .0004")
