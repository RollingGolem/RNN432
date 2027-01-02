"""usage: arms.py PANEL OUT.npz ARM NETWORK...   One arm of the test for each network, a row of the panel or one of ARC's names (PANEL -). Copies, edits and truth are those of runs/b5df477574934fff/compare.py,
passes are counted by tally.py next to it, every torch product and the kernels' own.
truth    accuracy of the network on 2^32 inputs and of its changed copies, whose change is counted on 2^24 inputs that all share with the network
note     the note fitted to copies (az/note.py): answers for no change and for the copies, bytes, passes to write and to answer
advice   the same for the deduced advice (az/advice.py)
budget   estimates of the first EACH copies of every noise level for about BUDGETS passes, and the passes of one of them alone, the network's own cells included
reading  errors by cells alone (az/deduce.py): CELLS cells with SALTS salts, halved as the library does, then the cells behind the level of the advice
orders   the earlier calculation without inputs (runs/49bd54fe54eb23f4/orders.py)
corners  DIAGNOSIS, no part of a method. Cells collapsed to fewer corners: two corners become one at a random point between them, which leaves the law of inputs as it is, until one is left, a plain input. Variance of a cell
         over p (1 - p), for every depth and number of corners, and passes, for fewer corners that share of what the kernel takes for nine"""
import sys, time
import numpy as np, torch as th
sys.path[:0] = [".", "runs/b5df477574934fff"]
import compare as C; from tally import counted
D, BUDGETS, EACH, CELLS, SALTS, DEPTHS, CORNERS = "cuda", (1e4, 1e5, 1e6), 64, [2**k for k in (9, 11, 13, 15, 17, 19)], (16, 16, 8, 8, 4, 4), (0, 12, 30), (9, 5, 3, 2, 1)
truth = C.truth
def told(lib, W, d, cost):
    data, work = counted(lib.write, W); return dict(p=lib.read(data, W, th.cat([0 * W[None], d])).cpu().numpy(), bytes=len(data), cost=cost(data), work=work, data=np.frombuffer(data.ljust(1728, b"\0"), np.uint8))
def note(W, seed): from az import note as N; return told(N, W, C.copies(W, seed), N.cost)
def advice(W, seed): from az import advice as V, note as N; return told(V, W, C.copies(W, seed), lambda data: N.cost(data[1:]))
def budget(W, seed):
    from az import advice as V
    d = C.copies(W, seed)[:4 * 512].view(4, 512, 432)[:, :EACH].flatten(0, 1); data = V.write(W); return dict(p=[V.estimate(W, data, d, b).cpu().numpy() for b in BUDGETS], work=[counted(V.estimate, W, data, d[:1], b)[1] for b in BUDGETS])
def reading(W, seed):
    from az import advice as V, deduce as Q
    plan = [(n, Q.halvings(n), s) for n, k in zip(CELLS, SALTS) for s in range(1, k + 1)] + [(V.LEVEL, V.HALVED, 0)]; rows = []
    for n, depth, salt in plan: table = Q.cells(n, depth, salt); rows.append([(lambda r: (1 - r[0][0].item(), r[1], r[0][1].item()))(counted(Q.errors, w, table)) for w in W])
    return dict(zip(("p", "work", "open"), np.array(rows).transpose(2, 1, 0)), cells=[x[0] for x in plan], depth=[x[1] for x in plan])
def orders(W, seed): sys.path.insert(0, "runs/49bd54fe54eb23f4"); import orders as O; v, work = counted(O.reading, W); return dict(p=v, work=work)
def corners(W, seed):
    from az import deduce as Q
    n, g, p, work = 2**15, th.Generator(device=D).manual_seed(0), [], []
    for depth in DEPTHS:
        table = Q.cells(n, depth, 77); share = table[:, 91] * n
        for left in CORNERS:
            V, many, owner, row = table[:, :90].reshape(n, 9, 10).clone(), th.ones(n, 9, device=D), th.arange(9, device=D).repeat(n, 1), th.arange(n, device=D)
            for _ in range(9 - left):
                gone = many == 0; far = (V[:, :, None] - V[:, None]).square().sum(3).masked_fill(gone[:, :, None] | gone[:, None], -1).flatten(1).argmax(1); a, b = far // 9, far % 9; x, y = (th._standard_gamma(many[row, k], generator=g) for k in (a, b)); f = (x / (x + y))[:, None]
                V[row, a] = f * V[row, a] + (1 - f) * V[row, b]; many[row, a] += many[row, b]; many[row, b] = 0; owner = th.where(owner == b[:, None], a[:, None], owner)
            less = table.clone(); less[:, :90] = V.gather(1, owner[:, :, None].expand(-1, -1, 10)).flatten(1); less[:, 91] = share; (blocks, passes) = counted(lambda: th.stack([Q.errors(W, x.contiguous())[0] / 64 for x in less.split(64)]))
            p.append((blocks.var(0) * 64 / blocks.mean(0) / (1 - blocks.mean(0))).cpu().numpy()); work.append([passes / n / len(W) * left / 9] * len(W))
    return dict(p=np.array(p).T, work=np.array(work).T)
if __name__ == "__main__":
    panel, arm = None if sys.argv[1] == "-" else np.load(sys.argv[1]), sys.argv[3]; base = 31 * 10**7 + 100 * (0 if panel is None else int(panel["seeds"][0])); th.set_grad_enabled(False); names = sys.argv[4:]
    nets, seeds = [C.network(panel, x) for x in names], [base + 100 * (int(x) if x.isdigit() else 900 + sum(map(ord, x))) for x in names]; t = time.time(); f = globals()[arm]
    if arm in ("reading", "corners"): out = f(th.stack(nets), 0)
    else:
        rows = []
        for x, W, seed in zip(names, nets, seeds): rows.append(f(W, seed)); print(arm, x, {k: (float("%.6g" % v) if np.ndim(v) == 0 else np.shape(v)) for k, v in rows[-1].items()}, f"{time.time() - t:.1f}s", flush=True)
        out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez(sys.argv[2], names=names, **out); print(arm, len(names), "networks", f"{time.time() - t:.1f}s", flush=True)
