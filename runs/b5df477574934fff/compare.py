"""usage: compare.py PANEL OUT.npz ARM NETWORK...   One arm of the test for each network, a row of the panel or one of ARC's names (PANEL -).
truth   accuracy of the network on 2^32 inputs and of all its changed copies, see copies. Their change is counted on 2^24 inputs that all share with the network
new     the note: its answers for these copies and for no change, bytes, passes an answer and passes to write
old     the registered note and the registered reading, run with the library of that study on the path
clean   readings with LINES lines and four salts, and their passes. The registered reading is the default, 2^20 lines and salt 0
bends   readings that follow at most CAPS bends a side, readings that leave out the bends that tell least, and how many bends a line they follow
refine  the best earlier estimator of this repo, az/estimators/refine.py, for the work of a reading, with four layouts of its points
single  readings of 64 noisy copies run one by one, sd .002 on all weights, and their accuracy on 2^30 inputs"""
import sys, time
import numpy as np, torch as th
D = "cuda"; NOISE = .0005, .001, .002, .004; LINES = [2**k for k in (16, 18, 20, 22)]; CAPS = 1, 2, 4, 8; SKIP = 0, .005, .01, .02, .05, .1, .2, .4, .8
EDITS = "rank one", "one unit's inputs", "one unit's outputs", "answers only", "a twentieth of the weights", "rounding", "gain", "input weights, noise", "one input weight", "input weights, gain"
def network(panel, name):
    from az import model
    return th.as_tensor(panel["W"][int(name), -1] if panel is not None else np.concatenate([p.ravel() for p in model.load(name)]), device=D).float()
def copies(W, seed, each=512, few=128):
    """Changes of the weights, (4 x each with noise on all, the same without the 16 input weights, 10 edits x few, 432). An edit has the size of noise .001 on the other 416."""
    g = th.Generator(device=D).manual_seed(seed); draw = lambda *n: th.randn(*n, generator=g, device=D); pick = lambda n: th.randint(n, (few,), generator=g, device=D); every = th.cat([s * draw(each, 432) for s in NOISE]); most = every.clone(); most[:, :16] = 0
    rows, E, k = th.arange(few, device=D), th.zeros(len(EDITS), few, 27, 16, device=D), pick(26) + 1; w, step = W.view(27, 16), .001 * 12**.5; off = th.rand(few, 1, 1, generator=g, device=D)
    E[0, :, 1:17] = draw(few, 16, 1) * draw(few, 1, 16); E[1, rows, k] = draw(few, 16); E[2, rows, 1:, pick(16)] = draw(few, 26); E[3, :, 17:] = draw(few, 10, 16); E[4, :, 1:] = draw(few, 26, 16) * (th.rand(few, 26, 16, generator=g, device=D) < .05)
    E[5, :, 1:] = ((w[1:] / step + off).round() - off) * step - w[1:]; E[6, :, 1:17] = draw(few, 1, 1).sign() * w[1:17]; E[7, :, 0] = draw(few, 16); E[8, rows, 0, pick(16)] = draw(few).sign(); E[9, :, 0] = draw(few, 1).sign() * w[0]
    E = E.flatten(2); size = E.norm(dim=2, keepdim=True).clamp(min=1e-9); E = th.where(th.arange(len(EDITS), device=D)[:, None, None] == 5, E, E / size * .001 * 416**.5); return th.cat([every, most, E.flatten(0, 1)])
def truth(W, seed):
    from az import herd
    d = copies(W, seed); clean = np.mean([herd.accuracy(W[None], 2**30, seed + 20 + i)[0] for i in range(4)]); y = np.concatenate([herd.accuracy(th.cat([W[None], W + e]), 2**24, seed + 2 + i) for i, e in enumerate(d.split(1024))]); first = np.arange(0, len(y), 1025); base = np.repeat(y[first], np.diff(np.append(first, len(y))) - 1); return dict(clean=clean, y=np.delete(y, first) - base + clean)
def new(W, seed):
    from az import note; from tally import counted
    data, work = counted(note.write, W); return dict(p=note.read(data, W, th.cat([0 * W[None], copies(W, seed)])).cpu().numpy(), bytes=len(data), cost=note.cost(data), work=work, data=np.frombuffer(data.ljust(1728, b"\0"), np.uint8))
def old(W, seed):
    from az import note, reading
    data, work = reading.counted(note.write, W); value, passes = reading.counted(lambda: reading.reading(W).item()); return dict(p=note.read(data, th.cat([0 * W[None], copies(W, seed)])).cpu().numpy(), bytes=len(data), cost=note.cost(data), work=work, value=value, passes=passes)
def clean(W, seed):
    from az.reading import reading; from tally import counted
    got = [[counted(lambda: reading(W, n, salt).item()) for salt in range(4)] for n in LINES]; return dict(p=[[x[0] for x in r] for r in got], work=[[x[1] for x in r] for r in got])
def variant(cap=None, skip=None):
    """The kernel with bends left out, its work then the number of bends it follows. With a cap the verdict stands from the last bend of a side on. With skip a switch stays as it is when its flip moves no lead
    by more than this share of the length of the scores until the window ends."""
    import cupy as cp; from az import reading as R
    text, flip = open(R.__file__.replace(".py", ".cu")).read(), "z[ft][fi]=0; on[ft]^=1u<<fi; lean(ft,v,on,e);"
    def swap(a, b): nonlocal text; assert text.count(a) == 1, a; text = text.replace(a, b)
    swap("i64 c=0,sum=0;", "i64 c=0,sum=0,kept=0;"); swap("add(c,work)", "add(kept,work)")
    if cap: swap("for(;;){ float d=end-at;", "for(int met=0;;++met){ float d=end-at;"); swap("if(ft<0){ close(end);", f"if(ft<0||met=={cap}){{ close(end);"); swap(flip, "++kept; " + flip)
    else:
        swap("if(SLOPES){ float a=0,b=0; UN for(int k=0;k<10;++k){ a+=s0[k];", "{ float a=0,b=0; UN for(int k=0;k<10;++k){ a+=s0[k];"); swap("u32 on[10]; auto spot", "u32 on[10],still[10]={}; auto spot"); swap("if(on[t]>>i&1?v[t][i]<0:v[t][i]>0)", "if(!(still[t]>>i&1) && (on[t]>>i&1?v[t][i]<0:v[t][i]>0))")
        swap(flip, "float v1[10][16],e1[10],most=0; u32 on1[10]; for(int t=B;t<10;++t){ on1[t]=on[t]; UN for(int i=0;i<16;++i) v1[t][i]=v[t][i]; } on1[ft]^=1u<<fi; lean(ft,v1,on1,e1); UN for(int k=0;k<10;++k) if(k!=r) most=fmaxf(most,fabsf(e1[r]-e1[k]-e[r]+e[k])); if(most*(end-at)<wide) still[ft]|=1u<<fi; else{ ++kept; z[ft][fi]=0; on[ft]=on1[ft]; for(int t=B;t<10;++t) UN for(int i=0;i<16;++i) v[t][i]=v1[t][i]; UN for(int k=0;k<10;++k) e[k]=e1[k]; }")
    f = cp.RawModule(code=text, options=("-std=c++17",), name_expressions=["follow<false>"]).get_function("follow<false>"); lines, pointer = R.ties(R.LINES), lambda t: np.uint64(0 if t is None else t.data_ptr())
    def run(W): wrong, kept = th.zeros(1, dtype=th.int64, device=D), th.zeros(1, dtype=th.int64, device=D); f((R.LINES // 4096, 1), (128,), (*map(pointer, (W, None, lines)), np.int32(R.LINES), np.float32(skip or 0), *map(pointer, (wrong, None, kept)))); return 1 - wrong.item() / 2**52, kept.item() / R.LINES
    return run
KERNELS = []
def bends(W, seed):
    if not KERNELS: KERNELS.extend([variant(cap=k) for k in CAPS] + [variant(skip=t) for t in SKIP])
    got = [f(W) for f in KERNELS]; return dict(p=[g[0] for g in got], kept=[g[1] for g in got])
def refine(W, seed):
    from multiprocessing.pool import ThreadPool; from az.estimators import refine as r
    w = W.double().cpu().numpy(); w = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16); got = ThreadPool(4).map(lambda layout: r.solve(w, 8192 * r.LEVEL, layout), (r.LAYOUT, 1, 2, 3)); return dict(p=[g[0] for g in got], work=[g[1] / 2880 for g in got], dense=[g[2][2] / 2880 for g in got])
def single(W, seed):
    from az import herd; from az.reading import reading; from tally import counted
    X = W + .002 * th.randn(64, 432, generator=th.Generator(device=D).manual_seed(seed + 9), device=D); got = [counted(lambda: reading(x).item()) for x in X]; return dict(p=[g[0] for g in got], work=[g[1] for g in got], y=herd.accuracy(X, 2**30, seed + 10))
if __name__ == "__main__":
    panel, arm, rows = None if sys.argv[1] == "-" else np.load(sys.argv[1]), sys.argv[3], []; base = 19 * 10**7 + 100 * (0 if panel is None else int(panel["seeds"][0])); th.set_grad_enabled(False)
    for name in sys.argv[4:]:
        W = network(panel, name); t = time.time(); rows.append(globals()[arm](W, base + 100 * (int(name) if name.isdigit() else 900 + sum(map(ord, name))))); print(arm, name, {k: (float("%.6g" % x) if np.ndim(x) == 0 else np.shape(x)) for k, x in rows[-1].items()}, f"{time.time() - t:.1f}s", flush=True)
    np.savez(sys.argv[2], names=sys.argv[4:], **{k: np.array([r[k] for r in rows]) for k in rows[0]})
