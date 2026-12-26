"""Is the noise of small batches the engine of progress or its cost? Every arm divides by the scale Adam would have at 1,024 rows, measured on groups of
exactly 1,024 rows, and only the number of rows averaged into the step differs. So the mean step is the same and the noise around it is not."""
import time
import numpy as np, cupy as cp
import az.herd as H
G = globals().get
N, FIRST, AGES, SPAN, COOL, RATE = G("N", 256), G("FIRST", 6410000), G("AGES", (4096, 16384, 65536)), G("SPAN", 8192), G("COOL", 1024), G("RATE", .01)
ROWS = G("ROWS", (256, 512, 1024, 2048, 4096)); T0 = time.time(); seeds = FIRST + np.arange(N); boot = np.random.default_rng(1).integers(0, N, (4000, N)); src = H.SOURCE
for a, b in (("*U*10;", "*U*11;"), ("++u,c+=10", "++u,c+=11"),
             ("float G[4][16]={},Go[4][10]={},Ga[4]={}; const float smooth=c[7];\n    for(int row=0;row<N;row+=B){", "const float smooth=c[7]; const int mean=(int)c[10], size=mean<1024?mean:1024, parts=N/size; float T[4]={},Q[4]={},F0[4]={};\n    for(int part=0;part<parts;++part){ float G[4][16]={},Go[4][10]={},Ga[4]={};\n    for(int row=part*size;row<(part+1)*size;row+=B){"),
             ("    SYNC\n    UN for(int i=0;i<4;++i){ const int I=q+128*i; if(I>=432) break;\n      const float e=g[I]/N;", "    SYNC\n    UN for(int i=0;i<4;++i){ const int I=q+128*i; if(I>=432) break; if(!part) F0[i]=g[I]; T[i]+=g[I]; Q[i]+=g[I]*g[I]/1048576.f; }\n    SYNC }\n    UN for(int i=0;i<4;++i){ const int I=q+128*i; if(I>=432) break;\n      const float e=(mean<1024?F0[i]:T[i])/mean, e2=mean<1024?T[i]*T[i]/1048576.f:Q[i]/parts;"),
             ("v=c[4]*v+(1.f-c[4])*e*e;", "v=c[4]*v+(1.f-c[4])*e2;")): assert src.count(a) == 1, a; src = src.replace(a, b)
PLAIN, SPLIT = H.TRAIN, cp.RawModule(code=src, options=("-ftz=true", "-prec-div=false", "-prec-sqrt=false")).get_function("train")
def step(S, t, count, rate, rows):  # rows averaged into the step, scale from 1,024
    base = H.recipe(rate); H.TRAIN = SPLIT; H.advance(S, seeds, t, count, [lambda u: np.concatenate([base(u), np.full((len(u), 1), rows)], 1)], rows=max(rows, 1024)); H.TRAIN = PLAIN
ci = lambda d: "{:+.4f} [{:+.4f}, {:+.4f}]".format(d.mean(), *np.quantile(d[boot].mean(1), [.025, .975]))
S, t, out = cp.asarray(H.fresh(H.birth(seeds))), 0, {}
for AGE in AGES:
    while t < AGE: H.advance(S, seeds, t, 256); t += 256
    a, b = S.copy(), S.copy(); H.advance(a, seeds, AGE, 64); step(b, AGE, 64, H.arc_rate, 1024); gap = float(cp.linalg.norm(a[:, 0] - b[:, 0]) / cp.linalg.norm(a[:, 0] - S[:, 0]))
    E = S.copy(); step(E, AGE, COOL, lambda u: RATE * np.clip(1 - (u - AGE) / COOL, 0, 1), 1024); start = H.test(E, seeds, AGE, 32768)[0]; rate = lambda u: RATE * np.clip((AGE + SPAN + COOL - u) / COOL, 0, 1); R = {}
    print(f"\n{N} networks at {AGE:,}: raw {H.test(S, seeds, AGE, 32768)[0].mean():.3f}, cooled {start.mean():.3f}. {SPAN:,} more updates at rate {RATE}, then {COOL:,} cooling. 1,024 rows against ordinary Adam after 64 updates: {gap:.0e} of the motion   {time.time() - T0:.0f}s\nrows   noise   hot   averaged   cooled   gain over cooling at once       against 1,024 rows")
    for rows in ROWS:
        E, u = S.copy(), AGE
        while u < AGE + SPAN: step(E, u, 256, rate, rows); u += 256
        hot, avg, moved = H.test(E, seeds, u, 32768)[0], H.test(E, seeds, u, 32768, which=3)[0], float(cp.linalg.norm(E[:, 3] - S[:, 3], axis=1).mean()); step(E, u, COOL, rate, rows); R[rows] = hot, avg, H.test(E, seeds, u, 32768)[0], moved
    for rows in ROWS: h, a, c, m = R[rows]; out[f"{AGE} {rows}"] = c; print(f"{rows:5d}  x{(1024 / rows) ** .5:.2f}   {h.mean():.3f}   {a.mean():.3f}     {c.mean():.3f}   {ci(c - start)}   {ci(c - R[1024][2])}   averaged weights moved {m:.2f}", flush=True)
np.savez(OUT + "/engine.npz", **out); print(f"\ntotal {time.time() - T0:.0f}s")
