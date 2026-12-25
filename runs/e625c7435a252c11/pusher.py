"""Move one trait of many networks up or down by the smallest change of weights that keeps their loss, then hand them back to training."""
import numpy as np, torch
DEV = "cuda"


def forward(w, x):
    a, R, O = w[:, :16], w[:, 16:272].view(-1, 16, 16), w[:, 272:].view(-1, 10, 16); h = w.new_zeros(len(w), len(x), 16)
    for t in range(10):
        z = h @ R.transpose(1, 2) + x[None, :, t, None] * a[:, None]; h = z.relu()
    return z, h @ O.transpose(1, 2)


def depth(w, x):
    """Mean over units of how far the last drive sits above zero, in its own standard deviations. Units on for under half the inputs count for less."""
    z, _ = forward(w, x); sd = z.std(1) + 1e-6; on = torch.sigmoid(10 * z / sd[:, None]).mean(1).detach() ** 4
    return ((z.mean(1) / sd) * on).sum(1) / on.sum(1)


def push(W, trait, amount, seed=0, rows=4096, steps=16, part=64):
    """W (n, 432) numpy. trait(w, x) -> (n,). amount scalar or (n,). Newton steps on two constraints: the trait moves by amount, the loss stays."""
    out, info = [], []; amount = np.broadcast_to(np.asarray(amount, "f"), (len(W),))
    x = torch.randn(rows, 10, generator=torch.Generator(DEV).manual_seed(seed), device=DEV); y = x.argsort(1)[:, -2]
    def both(w):
        s = forward(w, x)[1]; ce = torch.nn.functional.cross_entropy(s.flatten(0, 1), y.repeat(len(w)), reduction="none").view(len(w), -1).mean(1)
        return torch.stack([trait(w, x), ce], 1)
    for k in range(0, len(W), part):
        w0 = torch.tensor(np.ascontiguousarray(W[k : k + part]), dtype=torch.float32, device=DEV); w = w0.clone(); d = torch.tensor(np.ascontiguousarray(amount[k : k + part]), device=DEV)
        v = torch.cat([w0[:, s].pow(2).mean(1, keepdim=True).expand(-1, m) for s, m in ((slice(0, 16), 16), (slice(16, 272), 256), (slice(272, 432), 160))], 1)
        with torch.no_grad(): goal = both(w0) + torch.stack([d, 0 * d], 1); start = goal.clone(); start[:, 0] -= d
        for i in range(steps):
            w.requires_grad_(True); f = both(w); J = torch.stack([torch.autograd.grad(f[:, q].sum(), w, retain_graph=q == 0)[0] for q in (0, 1)], 1)
            with torch.no_grad():
                e = (goal - f) * min(1.0, 1 / max(1, steps - 6 - i)); K = (J * v[:, None]) @ J.transpose(1, 2); K = K + 1e-6 * K.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(2, device=DEV)
                w = (w + v * (J.transpose(1, 2) @ torch.linalg.solve(K, e[:, :, None]))[:, :, 0]).detach()
        with torch.no_grad(): f = both(w); info.append(torch.cat([start, f, (w - w0).norm(dim=1, keepdim=True) / w0.norm(dim=1, keepdim=True)], 1).cpu())
        out.append(w.detach().cpu())
    return torch.cat(out).numpy(), torch.cat(info).numpy()
