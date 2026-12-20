"""Single-scalar ±1 control for the L2b one-hot probe.

State is a single scalar s in {-1, +1} (not K one-hot registers), with fixed readout:
    logits = [s, -s]  -> class 0 if s=+1, class 1 if s=-1
So there is NO learned output head and no cross-register address allocation. The write
controller is linear in z = [one_hot(token,2), s]:
    gate = sigmoid(W_g z + b_g), cand = tanh(W_c z + b_c)
    raw  = (1 - gate) * s + gate * cand
    s_new = sign(raw)   (forward hard ±1, straight-through gradient)
This is the "two-point domain" control: a minimal representation where the task may be
easy to interpolate if the write can produce the needed sign for both s=+1 and s=-1.

With cand=tanh (allows negative candidate) both directions are feasible:
  s=+1 -> -1 requires gate*(1-cand) > 1, e.g. gate~0.9, cand~-0.9;
  s=-1 -> +1 requires gate*(1+cand) > 1, e.g. gate~0.9, cand~+0.9.
With cand=sigmoid (0<cand<1), s=+1 -> -1 is impossible in one step because
  raw = 1 - gate*(1-cand) > 1 - gate > 0,
so s=+1 is absorbing; we expect acc stuck around 0.5.
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScalarPM1Probe(nn.Module):
    def __init__(self, cand_bounds="tanh"):
        super().__init__()
        self.cand_bounds = cand_bounds
        self.head_gate = nn.Linear(3, 1)
        self.head_cand = nn.Linear(3, 1)

    def step(self, s, x):
        tok = F.one_hot(x, 2).float()             # (B,2)
        z = torch.cat([tok, s], dim=-1)           # (B,3), s is scalar state
        g = torch.sigmoid(self.head_gate(z))
        c = torch.sigmoid(self.head_cand(z)) if self.cand_bounds == "sigmoid" else torch.tanh(self.head_cand(z))
        raw = (1.0 - g) * s + g * c
        self._last_raw = raw.detach()
        hard = torch.where(raw >= 0, torch.ones_like(raw), -torch.ones_like(raw))
        s_new = hard + raw - raw.detach()         # forward hard ±1, straight-through to raw/s
        logits = torch.cat([s_new, -s_new], dim=-1)  # fixed readout: s=+1 -> class 0, s=-1 -> class 1
        return s_new, logits

    def forward(self, x):
        B, T = x.shape
        s = torch.ones(B, 1)
        logits_all, states_all = [], []
        for t in range(T):
            s, logits = self.step(s, x[:, t])
            logits_all.append(logits)
            states_all.append(s)
        return torch.stack(logits_all, dim=1), torch.stack(states_all, dim=1)


def make_batch(batch, T, gen=None):
    x = torch.randint(0, 2, (batch, T), generator=gen)
    y = torch.cumsum(x, dim=1).remainder(2)
    return x, y


def evaluate(model, T, n=512, seed=12345):
    gen = torch.Generator().manual_seed(seed)
    x, y = make_batch(n, T, gen=gen)
    model.eval()
    with torch.no_grad():
        logits, states = model(x)
        acc = (logits.argmax(-1) == y).float().mean().item()
        frac_plus = (states > 0).float().mean().item()
    return acc, frac_plus


def run_seed(seed, args):
    torch.manual_seed(seed)
    model = ScalarPM1Probe(cand_bounds=args.cand_bounds)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(seed + 1)
    for step in range(1, args.steps + 1):
        model.train()
        x, y = make_batch(args.batch, args.T_train, gen=gen)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = {}
    for T in (8, 16, 32, 64):
        out[T] = evaluate(model, T)
    return out, loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand_bounds", choices=["tanh", "sigmoid"], default="tanh")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--T_train", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()
    print(f"[scalar-pm1] state=scalar ±1, fixed readout [s,-s], cand_bounds={args.cand_bounds} "
          f"seeds={args.seeds} steps={args.steps} T_train={args.T_train} lr={args.lr}")
    summary = {T: [] for T in (8, 16, 32, 64)}
    for seed in args.seeds:
        res, loss = run_seed(seed, args)
        print(f"  seed {seed}: loss={loss:.4f} " + " ".join(
            f"T={T}:acc={res[T][0]:.3f},plus={res[T][1]:.3f}" for T in (8, 16, 32, 64)))
        for T in summary:
            summary[T].append(res[T][0])
    print("  --- summary ---")
    for T, vals in summary.items():
        mean = sum(vals) / len(vals)
        solved = sum(1 for v in vals if v >= 0.999)
        print(f"  T={T:3d}: mean_acc={mean:.3f} solved(acc>=0.999)={solved}/{len(vals)} vals={[round(v,3) for v in vals]}")


if __name__ == "__main__":
    main()