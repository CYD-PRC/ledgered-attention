"""L2b 受约束 one-hot K=2 探针（独立脚本，不依赖 LedgeredAttention 自由模型）。

目的：在「固定跨寄存器 one-hot 状态编码」的受限子类里，直接检验秩一写障碍。
状态 s ∈ R^K（K=2），状态 q 的目标 one-hot 编码为 e_q：s_q=1，其余 0。
每一步：
    read:  dense  = softmax(query * s)（软读地址，输出 readout=R^K 地址分布）
           onehot = one_hot(argmax(s))（硬 one-hot 读地址）
    write: addr  = softmax(W_addr · feat)               （softmax 写地址，Σaddr=1）
           addr  = sigmoid(W_addr · feat)               （--addr_mode decoupled：每寄存器独立，去掉 Σaddr=1）
           gate  = sigmoid(W_gate · feat)               （shared: 标量；per_register: K 维）
           cand  = tanh(W_cand · feat)                  （shared: 标量；per_register: K 维）
           s_k'  = (1 - addr_k * gate_k) * s_k + addr_k * gate_k * cand_k
    feat = [one_hot(token, 2), readout]；写控制器为 linear 或 1 隐层 GELU MLP。
输出头线性映射 readout(写后) → 2 类 logits。

训练任务：token∈{0,1}，0 保持、1 翻转（mod 2），逐位置预测当前状态；T_train=8。
关键指标：
  * token accuracy（argmax logits == target）
  * exact one-hot transfer rate：写后 argmax(s)==target 且 max(s)≥1−ε 且 |Σs − 1|≤ε
  * 写地址 mean / mean_max / 近 one-hot 比例（max(addr)≥0.99）
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F


class OneHotProbe(nn.Module):
    def __init__(self, controller="linear", mode="shared", read="dense", K=2, hidden=8,
                 force_onehot=False, read_st=False, cand_bounds="tanh", simplex_proj="none",
                 addr_mode="softmax"):
        super().__init__()
        self.controller = controller
        self.mode = mode
        self.read = read
        self.force_onehot = force_onehot
        self.read_st = read_st
        self.cand_bounds = cand_bounds
        self.simplex_proj = simplex_proj
        self.addr_mode = addr_mode
        self.K = K
        in_dim = 2 + K
        if controller == "linear":
            self.fc = None
            feat_dim = in_dim
        elif controller == "mlp":
            self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU())
            feat_dim = hidden
        else:
            raise ValueError(controller)
        self.query = nn.Parameter(torch.tensor(1.0))
        self.head_addr = nn.Linear(feat_dim, K)
        gdim = 1 if mode == "shared" else K
        self.head_gate = nn.Linear(feat_dim, gdim)
        self.head_cand = nn.Linear(feat_dim, gdim)
        self.out = nn.Linear(K, 2)

    def read_addr(self, s):
        if self.read == "onehot":
            idx = s.argmax(dim=-1)
            hard = F.one_hot(idx, self.K).float()
            if self.read_st:
                return hard + s - s.detach()      # straight-through：前向 one-hot，反向 d/ds = I
            return hard
        scores = self.query * s
        return (scores * 2.0).softmax(dim=-1)

    def step(self, s, x):
        raddr = self.read_addr(s)
        feat = torch.cat([F.one_hot(x, 2).float(), raddr], dim=-1)
        z = self.fc(feat) if self.fc is not None else feat
        if self.addr_mode == "decoupled":
            addr = torch.sigmoid(self.head_addr(z))    # 每寄存器独立写强度∈(0,1)，不再 Σaddr=1
        else:
            addr = self.head_addr(z).softmax(dim=-1)
        gate = torch.sigmoid(self.head_gate(z))
        if self.cand_bounds == "sigmoid":
            cand = torch.sigmoid(self.head_cand(z))    # 非负候选，从源头挡住负 raw 技巧
        else:
            cand = torch.tanh(self.head_cand(z))
        if self.mode == "shared":
            w = addr * gate
            s_new = (1.0 - w) * s + w * cand
        else:
            w = addr * gate
            s_new = (1.0 - w) * s + w * cand
        if self.simplex_proj == "clip_norm":
            s_pos = s_new.clamp(min=0.0)
            denom = s_pos.sum(dim=-1, keepdim=True)
            s_new = torch.where(denom > 1e-8, s_pos / denom.clamp(min=1e-8), s_pos)
        self._last_raw = s_new.detach()
        if self.force_onehot:
            # straight-through 硬 one-hot：前向强制状态恰为 one-hot(argmax(s_new))，反向保留梯度
            hard = F.one_hot(s_new.argmax(dim=-1), self.K).float()
            s_new = hard + s_new - s_new.detach()
        raddr_new = self.read_addr(s_new)
        logits = self.out(raddr_new)
        return s_new, logits, addr

    def forward(self, x):
        B, T = x.shape
        s = torch.zeros(B, self.K)
        s[:, 0] = 1.0
        logits_all, states_all, addr_all = [], [], []
        for t in range(T):
            s, logits, addr = self.step(s, x[:, t])
            logits_all.append(logits)
            states_all.append(s)
            addr_all.append(addr)
        return (torch.stack(logits_all, dim=1), torch.stack(states_all, dim=1),
                torch.stack(addr_all, dim=1))


def make_batch(batch, T, gen=None):
    x = torch.randint(0, 2, (batch, T), generator=gen)
    y = torch.cumsum(x, dim=1).remainder(2)
    return x, y


def evaluate(model, T, n=256, seed=12345, eps=0.05):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    x, y = make_batch(n, T, gen=gen)
    with torch.no_grad():
        logits, states, addrs = model(x)
        acc = (logits.argmax(-1) == y).float().mean().item()
        # states (B,T,K); target one-hot
        target = F.one_hot(y, model.K).float()
        argok = states.argmax(-1) == y
        maxv = states.max(-1).values
        sumv = states.sum(-1)
        exact_mask = argok & (maxv >= 1 - eps) & ((sumv - 1).abs() <= eps)
        exact = exact_mask.float().mean().item()
        ex0 = exact_mask[y == 0].float().mean().item() if (y == 0).any() else float("nan")
        ex1 = exact_mask[y == 1].float().mean().item() if (y == 1).any() else float("nan")
        frac_state1 = (states.argmax(-1) == 1).float().mean().item()
        mean_max = maxv.mean().item()
        mean_sum_err = (sumv - 1).abs().mean().item()
        addr_mean = addrs.reshape(-1, model.K).mean(0)
        addr_meanmax = addrs.max(-1).values.mean().item()
        frac_onehot = (addrs.max(-1).values >= 0.99).float().mean().item()
    return dict(acc=acc, exact=exact, ex0=ex0, ex1=ex1, frac_state1=frac_state1,
                mean_max=mean_max, mean_sum_err=mean_sum_err,
                addr_mean=addr_mean.tolist(), addr_meanmax=addr_meanmax, frac_onehot=frac_onehot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--mode", choices=["shared", "per_register"], default="shared")
    ap.add_argument("--read", choices=["dense", "onehot"], default="dense")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--T_train", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force_onehot", action="store_true",
                    help="每步写后用 straight-through one-hot(argmax(s)) 强制状态为精确 one-hot")
    ap.add_argument("--read_st", action="store_true",
                    help="read=onehot 时用 straight-through（前向 hard one-hot，反向恒等梯度）")
    ap.add_argument("--diag", action="store_true", help="训练后打印每一步 token=0/1 的 pre-projection raw state 与 addr")
    ap.add_argument("--cand_bounds", choices=["tanh", "sigmoid"], default="tanh",
                    help="候选值有界方式：tanh∈(-1,1)（默认）或 sigmoid∈(0,1)（非负，堵住负 raw 技巧）")
    ap.add_argument("--simplex_proj", choices=["none", "clip_norm"], default="none",
                    help="写后投影：none 或 clip(≥0)+归一化（堵住负 raw 技巧）")
    ap.add_argument("--addr_mode", choices=["softmax", "decoupled"], default="softmax",
                    help="写地址：softmax（Σaddr=1，默认）或 decoupled（每寄存器独立 sigmoid∈(0,1)，去掉 Σaddr=1）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model = OneHotProbe(controller=args.controller, mode=args.mode, read=args.read,
                        force_onehot=args.force_onehot, read_st=args.read_st,
                        cand_bounds=args.cand_bounds, simplex_proj=args.simplex_proj,
                        addr_mode=args.addr_mode)
    params = sum(p.numel() for p in model.parameters())
    print(f"[onehot-probe] controller={args.controller} mode={args.mode} read={args.read} "
          f"force_onehot={args.force_onehot} read_st={args.read_st} "
          f"cand_bounds={args.cand_bounds} simplex_proj={args.simplex_proj} addr_mode={args.addr_mode} "
          f"steps={args.steps} T_train={args.T_train} params={params}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed + 1)
    for step in range(1, args.steps + 1):
        model.train()
        x, y = make_batch(args.batch, args.T_train, gen=gen)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, args.steps // 4) == 0:
            r = evaluate(model, args.T_train)
            print(f"  step {step}: loss={loss.item():.4f} acc={r['acc']:.3f} "
                  f"exact={r['exact']:.3f} max={r['mean_max']:.3f} "
                  f"sum_err={r['mean_sum_err']:.3f} addr_max={r['addr_meanmax']:.3f}")
    print("  --- final evaluation ---")
    for T in (8, 16, 32, 64):
        r = evaluate(model, T)
        print(f"  T={T:3d}: acc={r['acc']:.3f} exact_onehot={r['exact']:.3f} "
              f"(q0={r['ex0']:.3f}, q1={r['ex1']:.3f}) state1_frac={r['frac_state1']:.3f} "
              f"mean_max={r['mean_max']:.3f} sum_err={r['mean_sum_err']:.3f} "
              f"write_addr_mean={[round(v,3) for v in r['addr_mean']]} "
              f"addr_max={r['addr_meanmax']:.3f} onehot_frac={r['frac_onehot']:.3f}")
    if args.diag:
        print("  --- transition diagnostic (pre-projection raw s -> post-projection state) ---")
        model.eval()
        with torch.no_grad():
            for q in (0, 1):
                for tok in (0, 1):
                    s0 = torch.zeros(1, model.K)
                    s0[0, q] = 1.0
                    s1, logits, addr = model.step(s0, torch.tensor([tok]))
                    raw = model._last_raw[0]
                    print(f"    q={q} token={tok}: raw={[round(float(v),4) for v in raw]} "
                          f"-> state={[int(v) for v in s1[0]]} argmax={int(s1[0].argmax())} "
                          f"addr={[round(float(v),4) for v in addr[0]]}")


if __name__ == "__main__":
    main()