"""exp0 — toy 状态追踪探针：toggle / 3 状态 cycle，write_input × write_controller × norm。

任务（逐位置预测当前状态）：
  toggle : token ∈ {0,1}，0 保持、1 翻转，y_t = y_{t-1} XOR x_t (mod 2)，初态 0
  cycle3 : token ∈ {0,1}，0 保持、1 前进，y_t = y_{t-1} + x_t (mod 3)，初态 0

训练长度 T_train，评估长度 T_eval（含更长外推长度）。

用法示例：
  python experiments/exp0_toggle.py --task toggle --write_input post_read --write_controller linear
  python experiments/exp0_toggle.py --task cycle3 --write_input post_read --write_controller linear --norm none --diag
  python experiments/exp0_toggle.py --task toggle --write_input post_read --write_controller linear --registers 2 --diag
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reference.model import LAConfig, LedgeredAttentionLM, count_params  # noqa: E402


def make_batch(task, batch, T, device, gen=None):
    x = torch.randint(0, 2, (batch, T), generator=gen).to(device)
    if task == "toggle":
        y = torch.cumsum(x, dim=1).remainder(2)
        return x, y
    if task == "cycle3":
        y = torch.cumsum(x, dim=1).remainder(3)
        return x, y
    raise ValueError(f"unknown task: {task!r}")


def evaluate(model, task, T, device, n_classes, n=256, seed=12345):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    x, y = make_batch(task, n, T, device, gen=gen)
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(-1)
        acc = (pred == y).float().mean().item()
        last_acc = (pred[:, -1] == y[:, -1]).float().mean().item()
    return acc, last_acc


def address_diag(model, task, T, device, n=512, seed=777):
    """打印 layer0 的写地址与读地址统计，检查是否塌缩到单个寄存器。"""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    x, _ = make_batch(task, n, T, device, gen=gen)
    with torch.no_grad():
        _, caches, write_hist = model(x, return_audit=True)
    K = model.cfg.n_registers
    wa = torch.stack([step_w[0] for step_w in write_hist], dim=0)   # (T, B, K)
    ra = torch.stack(caches[0]["raddr_hist"], dim=0)                # (T, B, K)
    if K == 1:
        print("  [diag] K=1：read/write address 恒为 [1.0]（无塌缩问题）")
        return
    for name, A in (("write_addr", wa), ("read_addr", ra)):
        flat = A.reshape(-1, K)
        mean = flat.mean(0)
        meanmax = A.max(-1).values.mean().item()
        arg = A.argmax(-1)
        frac = [(arg == k).float().mean().item() for k in range(K)]
        print(f"  [diag] {name}: mean={[round(v, 3) for v in mean.tolist()]} "
              f"mean_max={meanmax:.4f} argmax_frac={[round(v, 3) for v in frac]}")
        # 按 token 分组
        A_by_bt = A.permute(1, 0, 2)                                # (B, T, K)
        for tok in (0, 1):
            mask = (x == tok)
            if mask.any():
                sub = A_by_bt[mask].mean(0)
                print(f"    token={tok}: mean={[round(v, 3) for v in sub.tolist()]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["toggle", "cycle3"], default="toggle")
    ap.add_argument("--write_input", choices=["pre_read", "post_read"], default="pre_read")
    ap.add_argument("--write_controller", choices=["linear", "mlp"], default="linear")
    ap.add_argument("--norm", choices=["layernorm", "rms", "none"], default="layernorm")
    ap.add_argument("--cand_bounds", choices=["tanh", "sigmoid"], default="tanh")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--d_model", type=int, default=16)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--registers", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--T_train", type=int, default=8)
    ap.add_argument("--T_eval", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diag", action="store_true", help="训练后打印 layer0 读/写地址统计")
    args = ap.parse_args()

    n_classes = 2 if args.task == "toggle" else 3
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    cfg = LAConfig(vocab_size=2, n_classes=n_classes, d_model=args.d_model, n_heads=args.heads,
                   n_layers=args.layers, n_registers=args.registers, norm=args.norm,
                   write_input=args.write_input, write_controller=args.write_controller,
                   cand_bounds=args.cand_bounds)
    model = LedgeredAttentionLM(cfg)
    print(f"[exp0] task={args.task} write_input={args.write_input} "
          f"write_controller={args.write_controller} norm={args.norm} "
          f"cand_bounds={args.cand_bounds} "
          f"layers={args.layers} registers={args.registers} d={args.d_model} "
          f"steps={args.steps} T_train={args.T_train} seed={args.seed} params={count_params(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed + 1)

    for step in range(1, args.steps + 1):
        model.train()
        x, y = make_batch(args.task, args.batch, args.T_train, device, gen=gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, n_classes), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, args.steps // 4) == 0 or step == args.steps:
            acc, _ = evaluate(model, args.task, args.T_train, device, n_classes)
            print(f"  step {step}: loss={loss.item():.4f}  T={args.T_train} acc={acc:.3f}")

    print("  --- final evaluation ---")
    for T in args.T_eval:
        acc, last_acc = evaluate(model, args.task, T, device, n_classes)
        print(f"  T={T:4d}: token acc={acc:.3f}  last-position acc={last_acc:.3f}")
    if args.diag:
        address_diag(model, args.task, args.T_train, device)


if __name__ == "__main__":
    main()