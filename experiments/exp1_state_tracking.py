"""exp1 — 状态追踪：S5 词问题（group word problem）。

任务：序列是生成元字串（a=(0 1), b=(0 1 2 3 4)），每个前缀要求输出当前 S5 群元素（120 类）。
对照：同 d_model 的标准 Transformer（0 深度 vs Ledgered Attention）。
评估：在 T_train 上训练，在 T_eval（含更长序列）上做长度外推。

Kill criterion（对应 README §5）：
  Ledgered Attention 若不能在更浅深度、更少 token（无需 CoT）下达到 Transformer 的状态追踪准确率，
  或不能长度外推，则主方向失败。

运行（需要 torch）： python experiments/exp1_state_tracking.py --model ledger --layers 3
"""
import argparse
import itertools
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reference.model import LAConfig, LedgeredAttentionLM, TransformerLM, count_params  # noqa: E402


def compose(p, q):
    return tuple(q[p[i]] for i in range(5))


def build_group():
    elems = list(itertools.permutations(range(5)))
    idx = {e: i for i, e in enumerate(elems)}
    gens = [(1, 0, 2, 3, 4), (1, 2, 3, 4, 0)]
    trans = torch.zeros(len(elems), len(gens), dtype=torch.long)
    for i, e in enumerate(elems):
        for gi, g in enumerate(gens):
            trans[i, gi] = idx[compose(e, g)]
    return trans, len(elems)


def make_batch(trans, n_states, batch, T, device):
    g = torch.randint(0, 2, (batch, T), device=device)
    state = torch.zeros(batch, dtype=torch.long, device=device)
    tgt = torch.empty(batch, T, dtype=torch.long, device=device)
    for t in range(T):
        state = trans[state, g[:, t]]
        tgt[:, t] = state
    return g, tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ledger", "transformer"], default="ledger")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--registers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--T_train", type=int, default=32)
    ap.add_argument("--T_eval", type=int, nargs="+", default=[32, 48, 64, 96])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    trans, n_states = build_group()

    cfg = LAConfig(vocab_size=2, n_classes=n_states, d_model=args.d_model, n_heads=4,
                   n_layers=args.layers, n_registers=args.registers)
    model = LedgeredAttentionLM(cfg) if args.model == "ledger" else TransformerLM(cfg)
    print(f"[exp1] model={args.model} layers={args.layers} d={args.d_model} "
          f"params={count_params(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def evaluate(T):
        model.eval()
        with torch.no_grad():
            g, tgt = make_batch(trans, n_states, 256, T, device)
            logits = model(g)
            return (logits.argmax(-1) == tgt).float().mean().item()

    for step in range(1, args.steps + 1):
        model.train()
        g, tgt = make_batch(trans, n_states, args.batch, args.T_train, device)
        logits = model(g)
        loss = F.cross_entropy(logits.reshape(-1, n_states), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.steps:
            print(f"  step {step}: loss={loss.item():.3f}  " +
                  "  ".join(f"T={T}:{evaluate(T):.3f}" for T in args.T_eval))

    for T in args.T_eval:
        print(f"  FINAL T={T}: acc={evaluate(T):.3f}")


if __name__ == "__main__":
    main()