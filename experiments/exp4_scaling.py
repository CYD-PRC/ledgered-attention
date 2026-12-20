"""exp4 — 缩放骨架：隐状态合成语言上的同预算对照（next-token LM）。

合成语言：8 个 value token（0..7）+ 1 个 SET token（8）。
  * 以 0.15 概率出现 SET v：隐藏状态 s 被写为 v；
  * 其余步以 0.6 概率输出当前状态 s，否则输出随机 value token（噪声）。
一个合格的模型必须记住「最近一次 SET 的值」。

本脚本默认是 CPU 可跑的小规模骨架（几十万参数），用于验证管线与量级；
同一个脚本就是 1B-token 对照实验的最小骨架——放大 --steps/--d_model/--T 并在 GPU 上跑即可。

Kill criterion：在相同 FLOPs 预算下，Ledgered Attention 的 loss 若不能在 1.2× FLOPs 内追平
Transformer，则放弃主方向。

运行： python experiments/exp4_scaling.py --model ledger
"""
import argparse
import os
import random
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reference.model import LAConfig, LedgeredAttentionLM, TransformerLM, count_params  # noqa: E402

VOCAB = 9
SET = 8
N_VAL = 8


def generate_batch(batch, T, device):
    out = torch.zeros(batch, T, dtype=torch.long)
    for b in range(batch):
        s = random.randrange(N_VAL)
        t = 0
        while t < T:
            if random.random() < 0.15 and t + 1 < T:
                out[b, t] = SET
                s = random.randrange(N_VAL)
                out[b, t + 1] = s
                t += 2
            else:
                out[b, t] = s if random.random() < 0.6 else random.randrange(N_VAL)
                t += 1
    return out.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ledger", "transformer"], default="ledger")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--registers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cpu")

    cfg = LAConfig(vocab_size=VOCAB, n_classes=VOCAB, d_model=args.d_model, n_heads=4,
                   n_layers=args.layers, n_registers=args.registers)
    model = LedgeredAttentionLM(cfg) if args.model == "ledger" else TransformerLM(cfg)
    print(f"[exp4] model={args.model} layers={args.layers} params={count_params(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    running = 0.0
    tokens = 0
    for step in range(1, args.steps + 1):
        model.train()
        seq = generate_batch(args.batch, args.T, device)
        logits = model(seq)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        running += loss.item()
        tokens += args.batch * (args.T - 1)
        if step % 100 == 0 or step == args.steps:
            avg = running / min(step, 100)
            running = 0.0
            print(f"  step {step}: loss={avg:.3f} ppl={torch.exp(torch.tensor(avg)).item():.2f} "
                  f"tokens={tokens}")

    model.eval()
    with torch.no_grad():
        seq = generate_batch(128, args.T, device)
        logits = model(seq)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), seq[:, 1:].reshape(-1)).item()
    print(f"  FINAL eval loss={loss:.3f} ppl={torch.exp(torch.tensor(loss)).item():.2f}")


if __name__ == "__main__":
    main()