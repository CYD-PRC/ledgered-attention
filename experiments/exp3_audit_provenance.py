"""exp3 — 审计：provenance 忠实度的反事实干预实验。

任务（last-write-wins 变量绑定）：
  词表 = 8 个 value token（0..7，写入状态） + 4 个噪声 token（8..11） + QUERY（12）。
  序列最后一位恒为 QUERY，要求在最后位置预测「最近一次出现的 value token」。

训练后做反事实干预：
  * 对每个输入位置 i 改成一个随机 token，测最终输出分布变化（sensitivity_i）；
  * 真 owner = 最后一个 value token 的位置；
  * 模型 owner = 末层动态账本在最后一步读取最多的寄存器所记录的 owner token id；
  * 报告：sensitivity argmax 命中真 owner 的比例、模型 owner 命中率 vs 随机基线 1/(T−1)。

Kill criterion：provenance 预测若只有随机水平，则 README 里「审计为一等公民」的条款失效。

运行： python experiments/exp3_audit_provenance.py
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reference.model import LAConfig, LedgeredAttentionLM, count_params  # noqa: E402

N_VAL = 8
NOISE0, NOISE1 = 8, 12
QUERY = 12
VOCAB = 13


def make_batch(batch, T, device):
    vals = torch.randint(0, N_VAL, (batch, T - 1))
    is_val = torch.rand(batch, T - 1) < 0.35
    is_val[:, 0] = True                                # 至少有一次写入
    noise = torch.randint(NOISE0, NOISE1, (batch, T - 1))
    tok = torch.where(is_val, vals, noise)
    state = torch.zeros(batch, dtype=torch.long)
    for t in range(T - 1):
        state = torch.where(is_val[:, t], vals[:, t], state)
    seq = torch.cat([tok, torch.full((batch, 1), QUERY, dtype=torch.long)], dim=1)
    return seq.to(device), state.to(device), is_val.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--registers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    cfg = LAConfig(vocab_size=VOCAB, n_classes=N_VAL, d_model=args.d_model, n_heads=4,
                   n_layers=args.layers, n_registers=args.registers)
    model = LedgeredAttentionLM(cfg)
    print(f"[exp3] layers={args.layers} params={count_params(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def accuracy():
        model.eval()
        with torch.no_grad():
            seq, state, _ = make_batch(256, args.T, device)
            logits = model(seq)
            return (logits[:, -1].argmax(-1) == state).float().mean().item()

    for step in range(1, args.steps + 1):
        model.train()
        seq, state, _ = make_batch(args.batch, args.T, device)
        logits = model(seq)
        loss = F.cross_entropy(logits[:, -1], state)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.steps:
            print(f"  step {step}: loss={loss.item():.3f} acc={accuracy():.3f}")

    # ---------------- 反事实审计 ----------------
    B = 64
    seq, state, is_val = make_batch(B, args.T, device)
    model.eval()
    with torch.no_grad():
        logits, caches, _ = model(seq, return_audit=True)
        clean = logits[:, -1]
        sens = torch.zeros(B, args.T)
        for i in range(args.T - 1):
            for _ in range(2):
                pert = seq.clone()
                pert[:, i] = torch.randint(0, QUERY, (B,))
                out = model(pert)
                sens[:, i] += (out[:, -1] - clean).abs().sum(-1) / 2.0

    true_owner = (is_val.long() * torch.arange(args.T - 1, device=device)).max(dim=1).values
    sens_owner = sens.argmax(dim=-1)
    hit_sens = (sens_owner == true_owner).float().mean().item()

    last = caches[-1]
    reg = last["last_read"].argmax(dim=-1)
    model_owner = last["owner"].gather(1, reg.unsqueeze(1)).squeeze(1)
    hit_model = (model_owner == true_owner).float().mean().item()

    print(f"  task acc                    = {accuracy():.3f}")
    print(f"  sensitivity-argmax hit owner= {hit_sens:.3f}")
    print(f"  model-owner hit true owner  = {hit_model:.3f}")
    print(f"  random baseline             = {1.0 / (args.T - 1):.3f}")


if __name__ == "__main__":
    main()