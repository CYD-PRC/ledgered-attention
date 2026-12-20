"""exp2 — 精确召回：MQAR（Multi-Query Associative Recall）。

序列 = [k1, v1, k2, v2, ..., kP, vP, q1, q2, ..., qQ]，
在每个 q 位置预测曾经与该 key 绑定的 value。检验动态账本不损静态只读账本的精确召回。

Kill criterion：Ledgered Attention 若在 MQAR 上相对全 attention Transformer 掉点，
说明静态账本没有保住原样（动态账本的读写路径稀释了 KV）。

运行： python experiments/exp2_mqar.py --model ledger
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reference.model import LAConfig, LedgeredAttentionLM, TransformerLM, count_params  # noqa: E402


def make_batch(batch, n_pairs, n_queries, n_keys, n_vals, device):
    V = n_keys + n_vals
    T = 2 * n_pairs + n_queries
    seq = torch.empty(batch, T, dtype=torch.long)
    tgt = torch.full((batch, T), -100, dtype=torch.long)
    for b in range(batch):
        keys = torch.randperm(n_keys)[:n_pairs]
        vals = torch.randint(0, n_vals, (n_pairs,)) + n_keys
        pos = 0
        for i in range(n_pairs):
            seq[b, pos] = keys[i]
            seq[b, pos + 1] = vals[i]
            pos += 2
        qi = torch.randint(0, n_pairs, (n_queries,))
        for i in range(n_queries):
            seq[b, pos] = keys[qi[i]]
            tgt[b, pos] = vals[qi[i]]
            pos += 1
    return seq.to(device), tgt.to(device), V, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ledger", "transformer"], default="ledger")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--registers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n_pairs", type=int, default=16)
    ap.add_argument("--n_queries", type=int, default=8)
    ap.add_argument("--n_keys", type=int, default=32)
    ap.add_argument("--n_vals", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    V = args.n_keys + args.n_vals

    cfg = LAConfig(vocab_size=V, n_classes=V, d_model=args.d_model, n_heads=4,
                   n_layers=args.layers, n_registers=args.registers)
    model = LedgeredAttentionLM(cfg) if args.model == "ledger" else TransformerLM(cfg)
    print(f"[exp2] model={args.model} layers={args.layers} params={count_params(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def evaluate():
        model.eval()
        with torch.no_grad():
            seq, tgt, _, _ = make_batch(128, args.n_pairs, args.n_queries,
                                        args.n_keys, args.n_vals, device)
            logits = model(seq)
            mask = tgt >= 0
            pred = logits.argmax(-1)
            return (pred[mask] == tgt[mask]).float().mean().item()

    for step in range(1, args.steps + 1):
        model.train()
        seq, tgt, _, _ = make_batch(args.batch, args.n_pairs, args.n_queries,
                                    args.n_keys, args.n_vals, device)
        logits = model(seq)
        mask = tgt >= 0
        loss = F.cross_entropy(logits[mask], tgt[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.steps:
            print(f"  step {step}: loss={loss.item():.3f} acc={evaluate():.3f}")

    print(f"  FINAL acc={evaluate():.3f}")


if __name__ == "__main__":
    main()