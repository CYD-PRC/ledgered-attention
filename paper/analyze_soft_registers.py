"""Zero-training soft-register diagnostics on saved exp1 checkpoints.

For each ledger checkpoint, runs one forward pass with audit history on the fixed
PHASE11 evaluation set at T=96 and records per-position:
  - read-address entropy (bits, and normalized by log2 K), max read weight
  - write-address entropy (bits, and normalized), max write weight
  - register-state concentration 2*(1 - max|r|/sum|r|) in [0,2] (0 = single
    coordinate, 2*(1-1/D) = equal absolute magnitudes), raw L1 norm, and the
    negative-component fraction and negative mass share (candidate bounds are
    tanh, so registers are signed, not probability-simplex points)

No training. Reads checkpoints/eval set from the local experiment farm.
All entropies H are in bits; Hnorm = H / log2(K) is in [0,1].
"""
import argparse, json, math, sys, time
from pathlib import Path
import torch

REPO = Path(r"D:\entropyguard-audit\work\ledgered-attention-repo")
sys.path.insert(0, str(REPO))
from reference.model import LAConfig, LedgeredAttentionLM  # noqa: E402

KEYS = ["read_H", "read_Hnorm", "read_max", "read_effK",
        "write_H", "write_Hnorm", "write_max", "write_effK",
        "reg_l1_min", "reg_l1_mean", "reg_max_share", "reg_norm_l1",
        "reg_l1", "reg_neg_frac", "reg_neg_mass"]


def metrics_one(ckpt_path, g):
    p = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LAConfig(**p["config"])
    m = LedgeredAttentionLM(cfg)
    m.load_state_dict(p["state_dict"])
    m.eval()
    B, T = g.shape
    K, D, L = cfg.n_registers, cfg.d_model, cfg.n_layers
    acc = {k: torch.zeros(T) for k in KEYS}
    logK = math.log(K)
    ln2 = math.log(2.0)
    with torch.no_grad():
        x = m.embed(g)
        caches = [layer.init_cache(B, g.device) for layer in m.layers]
        for t in range(T):
            h = x[:, t]
            for layer, cache in zip(m.layers, caches):
                cache["t"] = t
                h, raddr, waddr = layer.step(h, cache)
                pr = raddr.clamp_min(1e-12)
                pa = waddr.clamp_min(1e-12)
                Hr = -(pr * pr.log()).sum(-1).mean().item()
                Ha = -(pa * pa.log()).sum(-1).mean().item()
                regs = cache["regs"]
                S = regs.abs().sum(-1)
                diff = (regs - 1.0).abs() - regs.abs()
                l1 = S + diff.min(-1).values
                rsum = regs.abs().sum(-1).clamp_min(1e-12)
                share = regs.abs().max(-1).values / rsum
                l1norm = regs.abs().sum(-1)
                negfrac = (regs < 0).float().mean()
                negmass = (-regs).clamp_min(0).sum(-1) / rsum
                acc["read_H"][t] += Hr / ln2 / L
                acc["read_Hnorm"][t] += Hr / logK / L
                acc["read_max"][t] += pr.max(-1).values.mean().item() / L
                acc["read_effK"][t] += math.exp(Hr) / L
                acc["write_H"][t] += Ha / ln2 / L
                acc["write_Hnorm"][t] += Ha / logK / L
                acc["write_max"][t] += pa.max(-1).values.mean().item() / L
                acc["write_effK"][t] += math.exp(Ha) / L
                acc["reg_l1_min"][t] += l1.min(-1).values.mean().item() / L
                acc["reg_l1_mean"][t] += l1.mean(dim=-1).mean().item() / L
                acc["reg_max_share"][t] += share.mean().item() / L
                acc["reg_norm_l1"][t] += (2.0 * (1.0 - share)).mean().item() / L
                acc["reg_l1"][t] += l1norm.mean().item() / L
                acc["reg_neg_frac"][t] += negfrac.item() / L
                acc["reg_neg_mass"][t] += negmass.mean().item() / L
    return {k: v.tolist() for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", default=r"D:\entropyguard-audit\work\ledgered-attention-farm")
    ap.add_argument("--out", default=str(REPO / "paper" / "soft_register_curves.json"))
    ap.add_argument("--length", type=int, default=96)
    ap.add_argument("--max-batch", type=int, default=1024)
    args = ap.parse_args()
    farm = Path(args.farm)
    ev = torch.load(farm / "results/phase11_exp1_passk/eval_set.pt", map_location="cpu", weights_only=False)
    g = ev[str(args.length)]["g"][: args.max_batch]
    print("eval batch", tuple(g.shape), flush=True)
    roots = {
        "T32": farm / "results/phase11_exp1_passk/checkpoints",
        "T96": farm / "results/phase13_exp1_train96/checkpoints",
    }
    out = {"length": args.length, "batch": int(g.shape[0]),
           "eval_set": "PHASE11 fixed eval_set.pt", "metrics": KEYS, "runs": {}}
    for tag, root in roots.items():
        for seed in range(10):
            name = f"exp1__ledger_seed{seed}.pt"
            t0 = time.time()
            cur = metrics_one(root / name, g)
            out["runs"][f"{tag}_seed{seed}"] = cur
            print(tag, seed, f"wall={time.time()-t0:.1f}s",
                  "readH0=", round(cur["read_H"][0], 3),
                  "readH96=", round(cur["read_H"][-1], 3), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()