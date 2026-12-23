"""PHASE14 zero-training diagnostics on saved ledger checkpoints.

Runs one forward pass per checkpoint on the fixed PHASE11 evaluation set at
T=96 and writes per-position, per-layer summaries (batch-aggregated) for:

  A. Write contraction / gate statistics
     - write address a_k (mean, quantiles), write gate g_d (mean, quantiles)
     - contraction factor w_{k,d}=a_k g_d (mean, quantiles, min/max)
     - median / mean of 1/w (reported as a scale, not by itself a memory length)
     - effective backward memory: for each state path, multiply (1-w) backwards
       from t until influence falls to 1/2 and 1/e; report mean step count,
       mean over resolved paths, and resolved fraction
  B. Cross-register vs cross-coordinate dispersion of register states
     - var over k at fixed coordinate d, averaged over d (and batch)
     - var over d at fixed register k, averaged over k (and batch)
     - both normalized by mean square state magnitude, and their ratio
  C. Self-check: recompute read_H, read_Hnorm and read_max exactly as in
     analyze_soft_registers.py and compare with soft_register_curves.json.

No training, no gradient, CPU only. All statistics are computed on the
post-write register state at position t; reads at t therefore see the state
written through t-1 (read-before-write order).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO = Path(r"D:\entropyguard-audit\work\ledgered-attention-repo")
sys.path.insert(0, str(REPO))
from reference.model import LAConfig, LedgeredAttentionLM  # noqa: E402

# Layer-level metrics stored as length-T lists for every run/layer.
METRICS = [
    "read_H", "read_Hnorm", "read_max",
    "gate_mean", "gate_p10", "gate_p50", "gate_p90",
    "addr_mean", "addr_p10", "addr_p50", "addr_p90", "addr_max_mean",
    "w_mean", "w_p10", "w_p25", "w_p50", "w_p75", "w_p90", "w_min", "w_max",
    "inv_w_mean", "inv_w_median",
    "half_life_mean_all", "half_life_mean_crossed", "half_life_crossed_frac",
    "elife_mean_all", "elife_mean_crossed", "elife_crossed_frac",
    "reg_var", "coord_var", "reg_var_norm", "coord_var_norm", "var_ratio",
]

QUANTILE_MAX_ELEMS = 65536
EPS = 1e-12


def qlist(x: torch.Tensor, qs, stride_max=QUANTILE_MAX_ELEMS):
    flat = x.reshape(-1)
    if flat.numel() > stride_max:
        flat = flat[:: max(1, flat.numel() // stride_max)]
    return [float(v) for v in torch.quantile(flat, torch.tensor(qs, dtype=flat.dtype))]


def memory_curves(w_hist: torch.Tensor, threshold: float):
    """Backward decay crossing times for every (batch, register, coordinate).

    w_hist: (T, B, K, D). For position t and lag L (1..t+1), retention is
    prod_{s=t-L+1..t} (1 - w_s) = exp(S[t+1] - S[t+1-L]) where S is the
    cumulative sum of log(1-w). Return mean L over all paths, mean over paths
    that resolve, and resolved fraction. Paths that do not reach threshold in
    the available history are assigned L=t+1 (right-censored lower bound).
    """
    T = w_hist.shape[0]
    shape = w_hist.shape[1:]
    N = w_hist[0].numel()
    S = torch.empty((T + 1, N), dtype=torch.float32)
    S[0].zero_()
    for t in range(T):
        S[t + 1] = S[t] + torch.log1p(-w_hist[t].reshape(-1).clamp(max=1.0 - 1e-6))
    logthr = math.log(threshold)
    mean_all, mean_cross, frac_cross = [], [], []
    S0 = S[0]
    for t in range(T):
        St1 = S[t + 1]
        crossed = (St1 - S0) <= logthr
        n_cross = int(crossed.sum().item())
        frac = n_cross / N
        lo = torch.ones(N, dtype=torch.int32)
        hi = torch.full((N,), t + 1, dtype=torch.int32)
        iters = 0 if t == 0 else math.ceil(math.log2(t + 1))
        for _ in range(iters):
            active = lo < hi
            mid = (lo + hi) // 2
            val = St1 - torch.gather(S, 0, (t + 1 - mid).long().unsqueeze(0)).squeeze(0)
            take = active & (val <= logthr)
            hi = torch.where(take, mid, hi)
            lo = torch.where(active & (~take), mid + 1, lo)
        mean_all.append(float(lo.float().mean().item()))
        frac_cross.append(float(frac))
        if n_cross:
            mean_cross.append(float(lo[crossed].float().mean().item()))
        else:
            mean_cross.append(None)
    return mean_all, mean_cross, frac_cross


def metrics_one(ckpt_path: Path, g: torch.Tensor, do_memory: bool = True):
    p = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LAConfig(**p["config"])
    m = LedgeredAttentionLM(cfg)
    m.load_state_dict(p["state_dict"])
    m.eval()
    B, T = g.shape
    K, D, L = cfg.n_registers, cfg.d_model, cfg.n_layers

    # Capture the linear outputs feeding write softmax and write gate.
    captured = [dict() for _ in range(L)]
    handles = []
    for li, layer in enumerate(m.layers):
        def mk_hook(li_, key):
            def hook(_mod, _inp, out):
                captured[li_][key] = out.detach()
            return hook
        handles.append(layer.w_addr.register_forward_hook(mk_hook(li, "addr")))
        handles.append(layer.w_gate.register_forward_hook(mk_hook(li, "gate")))

    acc = {li: {k: [0.0] * T for k in METRICS} for li in range(L)}
    w_hist = [torch.empty((T, B, K, D), dtype=torch.float32) for _ in range(L)] if do_memory else None
    ln2 = math.log(2.0)
    logK = math.log(K)
    t0 = time.time()
    with torch.no_grad():
        x = m.embed(g)
        caches = [layer.init_cache(B, g.device) for layer in m.layers]
        for t in range(T):
            h = x[:, t]
            for li, (layer, cache) in enumerate(zip(m.layers, caches)):
                cache["t"] = t
                h, raddr, waddr = layer.step(h, cache)

                pr = raddr.clamp_min(1e-12)
                Hr = -(pr * pr.log()).sum(-1).mean().item()  # nats
                rmax = pr.max(-1).values.mean().item()
                acc[li]["read_H"][t] += Hr / ln2 / 1.0  # store raw per-layer; averaged later
                acc[li]["read_Hnorm"][t] += Hr / logK
                acc[li]["read_max"][t] += rmax

                addr_logits = captured[li]["addr"]
                gate_logits = captured[li]["gate"]
                addr = torch.softmax(addr_logits.float(), dim=-1)      # (B, K)
                gate = torch.sigmoid(gate_logits.float())              # (B, D)
                w = addr.unsqueeze(-1) * gate.unsqueeze(1)             # (B, K, D)
                if do_memory:
                    w_hist[li][t] = w

                ga = gate.reshape(-1)
                aa = addr.reshape(-1)
                ww = w.reshape(-1)
                gq = qlist(ga, [0.1, 0.5, 0.9])
                aq = qlist(aa, [0.1, 0.5, 0.9])
                wq = qlist(ww, [0.1, 0.25, 0.5, 0.75, 0.9])
                inv_w = ww.clamp_min(1e-8).reciprocal()
                acc[li]["gate_mean"][t] = float(ga.mean().item())
                acc[li]["gate_p10"][t], acc[li]["gate_p50"][t], acc[li]["gate_p90"][t] = gq
                acc[li]["addr_mean"][t] = float(aa.mean().item())
                acc[li]["addr_p10"][t], acc[li]["addr_p50"][t], acc[li]["addr_p90"][t] = aq
                acc[li]["addr_max_mean"][t] = float(addr.max(-1).values.mean().item())
                acc[li]["w_mean"][t] = float(ww.mean().item())
                acc[li]["w_p10"][t], acc[li]["w_p25"][t], acc[li]["w_p50"][t], acc[li]["w_p75"][t], acc[li]["w_p90"][t] = wq
                acc[li]["w_min"][t] = float(ww.min().item())
                acc[li]["w_max"][t] = float(ww.max().item())
                acc[li]["inv_w_mean"][t] = float(inv_w.mean().item())
                acc[li]["inv_w_median"][t] = float(1.0 / max(wq[2], 1e-8))

                regs = cache["regs"]  # (B, K, D), post-write
                rmean_d = regs.mean(dim=1, keepdim=True)
                reg_var = ((regs - rmean_d) ** 2).mean(dim=1).mean().item()
                rmean_k = regs.mean(dim=-1, keepdim=True)
                coord_var = ((regs - rmean_k) ** 2).mean(dim=-1).mean().item()
                msq = (regs ** 2).mean().item()
                acc[li]["reg_var"][t] = float(reg_var)
                acc[li]["coord_var"][t] = float(coord_var)
                acc[li]["reg_var_norm"][t] = float(reg_var / (msq + EPS))
                acc[li]["coord_var_norm"][t] = float(coord_var / (msq + EPS))
                acc[li]["var_ratio"][t] = float((reg_var + EPS) / (coord_var + EPS))

    for h in handles:
        h.remove()

    if do_memory:
        for li in range(L):
            wl = w_hist[li]
            half_all, half_cross, half_frac = memory_curves(wl, 0.5)
            elife_all, elife_cross, elife_frac = memory_curves(wl, math.exp(-1.0))
            acc[li]["half_life_mean_all"] = half_all
            acc[li]["half_life_mean_crossed"] = half_cross
            acc[li]["half_life_crossed_frac"] = half_frac
            acc[li]["elife_mean_all"] = elife_all
            acc[li]["elife_mean_crossed"] = elife_cross
            acc[li]["elife_crossed_frac"] = elife_frac
            del wl
        del w_hist

    # Layer-mean curves for all metrics; None-aware for crossing means.
    layer_mean = {}
    for k in METRICS:
        out = []
        for t in range(T):
            vals = [acc[li][k][t] for li in range(L) if acc[li][k][t] is not None]
            out.append(sum(vals) / len(vals) if vals else None)
        layer_mean[k] = out
    return {
        "layers": {str(li): acc[li] for li in range(L)},
        "layer_mean": layer_mean,
        "wall_s": time.time() - t0,
    }, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farm", default=r"D:\entropyguard-audit\work\ledgered-attention-farm")
    ap.add_argument("--out-dir", default=r"D:\entropyguard-audit\work\ledgered-attention-farm\results\phase14_paper_v04")
    ap.add_argument("--soft-json", default=str(REPO / "paper" / "soft_register_curves.json"))
    ap.add_argument("--length", type=int, default=96)
    ap.add_argument("--max-batch", type=int, default=1024)
    ap.add_argument("--tags", default="T32,T96")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    farm = Path(args.farm)
    ev = torch.load(farm / "results/phase11_exp1_passk/eval_set.pt", map_location="cpu", weights_only=False)
    g = ev[str(args.length)]["g"][: args.max_batch]
    print("eval batch", tuple(g.shape), flush=True)

    roots = {
        "T32": farm / "results/phase11_exp1_passk/checkpoints",
        "T96": farm / "results/phase13_exp1_train96/checkpoints",
    }
    tags = [s.strip() for s in args.tags.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    soft = {}
    sp = Path(args.soft_json)
    if sp.exists():
        soft = json.loads(sp.read_text(encoding="utf-8"))

    out = {
        "meta": {
            "length": args.length,
            "batch": int(g.shape[0]),
            "eval_set": "PHASE11 fixed eval_set.pt",
            "checkpoint_hash_check": "checkpoint_hash_check.json (all_ok=true)",
            "read_order": "read-before-write: step reads regs from previous position, then writes",
            "state_alignment": "register statistics use post-write state at position t",
            "quantile_subsample_max": QUANTILE_MAX_ELEMS,
            "metrics": METRICS,
        },
        "runs": {},
    }
    selft = {"read_H": 0.0, "read_Hnorm": 0.0, "read_max": 0.0, "missing": []}
    for tag in tags:
        for seed in seeds:
            name = f"exp1__ledger_seed{seed}.pt"
            path = roots[tag] / name
            res, cfg = metrics_one(path, g, do_memory=not args.no_memory)
            key = f"{tag}_seed{seed}"
            out["runs"][key] = {
                "train_len": 32 if tag == "T32" else 96,
                "seed": seed,
                "config": {
                    "d_model": cfg.d_model,
                    "n_layers": cfg.n_layers,
                    "n_registers": cfg.n_registers,
                    "cand_bounds": cfg.cand_bounds,
                    "write_input": cfg.write_input,
                },
                **res,
            }
            # Self-check against existing soft-register curves (layer mean).
            if key in soft.get("runs", {}):
                for mk in ("read_H", "read_Hnorm", "read_max"):
                    ref = soft["runs"][key][mk]
                    cur = res["layer_mean"][mk]
                    dmax = max(abs(float(a) - float(b)) for a, b in zip(cur, ref))
                    selft[mk] = max(selft[mk], dmax)
            else:
                selft["missing"].append(key)
            print(tag, seed, f"wall={res['wall_s']:.1f}s",
                  "readH0=", round(res["layer_mean"]["read_H"][0], 4),
                  "w_mean_mid=", round(res["layer_mean"]["w_mean"][48], 4),
                  "half_mid=", res["layer_mean"]["half_life_mean_all"][48],
                  flush=True)

    selft["passed"] = bool(
        selft["read_H"] < 1e-5 and selft["read_Hnorm"] < 1e-5 and selft["read_max"] < 1e-5
    )
    out["self_check_against_soft_register_curves"] = selft
    (out_dir / "phase14_diagnostics_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (out_dir / "self_check_read_metrics.json").write_text(json.dumps(selft, indent=2), encoding="utf-8")
    print("self-check max abs diffs:", {k: selft[k] for k in ("read_H", "read_Hnorm", "read_max")},
          "passed=", selft["passed"], flush=True)
    print("wrote", out_dir / "phase14_diagnostics_raw.json", flush=True)


if __name__ == "__main__":
    main()