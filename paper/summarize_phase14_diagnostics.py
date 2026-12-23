"""Summarize PHASE14 zero-training diagnostics across 10 seeds.

Reads phase14_diagnostics_raw.json (per-run, per-layer, per-position) and writes
seed means with 95% t-CIs (df=9, t=2.262157) for layer-mean and per-layer curves,
plus a long-format CSV for plotting/reference.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import torch

REPO = Path(r"D:\entropyguard-audit\work\ledgered-attention-repo")
TCRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
         6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262157}
METRICS = None


def stat_curves(seed_arrays):
    """seed_arrays: list of length-T lists (may contain None); return mean/CI."""
    n_t = len(seed_arrays[0])
    mean, lo, hi, n = [], [], [], []
    for t in range(n_t):
        vals = [float(a[t]) for a in seed_arrays if a[t] is not None]
        if vals:
            m = sum(vals) / len(vals)
            mean.append(m)
            n.append(len(vals))
            if len(vals) >= 2:
                var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
                half = TCRIT.get(len(vals), 2.262157) * math.sqrt(var / len(vals))
                lo.append(m - half)
                hi.append(m + half)
            else:
                lo.append(m)
                hi.append(m)
        else:
            mean.append(None)
            lo.append(None)
            hi.append(None)
            n.append(0)
    return {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=r"D:\entropyguard-audit\work\ledgered-attention-farm\results\phase14_paper_v04\phase14_diagnostics_raw.json")
    ap.add_argument("--out-dir", default=r"D:\entropyguard-audit\work\ledgered-attention-farm\results\phase14_paper_v04")
    args = ap.parse_args()
    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    metrics = raw["meta"]["metrics"]
    out_dir = Path(args.out_dir)
    summary = {
        "meta": {
            "source": "phase14_diagnostics_raw.json",
            "t95_df9": 2.262157,
            "units": "seed mean over 10 seeds; CI is mean +/- t(0.975,9)*s/sqrt(10); per-run values already batch- and layer-averaged where noted",
            "layer_mean": "mean across the 3 layers of each run, then across seeds",
            "by_layer": "per-layer seed mean and CI",
            "state_alignment": "post-write register state at position t; read at t uses state from t-1",
        },
        "layer_mean": {},
        "by_layer": {},
    }
    rows = []
    for tag, train_len in (("T32", 32), ("T96", 96)):
        run_keys = [f"{tag}_seed{s}" for s in range(10) if f"{tag}_seed{s}" in raw["runs"]]
        summary["layer_mean"][str(train_len)] = {}
        summary["by_layer"][str(train_len)] = {}
        for mk in metrics:
            arrs = [raw["runs"][rk]["layer_mean"][mk] for rk in run_keys]
            st = stat_curves(arrs)
            summary["layer_mean"][str(train_len)][mk] = st
            for t in range(len(st["mean"])):
                if st["mean"][t] is not None:
                    rows.append([train_len, "layer_mean", mk, t,
                                 round(st["mean"][t], 8),
                                 round(st["ci_lo"][t], 8),
                                 round(st["ci_hi"][t], 8), st["n"][t]])
        n_layers = len(raw["runs"][run_keys[0]]["layers"])
        for li in range(n_layers):
            summary["by_layer"][str(train_len)][str(li)] = {}
            for mk in metrics:
                arrs = [raw["runs"][rk]["layers"][str(li)][mk] for rk in run_keys]
                st = stat_curves(arrs)
                summary["by_layer"][str(train_len)][str(li)][mk] = st
                for t in range(len(st["mean"])):
                    if st["mean"][t] is not None:
                        rows.append([train_len, f"layer{li}", mk, t,
                                     round(st["mean"][t], 8),
                                     round(st["ci_lo"][t], 8),
                                     round(st["ci_hi"][t], 8), st["n"][t]])

    # Selected-position table for quick reading.
    sel_t = [0, 4, 8, 15, 21, 32, 48, 64, 80, 95]
    key_metrics = ["gate_mean", "gate_p50", "addr_mean", "addr_p50", "addr_max_mean",
                   "w_mean", "w_p50", "w_p90", "inv_w_mean", "inv_w_median",
                   "half_life_mean_all", "half_life_mean_crossed", "half_life_crossed_frac",
                   "elife_mean_all", "elife_crossed_frac",
                   "reg_var", "coord_var", "reg_var_norm", "coord_var_norm", "var_ratio"]
    summary["selected_positions"] = {}
    for train_len in ("32", "96"):
        summary["selected_positions"][train_len] = {}
        for mk in key_metrics:
            st = summary["layer_mean"][train_len][mk]
            summary["selected_positions"][train_len][mk] = {
                str(t): {"mean": st["mean"][t], "ci_lo": st["ci_lo"][t], "ci_hi": st["ci_hi"][t]}
                for t in sel_t
            }
    (out_dir / "phase14_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    with (out_dir / "phase14_position_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train_len", "curve", "metric", "t", "mean", "ci_lo", "ci_hi", "n"])
        w.writerows(rows)
    print("wrote", out_dir / "phase14_diagnostics_summary.json")
    print("wrote", out_dir / "phase14_position_curves.csv", len(rows), "rows")


if __name__ == "__main__":
    main()