"""Per-seed cliff diagnostics from archived PHASE12/PHASE13 per-seed NPZ arrays.

For each seed, temperature, model, and training length, define the per-seed
cliff as the latest position t where that seed's metric exceeds the
position-wise majority baseline.  This is the per-seed analogue of the
cross-seed CI test used in Table 8 of the paper.

Outputs a JSON summary with per-seed boundaries and min/max/median ranges,
both at K=8 and as the max over K in {8,16,32,64,128}.

Usage:
  python paper/analyze_per_seed_cliffs.py \
    --phase12-dir .../sampling_inputs/phase12 \
    --phase13-dir .../sampling_inputs/phase13 \
    --curve-csv .../sampling_inputs/comparison_position_curves.csv \
    --out-json paper/per_seed_cliffs.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

TEMPERATURES = [1.0, 0.7, 1.5]
K_LIST = [1, 8, 16, 32, 64, 128]
K_GE8_INDICES = [1, 2, 3, 4, 5]  # K = 8,16,32,64,128
TAU = np.round(0.50 + 0.01 * np.arange(51), 2)
IDX_FULL = slice(1, 52)  # exclude tau_small self-check


def load_baseline(csv_path):
    baseline = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["T"] != "96":
                continue
            t = int(r["t"])
            baseline[(r["temperature"], int(r["K"]), t)] = float(r["majority_baseline"])
    return baseline


def baseline_curve(baseline, temp, k):
    return np.array([baseline[(f"{temp:.1f}", k, t)] for t in range(96)])


def load_per_seed(directory, model, seed):
    p = Path(directory) / f"exp1__{model}_seed{seed}.npz"
    z = np.load(p)
    return z["T96_g_per_position"].astype(float)  # [temp, K, tau, t]


def latest_above(metric, base):
    idx = np.where(metric > base)[0]
    return int(idx[-1]) if len(idx) else -1


def summarize(values):
    a = np.asarray(values, dtype=int)
    return {
        "values": [int(v) for v in a],
        "min": int(a.min()),
        "max": int(a.max()),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase12-dir", required=True)
    ap.add_argument("--phase13-dir", required=True)
    ap.add_argument("--curve-csv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    baseline = load_baseline(args.curve_csv)
    out = {"temperatures": TEMPERATURES, "K_list": K_LIST, "results": {}}

    for train_name, directory in [("train32", args.phase12_dir), ("train96", args.phase13_dir)]:
        out["results"][train_name] = {}
        for model in ["ledger", "transformer"]:
            out["results"][train_name][model] = {}
            seeds = [load_per_seed(directory, model, s) for s in range(10)]
            for ti, temp in enumerate(TEMPERATURES):
                base8 = baseline_curve(baseline, temp, 8)
                key = f"{temp:.1f}"
                out["results"][train_name][model][key] = {}
                # K=8 boundaries
                strict8 = []
                mg8 = []
                for g in seeds:
                    strict = g[ti, 1, 51, :]
                    mg = 2 * np.trapezoid(g[ti, 1, IDX_FULL, :], x=TAU, axis=0)
                    strict8.append(latest_above(strict, base8))
                    mg8.append(latest_above(mg, base8))
                out["results"][train_name][model][key]["k8"] = {
                    "strict_g": summarize(strict8),
                    "mg": summarize(mg8),
                }
                # K>=8: per seed, take max boundary over K in {8,16,32,64,128}
                strict_ge8 = []
                mg_ge8 = []
                for g in seeds:
                    s_bounds = []
                    m_bounds = []
                    for ki in K_GE8_INDICES:
                        k = K_LIST[ki]
                        base = baseline_curve(baseline, temp, k)
                        s_bounds.append(latest_above(g[ti, ki, 51, :], base))
                        m = 2 * np.trapezoid(g[ti, ki, IDX_FULL, :], x=TAU, axis=0)
                        m_bounds.append(latest_above(m, base))
                    strict_ge8.append(max(s_bounds))
                    mg_ge8.append(max(m_bounds))
                out["results"][train_name][model][key]["k_ge8"] = {
                    "strict_g": summarize(strict_ge8),
                    "mg": summarize(mg_ge8),
                }

    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for train_name in ["train32", "train96"]:
        for model in ["ledger", "transformer"]:
            for temp in ["1.0", "0.7", "1.5"]:
                d = out["results"][train_name][model][temp]
                s = d["k8"]["strict_g"]
                m = d["k8"]["mg"]
                s8 = d["k_ge8"]["strict_g"]
                print(train_name, model, temp,
                      f"K8 strict {s['min']}..{s['max']} (med {s['median']:.1f})",
                      f"mG {m['min']}..{m['max']} (med {m['median']:.1f})",
                      f"K>=8 strict {s8['min']}..{s8['max']}",
                      f"mG {d['k_ge8']['mg']['min']}..{d['k_ge8']['mg']['max']}")


if __name__ == "__main__":
    main()