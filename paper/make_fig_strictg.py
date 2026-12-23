"""Build the strict G-Pass@k vs position figure and mG integration-interval
sensitivity numbers from the archived PHASE12/PHASE13 per-seed NPZ arrays.

Usage:
  python paper/make_fig_strictg.py \
    --phase12-dir .../results/phase12_exp1_gpassk/per_config \
    --phase13-dir .../results/phase13_exp1_train96/per_config \
    --curve-csv .../results/phase13_exp1_train96/comparison_position_curves.csv \
    --out-pdf paper/fig_strict_g_vs_t.pdf \
    --out-json paper/mg_interval_sensitivity.json
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T95_9 = 2.262157
TAU = np.round(0.50 + 0.01 * np.arange(51), 2)
# Index 0 is the tau_small self-check; tau=1.0 is index 51.
IDX_FULL = slice(1, 52)
IDX_HI = slice(31, 52)  # tau in [0.80, 1.00]
TAU_HI = TAU[TAU >= 0.8 - 1e-9]


def load_seed_curves(directory, model):
    rows = []
    for seed in range(10):
        p = Path(directory) / f"exp1__{model}_seed{seed}.npz"
        z = np.load(p)
        g = z["T96_g_per_position"]
        # temperature index 0 = 1.0; K index 3 = 8; tau index 51 = 1.0.
        rows.append(g[0, 3, 51, :].astype(float))
    return np.stack(rows)


def mean_ci(a):
    mean = a.mean(axis=0)
    half = T95_9 * a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
    return mean, half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase12-dir", required=True)
    ap.add_argument("--phase13-dir", required=True)
    ap.add_argument("--curve-csv", required=True)
    ap.add_argument("--out-pdf", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    # Majority baseline as a function of t at T=96.
    baseline = {}
    with open(args.curve_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == "ledger" and r["T"] == "96" and r["temperature"] == "1.0" and r["K"] == "8":
                baseline[int(r["t"])] = float(r["majority_baseline"])
    majority = np.array([baseline[t] for t in range(96)])

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
    for ax, model, title in zip(
        axes, ["ledger", "transformer"],
        ["Ledgered attention (197,008 params)", "Transformer (420,152 params)"]
    ):
        y32 = load_seed_curves(args.phase12_dir, model)
        y96 = load_seed_curves(args.phase13_dir, model)
        m32, h32 = mean_ci(y32)
        m96, h96 = mean_ci(y96)
        x = np.arange(96)
        ax.plot(x, m32, color="#1f77b4", lw=1.6, label=r"$T_{\mathrm{train}}=32$")
        ax.fill_between(x, m32 - h32, m32 + h32, color="#1f77b4", alpha=0.18, lw=0)
        ax.plot(x, m96, color="#d62728", lw=1.6, ls="--", label=r"$T_{\mathrm{train}}=96$")
        ax.fill_between(x, m96 - h96, m96 + h96, color="#d62728", alpha=0.18, lw=0)
        ax.plot(x, majority, color="0.35", lw=1.1, ls=":", label="Majority baseline")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("position $t$")
        ax.set_xlim(0, 95)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel(r"strict G-Pass@$k$ ($k=8$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.04), fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(args.out_pdf, bbox_inches="tight")
    plt.close(fig)

    # mG integration-interval sensitivity for T_train=96, T_eval=96, temp 1.0, K=128.
    sens = {}
    for model in ["ledger", "transformer"]:
        per_seed = {
            "t0_full": [], "t0_hi": [],
            "t1_full": [], "t1_hi": [],
            "last_full": [], "last_hi": [],
            "whole_full": [], "whole_hi": [],
        }
        for seed in range(10):
            z = np.load(Path(args.phase13_dir) / f"exp1__{model}_seed{seed}.npz")
            g = z["T96_g_per_position"]  # [temp, K, tau, t]
            w = z["T96_g_whole_sequence"]  # [temp, K, tau]
            # temp index 0 = 1.0; K index 7 = 128.
            per_seed["t0_full"].append(2 * np.trapezoid(g[0, 7, IDX_FULL, 0], x=TAU))
            per_seed["t0_hi"].append(2 * np.trapezoid(g[0, 7, IDX_HI, 0], x=TAU_HI))
            per_seed["t1_full"].append(2 * np.trapezoid(g[0, 7, IDX_FULL, 1], x=TAU))
            per_seed["t1_hi"].append(2 * np.trapezoid(g[0, 7, IDX_HI, 1], x=TAU_HI))
            per_seed["last_full"].append(2 * np.trapezoid(g[0, 7, IDX_FULL, -1], x=TAU))
            per_seed["last_hi"].append(2 * np.trapezoid(g[0, 7, IDX_HI, -1], x=TAU_HI))
            per_seed["whole_full"].append(2 * np.trapezoid(w[0, 7, IDX_FULL], x=TAU))
            per_seed["whole_hi"].append(2 * np.trapezoid(w[0, 7, IDX_HI], x=TAU_HI))
        sens[model] = {}
        for key, vals in per_seed.items():
            a = np.array(vals)
            sens[model][key] = {
                "mean": float(a.mean()),
                "ci95_half": float(T95_9 * a.std(ddof=1) / np.sqrt(len(a))),
            }
    Path(args.out_json).write_text(json.dumps(sens, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()