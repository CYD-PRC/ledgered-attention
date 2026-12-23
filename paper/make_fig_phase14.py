"""Plot PHASE14 zero-training diagnostics from phase14_diagnostics_summary.json.

Four panels: (a) write contraction w_{k,d} mean and median; (b) effective
backward memory to 1/2 and 1/e; (c) normalized cross-register and
cross-coordinate register-state variance; (d) their ratio. Lines are 10-seed
means, shaded bands 95% t-CI.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T95_9 = 2.262157
COLORS = {"32": "#1f77b4", "96": "#d62728"}
LINES = {"32": "-", "96": "--"}
LABELS = {"32": r"$T_{\mathrm{train}}=32$", "96": r"$T_{\mathrm{train}}=96$"}


def get(d, tl, mk):
    s = d["layer_mean"][tl][mk]
    return (np.array([np.nan if v is None else v for v in s["mean"]], dtype=float),
            np.array([np.nan if v is None else v for v in s["ci_lo"]], dtype=float),
            np.array([np.nan if v is None else v for v in s["ci_hi"]], dtype=float))


def band(ax, x, m, lo, hi, color, ls, label=None, lw=1.4, alpha=0.14):
    ax.plot(x, m, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=r"D:\entropyguard-audit\work\ledgered-attention-farm\results\phase14_paper_v04\phase14_diagnostics_summary.json")
    ap.add_argument("--out-pdf", default=r"D:\entropyguard-audit\work\ledgered-attention-repo\paper\fig_phase14_diagnostics.pdf")
    args = ap.parse_args()
    d = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    x = np.arange(96)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.6))
    ax = axes[0, 0]
    for tl in ("32", "96"):
        m, lo, hi = get(d, tl, "w_mean")
        band(ax, x, m, lo, hi, COLORS[tl], LINES[tl], LABELS[tl])
        m2, lo2, hi2 = get(d, tl, "w_p50")
        ax.plot(x, m2, color=COLORS[tl], ls=LINES[tl], lw=1.0, alpha=0.75)
    ax.set_title(r"(a) write contraction $w_{k,d}=a_k g_d$: mean (thick) and median (thin)", fontsize=8.5)
    ax.set_ylabel(r"$w_{k,d}$", fontsize=8.2)

    ax = axes[0, 1]
    for tl in ("32", "96"):
        m, lo, hi = get(d, tl, "half_life_mean_all")
        band(ax, x, m, lo, hi, COLORS[tl], LINES[tl], LABELS[tl] + r" half-life")
        m2, lo2, hi2 = get(d, tl, "elife_mean_all")
        ax.plot(x, m2, color=COLORS[tl], ls=LINES[tl], lw=1.0, alpha=0.75)
    ax.set_title(r"(b) backward memory: to $1/2$ (thick) and $1/e$ (thin)", fontsize=8.5)
    ax.set_ylabel("backward steps", fontsize=8.2)

    ax = axes[1, 0]
    for tl in ("32", "96"):
        m, lo, hi = get(d, tl, "reg_var_norm")
        band(ax, x, m, lo, hi, COLORS[tl], LINES[tl], LABELS[tl] + r" across registers")
        m2, lo2, hi2 = get(d, tl, "coord_var_norm")
        ax.plot(x, m2, color=COLORS[tl], ls=LINES[tl], lw=1.0, alpha=0.75)
    ax.set_title(r"(c) normalized register-state variance: registers (thick) vs coordinates (thin)", fontsize=8.5)
    ax.set_ylabel(r"variance / mean square", fontsize=8.2)

    ax = axes[1, 1]
    for tl in ("32", "96"):
        m, lo, hi = get(d, tl, "var_ratio")
        band(ax, x, m, lo, hi, COLORS[tl], LINES[tl], LABELS[tl])
    ax.set_yscale("log")
    ax.set_title(r"(d) cross-register / cross-coordinate variance ratio", fontsize=8.5)
    ax.set_ylabel("ratio", fontsize=8.2)

    for ax in axes.ravel():
        ax.set_xlim(0, 95)
        ax.set_xlabel("position $t$", fontsize=8.2)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.4, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(args.out_pdf, bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out_pdf)


if __name__ == "__main__":
    main()