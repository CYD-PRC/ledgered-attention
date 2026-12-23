"""Build the soft-register diagnostic figure from soft_register_curves.json.

Three panels: read max weight, write normalized address entropy, and normalized
L1 distance of register states to the nearest coordinate one-hot (0 = one-hot,
2 = opposite L1 sphere). Lines are means over 10 seeds with 95% t-CI bands.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

T95_9 = 2.262157


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out-pdf", required=True)
    args = ap.parse_args()
    d = json.loads(Path(args.json).read_text(encoding="utf-8"))
    x = np.arange(96)
    panels = [
        ("read_max", r"read max weight $\max_k p_{t,k}$", (0.0, 0.62)),
        ("write_Hnorm", r"write address entropy $H(a_t)/\log_2 K$", (0.4, 0.9)),
        ("reg_norm_l1", r"register concentration deficit", (1.90, 1.97)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.7))
    for ax, (key, ylabel, ylim) in zip(axes, panels):
        for tag, color, ls, label in [
            ("T32", "#1f77b4", "-", r"$T_{\mathrm{train}}=32$"),
            ("T96", "#d62728", "--", r"$T_{\mathrm{train}}=96$"),
        ]:
            a = np.array([d["runs"][f"{tag}_seed{s}"][key] for s in range(10)], dtype=float)
            mean = a.mean(0)
            half = T95_9 * a.std(0, ddof=1) / np.sqrt(a.shape[0])
            ax.plot(x, mean, color=color, lw=1.5, ls=ls, label=label)
            ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.16, lw=0)
        ax.axvline(7, color="#1f77b4", ls=":", lw=0.9, alpha=0.55)
        ax.axvline(5, color="#d62728", ls=":", lw=0.9, alpha=0.55)
        ax.set_xlim(0, 95)
        ax.set_ylim(*ylim)
        ax.set_xlabel("position $t$")
        ax.set_ylabel(ylabel, fontsize=8.2)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.03), fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(args.out_pdf, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()