#!/usr/bin/env python3
"""
Fig 1: GJM prior gain phase transition.
Publication-quality figure for Acta Astronautica / AST.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import csv, glob

# ── Publication style ──
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "legend.frameon": False,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "text.usetex": False,
})

OUTDIR = "analysis/figures"

def save_pub(fig, name):
    fig.savefig(f"{OUTDIR}/{name}.svg", bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{name}.tiff", dpi=600, bbox_inches="tight")

# ── Palette: restrained academic ──
C_DATA    = "#2c3e50"   # dark blue-gray for data
C_THRESH  = "#27ae60"   # green for threshold lines
C_ANNOTATE = "#c0392b"  # red for phase transition marker
C_BAR     = "#3498db"   # light blue for bar
C_HOLD    = "#e67e22"   # orange for hold rate

# ═══════════════════════════════════════════════════════════════
# Load gain sweep data
# ═══════════════════════════════════════════════════════════════

data_dir = "runs/stage1_v7_prior_only_diag_paper"
files = sorted(glob.glob(f"{data_dir}/prior_only_goal_gain*.csv"))

results = {}  # gain -> list of terminal metrics
for f in files:
    gain = float(f.split("gain")[1].split("_")[0])
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
        last = {k: float(v) for k, v in rows[-1].items()}
        if gain not in results:
            results[gain] = []
        results[gain].append(last)

gains = np.array(sorted(results.keys()))
d_means = np.array([np.mean([m["d_mean"] for m in results[g]]) for g in gains])
d_stds  = np.array([np.std([m["d_mean"] for m in results[g]]) for g in gains])
e1_means = np.array([np.mean([m["e1"] for m in results[g]]) for g in gains])
e1_stds  = np.array([np.std([m["e1"] for m in results[g]]) for g in gains])
base_means = np.array([np.mean([m["base_drift"] for m in results[g]]) for g in gains])
hold_means = np.array([np.mean([m["success_hold_docking_relaxed"] for m in results[g]]) for g in gains])

# ═══════════════════════════════════════════════════════════════
# FIGURE 1
# ═══════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(7.2, 2.6))  # 183mm × 66mm

# ── Panel (a): Position error — HERO ──
ax = fig.add_subplot(1, 3, 1)
ax.errorbar(gains, d_means, yerr=d_stds,
            fmt="o", color=C_DATA, ms=4.5, linewidth=1.0,
            capsize=2.5, capthick=0.6, elinewidth=0.6,
            markeredgecolor="white", markeredgewidth=0.4,
            zorder=3)
ax.axhline(y=0.10, color=C_THRESH, linestyle="--", linewidth=0.8,
           alpha=0.8)
ax.text(0.35, 0.125, r"$d_{dock}=0.10\,\mathrm{m}$", color=C_THRESH,
        fontsize=5.5, va="bottom")
ax.axvline(x=2.0, color=C_ANNOTATE, linestyle=":", linewidth=0.7, alpha=0.4)
# Phase transition annotation
ax.annotate("Phase\ntransition\nat $K_G=2.0$",
            xy=(2.0, 0.087), xytext=(2.6, 0.4),
            fontsize=5.5, color=C_ANNOTATE, ha="center",
            arrowprops=dict(arrowstyle="->", color=C_ANNOTATE,
                          lw=0.6, connectionstyle="arc3,rad=-0.15"),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                     edgecolor=C_ANNOTATE, alpha=0.7, linewidth=0.4))

ax.set_xlabel("GJM gain $K_G$")
ax.set_ylabel("Position error $\\bar{d}$ (m)")
ax.set_title("a  End-effector distance", loc="left", fontweight="bold", pad=3)
ax.set_ylim(-0.05, 1.85)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax.grid(True, alpha=0.25, linewidth=0.4)

# ── Panel (b): Orientation error ──
ax = fig.add_subplot(1, 3, 2)
ax.errorbar(gains, e1_means, yerr=e1_stds,
            fmt="s", color=C_DATA, ms=4.5, linewidth=1.0,
            capsize=2.5, capthick=0.6, elinewidth=0.6,
            markeredgecolor="white", markeredgewidth=0.4,
            zorder=3)
ax.axhline(y=0.20, color=C_THRESH, linestyle="--", linewidth=0.8,
           alpha=0.8)
ax.text(0.35, 0.22, r"$e_{\theta}=0.20\,\mathrm{rad}$", color=C_THRESH,
        fontsize=5.5, va="bottom")
ax.axvline(x=2.0, color=C_ANNOTATE, linestyle=":", linewidth=0.7, alpha=0.4)

ax.set_xlabel("GJM gain $K_G$")
ax.set_ylabel("Orientation error $e_1$ (rad)")
ax.set_title("b  Orientation error", loc="left", fontweight="bold", pad=3)
ax.set_ylim(-0.05, 1.0)
ax.grid(True, alpha=0.25, linewidth=0.4)

# ── Panel (c): Base drift + hold rate ──
ax = fig.add_subplot(1, 3, 3)
# Bar for base drift
bars = ax.bar(gains - 0.12, base_means, width=0.24,
              color="#95a5a6", alpha=0.55, edgecolor="white", linewidth=0.3,
              label="Base drift (m)", zorder=2)
# Scatter for hold rate
ax.scatter(gains + 0.12, hold_means, marker="D", s=24, color=C_HOLD,
           edgecolors="white", linewidth=0.4, zorder=4,
           label="Hold docking rate")
ax.axvline(x=2.0, color=C_ANNOTATE, linestyle=":", linewidth=0.7, alpha=0.4)

ax.set_xlabel("GJM gain $K_G$")
ax.set_ylabel("Base drift (m)")
ax.set_title("c  Base disturbance & hold success", loc="left", fontweight="bold", pad=3)
ax.legend(loc="upper left", fontsize=5.5, handlelength=1.0)
ax.set_ylim(0, 1.6)
ax.grid(True, alpha=0.25, linewidth=0.4, axis="y")

plt.subplots_adjust(wspace=0.35)
save_pub(fig, "fig1_pub_gjm_gain_transition")
print(f"Saved {OUTDIR}/fig1_pub_gjm_gain_transition.{{svg,pdf,tiff}}")
plt.close()

print("Fig 1 done.")
