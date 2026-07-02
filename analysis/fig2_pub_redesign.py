#!/usr/bin/env python3
"""
Fig 2: Off-policy SAC capacity boundary in free-floating docking.
Clean, human-readable figure. No raw training curves.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6, "axes.spines.right": False,
    "axes.spines.top": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "legend.frameon": False, "figure.dpi": 600,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

OUTDIR = "/workspace/backup/spacerobot/analysis/figures"

def save_pub(fig, name):
    fig.savefig(f"{OUTDIR}/{name}.svg", bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{name}.pdf", bbox_inches="tight")

# ── Palette ──
C_FF = "#c0392b"   # free-floating = red (failure)
C_FB = "#27ae60"   # fixed-base = green (success)
C_GRAY = "#95a5a6"
C_DARK = "#2c3e50"

# ── Data: SAC performance ladder ──
# [configuration, entered_docking%, hold_docking%, overall_SR%]
configs = [
    "SAC\nbasic",
    "SAC\n+prior",
    "SAC\n+entropy",
    "SAC\n+prior+reg",
    "Prior\nonly",
]
entered  = [0, 0, 0, 100, 70]
hold     = [0, 0, 0, 39, 10]
overall  = [0, 0, 0, 0, 10]

x = np.arange(len(configs))
width = 0.25

# ═══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(7.2, 2.8))

# ── Panel (a): Performance ladder ──
ax = fig.add_subplot(1, 2, 1)
b1 = ax.bar(x - width, entered, width, color="#3498db", alpha=0.75,
            edgecolor="white", linewidth=0.3, label="Entered docking zone")
b2 = ax.bar(x, hold, width, color="#e67e22", alpha=0.75,
            edgecolor="white", linewidth=0.3, label="Sustained hold")
b3 = ax.bar(x + width, overall, width, color=C_FF, alpha=0.85,
            edgecolor="white", linewidth=0.3, label="Overall success")

# Annotate the gap
ax.annotate("Enters but\ncannot hold", xy=(3, 100), xytext=(3.8, 90),
            fontsize=5.5, color=C_DARK, ha="left",
            arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.5))
ax.annotate("Capacity ceiling:\nSR ≤ 10%", xy=(4.25, 10), xytext=(3.8, 30),
            fontsize=5.5, color=C_FF, ha="left",
            arrowprops=dict(arrowstyle="->", color=C_FF, lw=0.5),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8,
                     edgecolor=C_FF, linewidth=0.4))

ax.set_xticks(x)
ax.set_xticklabels(configs)
ax.set_ylabel("Rate (%)")
ax.set_title("a  SAC performance boundary", loc="left", fontweight="bold", pad=3)
ax.legend(loc="upper right", fontsize=5.5)
ax.set_ylim(0, 115)
ax.grid(True, alpha=0.2, linewidth=0.4, axis="y")

# ── Panel (b): GJM condition number — narrow feasible region ──
ax = fig.add_subplot(1, 2, 2)
categories = ["Fixed-base\ntypical", "Free-floating\narm 0", "Free-floating\narm 1"]
cond_values = [15, 890, 1749]
colors = [C_FB, C_GRAY, C_FF]

bars = ax.bar(categories, cond_values, color=colors, alpha=0.75,
              edgecolor="white", linewidth=0.3, width=0.5)
ax.set_ylabel("GJM condition number $\\kappa(J)$")
ax.set_title("b  Feasible region width", loc="left", fontweight="bold", pad=3)
ax.set_yscale("log")
ax.grid(True, alpha=0.2, linewidth=0.4, axis="y")

# Annotate the gap
ax.annotate(f"$\\times${cond_values[2]/cond_values[0]:.0f} narrower\nthan fixed-base",
            xy=(2, 1749), xytext=(1.5, 3000),
            fontsize=6, color=C_FF, ha="center",
            arrowprops=dict(arrowstyle="->", color=C_FF, lw=0.5),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8,
                     edgecolor=C_FF, linewidth=0.4))

# Value labels on bars
for i, (bar, val) in enumerate(zip(bars, cond_values)):
    ax.text(bar.get_x() + bar.get_width()/2, val + val*0.15,
            str(val), ha="center", fontsize=6.5, fontweight="bold")

plt.subplots_adjust(wspace=0.35)
save_pub(fig, "fig2_pub_sac_capacity_boundary")
print(f"Saved {OUTDIR}/fig2_pub_sac_capacity_boundary.{{svg,pdf}}")
plt.close()

print("Fig 2 done.")
