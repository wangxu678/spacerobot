#!/usr/bin/env python3
"""
Fig 2: Off-policy SAC failure diagnostic in free-floating docking.
Publication-quality figure for Acta Astronautica / AST.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import json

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

# ── Palette ──
C_M1  = "#c0392b"  # SAC baseline — red (failure)
C_M2  = "#2980b9"  # SAC + prior — blue (improved but still fails)
C_REF = "#7f8c8d"  # gray for reference lines
C_ANN = "#e67e22"  # orange for annotations

# ═══════════════════════════════════════════════════════════════
# Load extracted data
# ═══════════════════════════════════════════════════════════════

def load_json(path):
    with open(path) as f:
        return json.load(f)

def get_series(data, tag):
    pts = data.get(tag, [])
    if not pts: return np.array([]), np.array([])
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

m1 = load_json("runs/extracted_reach_M1.json")
m2 = load_json("runs/extracted_reach_M2.json")

def downsample(steps, vals, n=2000):
    if len(steps) <= n: return steps, vals
    idx = np.linspace(0, len(steps)-1, n).astype(int)
    return steps[idx], vals[idx]

# ═══════════════════════════════════════════════════════════════
# FIGURE 2: 2×2 grid
# ═══════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(7.2, 5.5))  # 183mm × 140mm

# ── Panel (a): Loss_Q — HERO ──
ax = fig.add_subplot(2, 2, 1)
for label, data, color, ls in [
    ("SAC baseline", m1, C_M1, "-"),
    ("SAC + GJM prior", m2, C_M2, "-"),
]:
    steps, vals = get_series(data, "Loss_Q")
    if len(steps) > 0:
        window = max(1, len(vals)//150)
        smooth = np.convolve(vals, np.ones(window)/window, mode="valid")
        smooth_steps = steps[window-1:]
        sx, sy = downsample(smooth_steps, smooth, 1500)
        ax.plot(sx/1000, sy, color=color, linestyle=ls, linewidth=0.7,
                alpha=0.85, label=label)

ax.axhline(y=10, color=C_REF, linestyle="--", linewidth=0.6, alpha=0.6)
ax.text(5, 12, "Stable Q-loss ~10", color=C_REF, fontsize=5.5, va="bottom")

ax.set_xlabel("Training steps ($\\times 10^3$)")
ax.set_ylabel("$\\mathcal{L}_Q$")
ax.set_title("a  Q-loss divergence", loc="left", fontweight="bold", pad=3)
ax.set_yscale("log")
ax.legend(loc="upper right", fontsize=5.5)
ax.grid(True, alpha=0.25, linewidth=0.4)

# ── Panel (b): SuccessRate — always zero ──
ax = fig.add_subplot(2, 2, 2)
for label, data, color, marker in [
    ("SAC baseline (M1)", m1, C_M1, "o"),
    ("SAC + GJM prior (M2)", m2, C_M2, "s"),
]:
    steps, vals = get_series(data, "Test/SuccessRate")
    if len(steps) > 0:
        ax.plot(steps/1000, vals*100, color=color, marker=marker,
                markersize=2.5, linewidth=0.5, alpha=0.7, label=label,
                markeredgewidth=0.3)

# Shade the "zero success" region
ax.axhline(y=0, color=C_REF, linestyle="--", linewidth=0.6, alpha=0.4)
ax.fill_between([0, 1000], -3, 3, color=C_M1, alpha=0.06)
ax.annotate("0% across >10,000 evaluations",
            xy=(400, 0), xytext=(400, 15),
            fontsize=5.5, color=C_M1, ha="left",
            arrowprops=dict(arrowstyle="->", color=C_M1, lw=0.5))

ax.set_xlabel("Training steps ($\\times 10^3$)")
ax.set_ylabel("Success rate (%)")
ax.set_title("b  Evaluation success rate", loc="left", fontweight="bold", pad=3)
ax.set_ylim(-5, 30)
ax.legend(loc="upper right", fontsize=5.5)
ax.grid(True, alpha=0.25, linewidth=0.4)

# ── Panel (c): Alpha collapse ──
ax = fig.add_subplot(2, 2, 3)
for label, data, color, ls in [
    ("SAC baseline", m1, C_M1, "-"),
    ("SAC + GJM prior", m2, C_M2, "-"),
]:
    steps, vals = get_series(data, "Alpha")
    if len(steps) > 0:
        sx, sy = downsample(steps, vals, 2000)
        ax.plot(sx/1000, sy, color=color, linestyle=ls, linewidth=0.7,
                alpha=0.8, label=label)

# Annotate collapse
ax.annotate("$\\alpha \\to 0.03$\nentropy collapse",
            xy=(950, 0.041), xytext=(650, 0.3),
            fontsize=5.5, color=C_ANN, ha="center",
            arrowprops=dict(arrowstyle="->", color=C_ANN, lw=0.5,
                          connectionstyle="arc3,rad=0.2"),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                     edgecolor=C_ANN, alpha=0.7, linewidth=0.4))

ax.set_xlabel("Training steps ($\\times 10^3$)")
ax.set_ylabel("$\\alpha$ (entropy coefficient)")
ax.set_title("c  Entropy coefficient collapse", loc="left", fontweight="bold", pad=3)
ax.legend(loc="upper right", fontsize=5.5)
ax.grid(True, alpha=0.25, linewidth=0.4)

# ── Panel (d): Test reward decline ──
ax = fig.add_subplot(2, 2, 4)
for label, data, color, ls in [
    ("SAC baseline", m1, C_M1, "-"),
    ("SAC + GJM prior", m2, C_M2, "-"),
]:
    steps, vals = get_series(data, "Test/AvgReward")
    if len(steps) > 0:
        # Show raw scatter for sparsity
        mask = np.arange(0, len(steps), max(1, len(steps)//100))
        ax.plot(steps[mask]/1000, vals[mask], color=color, marker=".",
                markersize=1.5, linewidth=0.5, alpha=0.6, label=label)

# Prior-only reward reference
ax.axhline(y=210, color=C_REF, linestyle=":", linewidth=0.6, alpha=0.5)
ax.text(5, 220, "Prior-only reward ~210", color=C_REF, fontsize=5.5, va="bottom")

ax.set_xlabel("Training steps ($\\times 10^3$)")
ax.set_ylabel("Average test reward")
ax.set_title("d  Test reward degradation", loc="left", fontweight="bold", pad=3)
ax.legend(loc="lower left", fontsize=5.5)
ax.grid(True, alpha=0.25, linewidth=0.4)

plt.subplots_adjust(hspace=0.4, wspace=0.3)
save_pub(fig, "fig2_pub_sac_failure")
print(f"Saved {OUTDIR}/fig2_pub_sac_failure.{{svg,pdf,tiff}}")
plt.close()

print("Fig 2 done.")
