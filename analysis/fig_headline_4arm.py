#!/usr/bin/env python3
"""
Headline figure: 4-arm coordinated docking-and-hold (GJM prior).
Panel A: per-arm final position error (why top-locked fails: arms 2,3 never reach).
Panel B: 4-arm 6-DoF docking-and-hold success rate over 30 seeds (100% vs 0%).
Publication-quality, editable text, SVG/PDF/TIFF/PNG.
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

# --- restrained palette: neutral (locked) + signal (active) ---
C_ACTIVE = "#2C6E8F"   # signal teal-blue : 4-arm coordinated
C_LOCKED = "#B8B8B8"   # neutral grey     : top-arms locked
C_THRESH = "#9A9A9A"

# --- real data ---
arms = ["Arm 1\n(side)", "Arm 2\n(side)", "Arm 3\n(top)", "Arm 4\n(top)"]
d_active = [0.000, 0.000, 0.000, 0.000]          # all reach
d_locked = [0.000, 0.000, 0.453, 0.244]          # arms 3,4 (top) never reach
POS_THRESH = 0.10                                 # 10 cm success window
sr_active, sr_locked, n_seeds = 1.00, 0.00, 30

fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(140/25.4, 52/25.4), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.42})

# ---------- Panel A: per-arm final position error ----------
x = np.arange(4); w = 0.38
axA.bar(x - w/2, d_active, w, color=C_ACTIVE, label="4-arm coordinated")
axA.bar(x + w/2, d_locked, w, color=C_LOCKED, label="Top arms locked")
axA.axhline(POS_THRESH, ls=(0, (4, 3)), lw=0.9, color=C_THRESH, zorder=0)
axA.text(3.45, POS_THRESH + 0.012, "10 cm docking window", ha="right", va="bottom",
         fontsize=6, color=C_THRESH)
# annotate the two failing top arms
for xi, dv in zip([2, 3], [d_locked[2], d_locked[3]]):
    axA.annotate(f"{dv*100:.0f} cm", (xi + w/2, dv), ha="center", va="bottom",
                 fontsize=6, color="#7A7A7A", xytext=(0, 1.5), textcoords="offset points")
axA.set_xticks(x); axA.set_xticklabels(arms)
axA.set_ylabel("Final tip–target distance (m)")
axA.set_ylim(0, 0.52)
axA.set_title("a", loc="left", fontweight="bold", fontsize=9)
axA.legend(loc="upper center", fontsize=6, handlelength=1.2, borderaxespad=0.2, ncol=2,
           columnspacing=1.0)

# ---------- Panel B: 4-arm docking-hold success rate ----------
xb = np.arange(2)
bars = axB.bar(xb, [sr_active*100, sr_locked*100], 0.55,
               color=[C_ACTIVE, C_LOCKED])
for xi, v in zip(xb, [sr_active*100, sr_locked*100]):
    axB.text(xi, v + 2.5 if v > 0 else 2.5, f"{v:.0f}%", ha="center", va="bottom",
             fontsize=8, fontweight="bold", color=[C_ACTIVE, C_LOCKED][xi])
axB.set_xticks(xb)
axB.set_xticklabels(["4-arm\ncoordinated", "Top arms\nlocked"])
axB.set_ylabel("4-arm docking-and-hold\nsuccess rate (%)")
axB.set_ylim(0, 112)
axB.set_yticks([0, 25, 50, 75, 100])
axB.set_title("b", loc="left", fontweight="bold", fontsize=9)
axB.text(0.5, 109, f"n = {n_seeds} seeds", fontsize=6, color="#7A7A7A", ha="center")

fig.text(0.5, -0.06,
         "Success = all 4 arms within 10 cm position and 0.20 rad orientation, held ≥ 5 steps. GJM prior, gain = 2.0.",
         ha="center", fontsize=5.8, color="#666666")

out = "analysis/figures/fig_headline_4arm"
fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
fig.savefig(out + ".svg", bbox_inches="tight")
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + ".tiff", dpi=600, bbox_inches="tight")
print("saved:", out, "(.png/.svg/.pdf/.tiff)")
