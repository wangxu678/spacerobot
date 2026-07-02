#!/usr/bin/env python3
"""
Regenerate core mid-term figures from VERIFIED data, consistent nature-style.
Outputs to analysis/figures/midterm_final/.
  Fig 1: GJM condition number (free-floating vs fixed-base)
  Fig 4: GJM necessity (success vs gain, GJM vs Fixed-IK) + Fixed-IK orientation failure
  Fig 6: prior robustness across 12 perturbations
"""
import os, csv
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
})
C_GJM   = "#2C6E8F"   # signal: GJM
C_GJM2  = "#7FB0C4"   # GJM no-CAG (lighter)
C_FIX   = "#C0504D"   # red: Fixed-IK (failure)
C_NEUT  = "#B8B8B8"
C_THR   = "#9A9A9A"
OUT = "analysis/figures/midterm_final"
os.makedirs(OUT, exist_ok=True)

def save(fig, name):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)

# ============ Fig 1: GJM condition number ============
# verified (offpolicy_failure_analysis.md): fixed-base ~15; free-floating arm0 ~174, arm1 ~1749
labels = ["Fixed-base\n(typical)", "Free-floating\narm 1", "Free-floating\narm 2"]
kappa  = [15, 174, 1749]
fig, ax = plt.subplots(figsize=(70/25.4, 52/25.4))
bars = ax.bar(range(3), kappa, color=[C_NEUT, C_GJM2, C_GJM], width=0.62)
ax.set_yscale("log")
ax.set_ylabel(r"GJM condition number  $\kappa(J_g)$")
ax.set_xticks(range(3)); ax.set_xticklabels(labels)
ax.set_ylim(8, 4000)
for i, v in enumerate(kappa):
    ax.text(i, v*1.15, f"{v}", ha="center", va="bottom", fontsize=7,
            fontweight="bold" if i == 2 else "normal")
ax.annotate("", xy=(2, 1749), xytext=(0, 15),
            arrowprops=dict(arrowstyle="-", lw=0.6, color=C_THR, alpha=0.6))
ax.text(1.0, 600, "117× more\nill-conditioned", ha="center", fontsize=6, color=C_FIX)
save(fig, "fig1_condition_number")

# ============ Fig 4: GJM necessity (vs Fixed-IK) ============
# read verified success from exp_gjm_vs_fixedik.csv
rows = list(csv.DictReader(open("analysis/figures/exp_gjm_vs_fixedik.csv")))
def succ_by_gain(prior):
    gs = sorted(set(float(r["gain"]) for r in rows))
    return gs, [np.mean([float(r["success"]) for r in rows
                         if r["prior"] == prior and float(r["gain"]) == g]) for g in gs]
gains, sr_gjm = succ_by_gain("GJM+CAG")
_,     sr_fix = succ_by_gain("Fixed-IK")

fig, (axA, axB) = plt.subplots(1, 2, figsize=(135/25.4, 52/25.4),
                               gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.45})
# (a) success vs gain
axA.plot(gains, np.array(sr_gjm)*100, "o-", color=C_GJM, lw=1.4, ms=4, label="GJM prior")
axA.plot(gains, np.array(sr_fix)*100, "s--", color=C_FIX, lw=1.4, ms=4, label="Fixed-IK (ignores base)")
axA.axvline(1.0, color=C_THR, ls=":", lw=0.8, alpha=0.6)
axA.text(1.08, 46, "transition\n$K_G\\!\\leq\\!1.0$", fontsize=6, color=C_THR)
axA.set_xlabel("GJM gain $K_G$"); axA.set_ylabel("Docking success rate (%)")
axA.set_ylim(-5, 108); axA.set_xticks(gains)
axA.set_title("a", loc="left", fontweight="bold", fontsize=9)
axA.legend(loc="upper left", fontsize=6, handlelength=1.6, bbox_to_anchor=(0.02, 0.78))
# (b) orientation error at gain 2.0 (verified re-run): GJM ~0, Fixed-IK ~0.96 rad
e_vals = [0.00, 0.96]; e_deg = [0, 55]
b = axB.bar([0, 1], e_vals, 0.55, color=[C_GJM, C_FIX])
axB.axhline(0.20, ls=(0, (4, 3)), lw=0.9, color=C_THR)
axB.text(1.45, 0.215, "0.20 rad window", ha="right", fontsize=6, color=C_THR)
for xi, v, d in zip([0, 1], e_vals, e_deg):
    axB.text(xi, v+0.03, f"{d}°", ha="center", fontsize=7.5, fontweight="bold",
             color=[C_GJM, C_FIX][xi])
axB.set_xticks([0, 1]); axB.set_xticklabels(["GJM\nprior", "Fixed-IK"])
axB.set_ylabel("Final orientation error (rad)")
axB.set_ylim(0, 1.12)
axB.set_title("b", loc="left", fontweight="bold", fontsize=9)
fig.text(0.5, -0.11, "Fixed-IK reaches position but mis-aligns orientation by ~55° → 0% success. 3 seeds, gain=2.0.",
         ha="center", fontsize=5.8, color="#666")
save(fig, "fig4_gjm_necessity")

# ============ Fig 6: prior robustness across perturbations ============
prows = list(csv.DictReader(open("analysis/stage1_paper_assets/source_data_perturbation_compact.csv")))
pert_order = ["joint_noise_0deg","joint_noise_2deg","joint_noise_5deg","joint_noise_10deg",
              "target_offset_0.02","target_offset_0.05",
              "base_omega_0.01","base_omega_0.03","base_omega_0.05","base_v_0.01","base_v_0.03"]
nice = {"joint_noise_0deg":"0°","joint_noise_2deg":"2°","joint_noise_5deg":"5°","joint_noise_10deg":"10°",
        "target_offset_0.02":"2cm","target_offset_0.05":"5cm",
        "base_omega_0.01":"ω.01","base_omega_0.03":"ω.03","base_omega_0.05":"ω.05",
        "base_v_0.01":"v.01","base_v_0.03":"v.03"}
sr = {r["perturbation"]: float(r["success_rate"]) for r in prows if r["method"] == "prior-only"}
vals = [sr.get(p, np.nan)*100 for p in pert_order]
# color by family
fam_color = []
for p in pert_order:
    if p.startswith("joint"): fam_color.append(C_GJM)
    elif p.startswith("target"): fam_color.append(C_GJM2)
    else: fam_color.append(C_FIX)
fig, ax = plt.subplots(figsize=(140/25.4, 50/25.4))
ax.bar(range(len(pert_order)), vals, color=fam_color, width=0.7)
ax.set_xticks(range(len(pert_order)))
ax.set_xticklabels([nice[p] for p in pert_order], fontsize=6)
ax.set_ylabel("Prior docking success (%)"); ax.set_ylim(0, 108)
# family group labels
ax.text(1.5, 102, "joint noise", ha="center", fontsize=6, color=C_GJM)
ax.text(4.5, 102, "target offset", ha="center", fontsize=6, color=C_GJM2)
ax.text(8.0, 102, "base motion (ω, v)", ha="center", fontsize=6, color=C_FIX)
ax.axvline(3.5, color="#eee", lw=6, zorder=0); ax.axvline(5.5, color="#eee", lw=6, zorder=0)
fig.text(0.5, -0.02, "Reactive GJM prior: robust to small end-effector perturbations, degrades under base motion.",
         ha="center", fontsize=5.8, color="#666")
save(fig, "fig6_perturbation_robustness")
print("DONE")
