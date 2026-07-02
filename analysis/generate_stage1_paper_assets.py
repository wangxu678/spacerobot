#!/usr/bin/env python3
"""Generate Stage-1 paper result assets.

This script is intentionally dependency-light: it uses only Python stdlib,
NumPy and Matplotlib so it can run in the current Spacerobot environment.
It creates source-data CSVs, Nature-style SVG/PDF/TIFF figures, and a short
results narrative for the current Stage-1 mainline.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "stage1_paper_assets"
BRAMP_CSV = ROOT / "runs" / "perturbation_bramp004_seed42_epoch39_episodes10.csv"
PRIOR_CSV = ROOT / "runs" / "perturbation_prior_gain2_episodes10.csv"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["legend.frameon"] = False
plt.rcParams["xtick.major.width"] = 0.7
plt.rcParams["ytick.major.width"] = 0.7

PALETTE = {
    "prior": "#484878",
    "bramp": "#D24B40",
    "gain": "#2E9E44",
    "loss": "#B64342",
    "neutral": "#767676",
    "neutral_light": "#D8D8D8",
    "neutral_dark": "#272727",
    "soft_blue": "#B4C0E4",
    "soft_red": "#F0C0CC",
    "soft_green": "#AADCA9",
    "soft_gold": "#E8C766",
}

AUTHORITY_ROWS = [
    # cap, seed, e20_sr, e30_sr, e40_sr, status, note
    (0.05, 7, None, None, 100, "E40 stable", "final success"),
    (0.05, 42, 100, 0, 100, "E30 collapse, E40 recovery", "intermediate collapse"),
    (0.05, 123, 100, 0, 100, "E30 collapse, E40 recovery", "intermediate collapse"),
    (0.04, 7, 100, 100, 100, "stable to E40", "stable"),
    (0.04, 42, 100, 100, 100, "stable to E40", "stable"),
    (0.04, 123, 100, 100, 0, "E40 late collapse", "late collapse"),
    (0.035, 123, 100, 0, 0, "E30/E40 collapse", "persistent collapse"),
]

CURVE_ROWS = [
    # cap, seed, epoch, sr_det, e1_det
    (0.04, 123, 20, 100, 0.011),
    (0.04, 123, 30, 100, 0.045),
    (0.04, 123, 40, 0, 0.425),
    (0.035, 123, 20, 100, 0.026),
    (0.035, 123, 30, 0, 0.420),
    (0.035, 123, 40, 0, 0.317),
    (0.05, 123, 20, 100, 0.095),
    (0.05, 123, 30, 0, 0.547),
    (0.05, 123, 40, 100, 0.114),
]

PERT_ORDER = [
    "joint_noise_0deg",
    "joint_noise_2deg",
    "joint_noise_5deg",
    "joint_noise_10deg",
    "base_omega_0.00",
    "base_omega_0.01",
    "base_omega_0.03",
    "base_omega_0.05",
    "base_v_0.01",
    "base_v_0.03",
    "target_offset_0.02",
    "target_offset_0.05",
]

PERT_LABELS = {
    "joint_noise_0deg": "Joint\n0°",
    "joint_noise_2deg": "Joint\n2°",
    "joint_noise_5deg": "Joint\n5°",
    "joint_noise_10deg": "Joint\n10°",
    "base_omega_0.00": "Base ω\n0.00",
    "base_omega_0.01": "Base ω\n0.01",
    "base_omega_0.03": "Base ω\n0.03",
    "base_omega_0.05": "Base ω\n0.05",
    "base_v_0.01": "Base v\n0.01",
    "base_v_0.03": "Base v\n0.03",
    "target_offset_0.02": "Target\n0.02 m",
    "target_offset_0.05": "Target\n0.05 m",
}

GROUPS = {
    "Joint initialization": ["joint_noise_0deg", "joint_noise_2deg", "joint_noise_5deg", "joint_noise_10deg"],
    "Base angular velocity": ["base_omega_0.00", "base_omega_0.01", "base_omega_0.03", "base_omega_0.05"],
    "Base linear velocity": ["base_v_0.01", "base_v_0.03"],
    "Target mismatch": ["target_offset_0.02", "target_offset_0.05"],
}


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def to_float(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def load_perturbation_rows() -> List[Dict[str, object]]:
    rows = read_csv_rows(BRAMP_CSV)
    compact = []
    for row in rows:
        compact.append(
            {
                "method": row["method"],
                "perturbation": row["perturbation"],
                "success_rate": to_float(row, "success_rate"),
                "hold_docking_rate": to_float(row, "success_hold_docking_rate"),
                "e1_mean": to_float(row, "e1_mean"),
                "ep_len_mean": to_float(row, "ep_len_mean"),
                "post_success_hold_rate": to_float(row, "post_success_hold_rate"),
            }
        )
    return compact


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def add_panel_label(ax, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=9)


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight")


def values_by_method(rows: Sequence[Dict[str, object]], metric: str) -> Tuple[np.ndarray, np.ndarray]:
    by = {(r["method"], r["perturbation"]): float(r[metric]) for r in rows}
    prior = np.array([by[("prior-only", p)] for p in PERT_ORDER])
    bramp = np.array([by[("bramp", p)] for p in PERT_ORDER])
    return prior, bramp


def plot_grouped_success(ax, rows: Sequence[Dict[str, object]]) -> None:
    prior, bramp = values_by_method(rows, "success_rate")
    x = np.arange(len(PERT_ORDER))
    width = 0.36
    ax.bar(x - width / 2, prior * 100, width, color=PALETTE["prior"], label="GJM prior")
    ax.bar(x + width / 2, bramp * 100, width, color=PALETTE["bramp"], label="B+ramp residual")
    ax.set_ylabel("Success / hold docking (%)")
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels([PERT_LABELS[p] for p in PERT_ORDER], rotation=0)
    ax.legend(loc="upper right", ncol=2, handlelength=1.0, columnspacing=1.0)
    ax.axhline(100, color=PALETTE["neutral_light"], lw=0.7, zorder=0)
    for idx, delta in enumerate((bramp - prior) * 100):
        color = PALETTE["gain"] if delta > 0 else PALETTE["loss"] if delta < 0 else PALETTE["neutral"]
        if abs(delta) >= 10:
            ax.text(idx, max(prior[idx], bramp[idx]) * 100 + 4, f"{delta:+.0f}", ha="center", va="bottom", fontsize=6, color=color)


def plot_delta_heatmap(ax, rows: Sequence[Dict[str, object]]) -> None:
    prior_sr, bramp_sr = values_by_method(rows, "success_rate")
    prior_e1, bramp_e1 = values_by_method(rows, "e1_mean")
    delta_sr = (bramp_sr - prior_sr) * 100
    delta_e1 = prior_e1 - bramp_e1  # positive means B+ramp lower error
    data = np.vstack([delta_sr, delta_e1])
    vmax = max(30, float(np.nanmax(np.abs(delta_sr))))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Δ success\n(pp)", "Δ e1\n(prior−B)"])
    ax.set_xticks(np.arange(len(PERT_ORDER)))
    ax.set_xticklabels([PERT_LABELS[p] for p in PERT_ORDER], rotation=0)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = f"{data[i, j]:+.0f}" if i == 0 else f"{data[i, j]:+.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.5, color=PALETTE["neutral_dark"])
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("B+ramp advantage")


def plot_authority_boundary(ax) -> None:
    caps = [0.05, 0.04, 0.035]
    seeds = [7, 42, 123]
    status_map = {(cap, seed): e40 for cap, seed, _e20, _e30, e40, _status, _note in AUTHORITY_ROWS}
    mid_map = {(cap, seed): e30 for cap, seed, _e20, e30, _e40, _status, _note in AUTHORITY_ROWS}
    data = np.full((len(caps), len(seeds)), np.nan)
    hatch = [["" for _ in seeds] for _ in caps]
    for i, cap in enumerate(caps):
        for j, seed in enumerate(seeds):
            if (cap, seed) in status_map:
                e40 = status_map[(cap, seed)]
                e30 = mid_map[(cap, seed)]
                data[i, j] = 1 if e40 == 100 else 0
                if e30 == 0 and e40 == 100:
                    hatch[i][j] = "//"
                elif e30 == 0 and e40 == 0:
                    hatch[i][j] = "xx"
    ax.imshow(np.nan_to_num(data, nan=0.5), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(len(caps)):
        for j in range(len(seeds)):
            if math.isnan(data[i, j]):
                label, color = "n.d.", PALETTE["neutral"]
            else:
                cap_val = caps[i]
                seed = seeds[j]
                e30 = mid_map.get((cap_val, seed))
                e40 = status_map.get((cap_val, seed))
                if e30 == 100 and e40 == 100:
                    label, color = "stable", PALETTE["neutral_dark"]
                elif e30 == 0 and e40 == 100:
                    label, color = "recover", PALETTE["neutral_dark"]
                elif e30 == 100 and e40 == 0:
                    label, color = "late\ncollapse", PALETTE["neutral_dark"]
                elif e30 == 0 and e40 == 0:
                    label, color = "collapse", PALETTE["neutral_dark"]
                else:
                    label, color = "partial", PALETTE["neutral_dark"]
            ax.text(j, i, label, ha="center", va="center", fontsize=6, color=color)
    ax.set_xticks(np.arange(len(seeds)))
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_yticks(np.arange(len(caps)))
    ax.set_yticklabels([f"wmax={c:g}" for c in caps])
    ax.set_title("Residual authority boundary")
    ax.tick_params(length=0)


def plot_seed123_drift(ax) -> None:
    colors = {0.05: PALETTE["soft_blue"], 0.04: PALETTE["bramp"], 0.035: PALETTE["neutral_dark"]}
    for cap in [0.05, 0.04, 0.035]:
        rows = [r for r in CURVE_ROWS if r[0] == cap]
        epochs = [r[2] for r in rows]
        sr = [r[3] for r in rows]
        ax.plot(epochs, sr, marker="o", lw=1.6, ms=4, color=colors[cap], label=f"wmax={cap:g}")
    ax.set_ylim(-5, 105)
    ax.set_xticks([20, 30, 40])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Deterministic success (%)")
    ax.set_title("Seed 123 exposes non-monotonic drift")
    ax.legend(loc="lower left")


def plot_concept_panel(ax) -> None:
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    prior_box = FancyBboxPatch((0.05, 0.55), 0.32, 0.24, boxstyle="round,pad=0.02,rounding_size=0.025", fc=PALETTE["soft_blue"], ec="none")
    res_box = FancyBboxPatch((0.52, 0.55), 0.35, 0.24, boxstyle="round,pad=0.02,rounding_size=0.025", fc=PALETTE["soft_red"], ec="none")
    basin = FancyBboxPatch((0.12, 0.12), 0.72, 0.24, boxstyle="round,pad=0.03,rounding_size=0.06", fc="#F2F2F2", ec=PALETTE["neutral_light"], lw=0.8)
    ax.add_patch(prior_box)
    ax.add_patch(res_box)
    ax.add_patch(basin)
    ax.text(0.21, 0.67, "GJM prior", ha="center", va="center", fontweight="bold")
    ax.text(0.21, 0.59, "nominal docking\nbasin", ha="center", va="center", fontsize=6)
    ax.text(0.695, 0.67, "Low-authority\nresidual MARL", ha="center", va="center", fontweight="bold")
    ax.text(0.695, 0.58, "local correction\nnot takeover", ha="center", va="center", fontsize=6)
    ax.text(0.48, 0.24, "selected robustness gains\n(target mismatch, joint noise)", ha="center", va="center", fontsize=7)
    ax.add_patch(FancyArrowPatch((0.37, 0.67), (0.52, 0.67), arrowstyle="-|>", mutation_scale=10, lw=1, color=PALETTE["neutral_dark"]))
    ax.add_patch(FancyArrowPatch((0.69, 0.55), (0.55, 0.36), arrowstyle="-|>", mutation_scale=10, lw=1, color=PALETTE["bramp"]))
    ax.text(0.73, 0.08, "Unresolved: base-motion\nrobustness and late drift", ha="center", va="center", fontsize=6, color=PALETTE["loss"])


def make_main_figure(rows: Sequence[Dict[str, object]]) -> None:
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = gridspec.GridSpec(3, 2, height_ratios=[0.88, 1.2, 1.0], width_ratios=[1.05, 1.15], hspace=0.72, wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    ax_d = fig.add_subplot(gs[2, :])
    plot_concept_panel(ax_a)
    plot_authority_boundary(ax_b)
    plot_grouped_success(ax_c, rows)
    plot_delta_heatmap(ax_d, rows)
    for label, ax in zip(["a", "b", "c", "d"], [ax_a, ax_b, ax_c, ax_d]):
        add_panel_label(ax, label)
    fig.suptitle("Low-authority residual RL refines a strong GJM prior but has bounded robustness", y=0.995, fontsize=9, fontweight="bold")
    save_figure(fig, "fig_stage1_mainline")
    plt.close(fig)


def make_authority_figure() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    plot_authority_boundary(axes[0])
    plot_seed123_drift(axes[1])
    add_panel_label(axes[0], "a")
    add_panel_label(axes[1], "b")
    fig.suptitle("Lower residual cap alone does not guarantee stable residual learning", y=1.02, fontsize=9, fontweight="bold")
    save_figure(fig, "fig_authority_boundary")
    plt.close(fig)


def make_perturbation_figure(rows: Sequence[Dict[str, object]]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2), height_ratios=[1.15, 1.0])
    plot_grouped_success(axes[0], rows)
    plot_delta_heatmap(axes[1], rows)
    add_panel_label(axes[0], "a")
    add_panel_label(axes[1], "b")
    fig.suptitle("Residual RL improves selected perturbations but not base-motion disturbances", y=1.01, fontsize=9, fontweight="bold")
    save_figure(fig, "fig_perturbation_robustness")
    plt.close(fig)


def summarize_perturbations(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by = {(r["method"], r["perturbation"]): r for r in rows}
    summary = []
    for pert in PERT_ORDER:
        p = by[("prior-only", pert)]
        b = by[("bramp", pert)]
        delta_sr = float(b["success_rate"]) - float(p["success_rate"])
        delta_e1 = float(p["e1_mean"]) - float(b["e1_mean"])
        if delta_sr > 0.05 and delta_e1 >= -0.05:
            verdict = "improved"
        elif abs(delta_sr) <= 0.05 and delta_e1 > 0.03:
            verdict = "improved_error_only"
        elif delta_sr > 0.05 and delta_e1 < -0.05:
            verdict = "mixed"
        elif delta_sr < -0.05 or (abs(delta_sr) <= 0.05 and delta_e1 < -0.03):
            verdict = "worse"
        else:
            verdict = "similar"
        summary.append(
            {
                "perturbation": pert,
                "prior_success_pct": round(float(p["success_rate"]) * 100, 1),
                "bramp_success_pct": round(float(b["success_rate"]) * 100, 1),
                "delta_success_pp": round(delta_sr * 100, 1),
                "prior_e1": round(float(p["e1_mean"]), 3),
                "bramp_e1": round(float(b["e1_mean"]), 3),
                "delta_e1_prior_minus_bramp": round(delta_e1, 3),
                "verdict": verdict,
            }
        )
    return summary


def write_source_data(rows: Sequence[Dict[str, object]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(
        OUT / "source_data_perturbation_compact.csv",
        rows,
        ["method", "perturbation", "success_rate", "hold_docking_rate", "e1_mean", "ep_len_mean", "post_success_hold_rate"],
    )
    authority_rows = [
        {
            "rl_weight_max": cap,
            "seed": seed,
            "e20_sr_det_pct": e20 if e20 is not None else "",
            "e30_sr_det_pct": e30 if e30 is not None else "",
            "e40_sr_det_pct": e40,
            "status": status,
            "note": note,
        }
        for cap, seed, e20, e30, e40, status, note in AUTHORITY_ROWS
    ]
    write_csv(
        OUT / "source_data_authority_boundary.csv",
        authority_rows,
        ["rl_weight_max", "seed", "e20_sr_det_pct", "e30_sr_det_pct", "e40_sr_det_pct", "status", "note"],
    )
    curve_rows = [
        {"rl_weight_max": cap, "seed": seed, "epoch": epoch, "sr_det_pct": sr, "e1_det": e1}
        for cap, seed, epoch, sr, e1 in CURVE_ROWS
    ]
    write_csv(OUT / "source_data_seed123_drift.csv", curve_rows, ["rl_weight_max", "seed", "epoch", "sr_det_pct", "e1_det"])
    perturbation_summary = summarize_perturbations(rows)
    write_csv(
        OUT / "table_perturbation_summary.csv",
        perturbation_summary,
        ["perturbation", "prior_success_pct", "bramp_success_pct", "delta_success_pp", "prior_e1", "bramp_e1", "delta_e1_prior_minus_bramp", "verdict"],
    )
    with (OUT / "source_data_manifest.json").open("w") as f:
        json.dump(
            {
                "generated_from": {
                    "bramp_perturbation_csv": str(BRAMP_CSV.relative_to(ROOT)),
                    "prior_perturbation_csv": str(PRIOR_CSV.relative_to(ROOT)),
                    "manual_nominal_results": "docs/stage1_mainline_plan.md section 22",
                },
                "outputs": sorted(p.name for p in OUT.glob("*")),
            },
            f,
            indent=2,
        )


def write_results_narrative(rows: Sequence[Dict[str, object]]) -> None:
    summary = summarize_perturbations(rows)
    improved = [r["perturbation"] for r in summary if r["verdict"] in {"improved", "improved_error_only"}]
    mixed = [r["perturbation"] for r in summary if r["verdict"] == "mixed"]
    worse = [r["perturbation"] for r in summary if r["verdict"] == "worse"]
    text = f"""# Stage-1 mainline result narrative draft

## One-sentence argument

In free-floating dual-arm docking, a strong GJM prior defines the nominal docking basin, while low-authority residual MARL provides bounded local corrections that improve selected perturbation regimes rather than replacing the prior controller.

## Nature-style Results skeleton

### A strong GJM prior establishes the nominal docking basin

The gain-2.0 GJM prior reaches relaxed docking under nominal resets and therefore acts as a strong physics-informed baseline. This reframes the role of reinforcement learning: the learned policy is not required to discover docking from scratch, but to refine a feasible prior trajectory under residual authority constraints.

### Residual authority has a narrow and non-monotonic stability boundary

The residual cap study shows that training stability is not determined by the final checkpoint alone. With `rl_weight_max=0.05`, seeds 42 and 123 collapse at E30 but recover at E40. Reducing the cap to `0.04` removes the E30 collapse across seeds 7, 42 and 123, but seed 123 still undergoes E40 late collapse. A further reduction to `0.035` does not solve the instability and instead collapses at both E30 and E40 for seed 123. These results indicate that residual learning can drift out of the GJM prior basin and that lower residual authority alone is insufficient to guarantee stable long-horizon training.

### Low-authority residual learning improves selected perturbation regimes

Using the stable `rl_weight_max=0.04`, seed-42 E40 checkpoint, B+ramp reduces nominal orientation error from approximately 0.173 to 0.044 while preserving 100% docking success. Under perturbations, it improves moderate joint initialization noise (`joint_noise_5deg`, 40% to 70%; `joint_noise_10deg`, 40% to 50%) and target mismatch (`target_offset_0.02`, 80% to 100%; `target_offset_0.05`, 50% to 80%). These gains support a bounded claim that residual MARL can correct errors not fully captured by the analytic prior.

### Base-motion robustness remains unresolved

The same checkpoint does not provide stable improvement under base angular or linear velocity perturbations. Performance is similar or worse at `base_omega_0.03/0.05` and `base_v_0.01/0.03`, indicating that nominal residual training does not automatically produce base-motion robustness. These failure modes motivate future residual training with light domain randomization or stronger prior-action consistency regularization.

## Claim-evidence map

- Claim: GJM prior is a strong nominal baseline. | Evidence: prior-only reaches 100% success under zero perturbation. | Status: supported.
- Claim: Residual authority has a stability boundary. | Evidence: 0.05 E30 collapse/recovery; 0.04 E40 seed-123 collapse; 0.035 E30/E40 collapse. | Status: supported.
- Claim: B+ramp improves selected robustness. | Evidence: improved cases = {', '.join(improved)}; mixed cases = {', '.join(mixed)}. | Status: supported but bounded.
- Claim: B+ramp improves all perturbation robustness. | Evidence: worse or unresolved cases = {', '.join(worse)} plus mixed base-motion cases. | Status: not supported; avoid this wording.

## Figure contract used

Core conclusion: Low-authority residual RL refines a strong GJM prior and improves selected perturbation robustness, but residual training remains bounded by authority-induced drift and unresolved base-motion robustness.

Figure archetype: quantitative grid with a compact conceptual panel.

Panel map:
- Fig. a: conceptual prior + residual basin schematic.
- Fig. b: residual authority boundary across caps and seeds.
- Fig. c: prior-only vs B+ramp success/hold docking under perturbations.
- Fig. d: B+ramp advantage heatmap for success and orientation error.

Reviewer-risk note: all perturbation results currently use 10 episodes and one B+ramp checkpoint; claims should be phrased as preliminary/Stage-1 evidence unless expanded to more seeds/checkpoints.
"""
    (OUT / "stage1_results_narrative.md").write_text(text)


def main() -> None:
    if not BRAMP_CSV.exists():
        raise FileNotFoundError(BRAMP_CSV)
    rows = load_perturbation_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    write_source_data(rows)
    make_main_figure(rows)
    make_authority_figure()
    make_perturbation_figure(rows)
    write_results_narrative(rows)
    print(f"Generated Stage-1 paper assets in {OUT.relative_to(ROOT)}")
    for path in sorted(OUT.iterdir()):
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
