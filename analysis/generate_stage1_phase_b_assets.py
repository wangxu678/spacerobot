#!/usr/bin/env python3
"""Generate Acta Phase B v2 source data, figures, and narrative assets."""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "stage1_paper_assets"
DEFAULT_INPUT = ROOT / "runs" / "phase_b_multiseed_perturbation.csv"

PERT_ORDER = [
    "joint_noise_5deg",
    "joint_noise_10deg",
    "target_offset_0.02",
    "target_offset_0.05",
    "base_omega_0.03",
    "base_v_0.01",
]
PERT_LABELS = {
    "joint_noise_5deg": "Joint\n5°",
    "joint_noise_10deg": "Joint\n10°",
    "target_offset_0.02": "Target\n0.02 m",
    "target_offset_0.05": "Target\n0.05 m",
    "base_omega_0.03": "Base ω\n0.03",
    "base_v_0.01": "Base v\n0.01",
}
METHOD_ORDER = [("prior-only", "analytic"), ("bramp", "25"), ("bramp", "39")]
METHOD_LABELS = {
    ("prior-only", "analytic"): "GJM prior",
    ("bramp", "25"): "B+ramp E25",
    ("bramp", "39"): "B+ramp E39",
}
COLORS = {
    ("prior-only", "analytic"): "#484878",
    ("bramp", "25"): "#D24B40",
    ("bramp", "39"): "#E8A23A",
}
METRICS = [
    "success_rate",
    "success_hold_docking_rate",
    "post_success_hold_rate",
    "first_success_lost_rate",
    "entered_docking_rate",
    "success_hold_detection_steps_mean",
    "e1_mean",
    "ep_len_mean",
]

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False


def read_rows(path: Path) -> List[Dict[str, object]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for metric in METRICS:
            row[metric] = float(row[metric])
    return rows


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def sem(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def ci95(values: Sequence[float]) -> Tuple[float, float]:
    m = mean(values)
    half = 1.96 * sem(values)
    return m - half, m + half


def grouped(rows: Sequence[Dict[str, object]], keys: Sequence[str]) -> Dict[Tuple, List[Dict[str, object]]]:
    out: Dict[Tuple, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        out[tuple(row[key] for key in keys)].append(row)
    return out


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_multiseed_source(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    output = []
    groups = grouped(rows, ["method", "checkpoint_epoch", "perturbation"])
    for key in sorted(groups, key=str):
        values = groups[key]
        rec = {"method": key[0], "checkpoint_epoch": key[1], "perturbation": key[2], "n_seeds": len(values)}
        for metric in METRICS:
            metric_values = [float(row[metric]) for row in values]
            lo, hi = ci95(metric_values)
            rec[f"{metric}_mean"] = mean(metric_values)
            rec[f"{metric}_sem"] = sem(metric_values)
            rec[f"{metric}_ci95_low"] = lo
            rec[f"{metric}_ci95_high"] = hi
        output.append(rec)
    return output


def make_checkpoint_sensitivity(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_key = {(row["seed"], row["perturbation"], row["checkpoint_epoch"]): row for row in rows if row["method"] == "bramp"}
    output = []
    for seed in sorted({row["seed"] for row in rows}, key=str):
        for perturbation in PERT_ORDER:
            e25 = by_key.get((seed, perturbation, "25"))
            e39 = by_key.get((seed, perturbation, "39"))
            if not e25 or not e39:
                continue
            output.append({
                "seed": seed,
                "perturbation": perturbation,
                "success_rate_delta_e39_minus_e25": e39["success_rate"] - e25["success_rate"],
                "post_success_hold_rate_delta_e39_minus_e25": e39["post_success_hold_rate"] - e25["post_success_hold_rate"],
                "first_success_lost_rate_delta_e39_minus_e25": e39["first_success_lost_rate"] - e25["first_success_lost_rate"],
                "e1_mean_delta_e39_minus_e25": e39["e1_mean"] - e25["e1_mean"],
            })
    return output


def make_terminal_hold_failure(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    output = []
    for row in rows:
        output.append({
            "method": row["method"],
            "seed": row["seed"],
            "checkpoint_epoch": row["checkpoint_epoch"],
            "perturbation": row["perturbation"],
            "entered_docking_rate": row["entered_docking_rate"],
            "success_hold_docking_rate": row["success_hold_docking_rate"],
            "capture_gap": row["entered_docking_rate"] - row["success_hold_docking_rate"],
            "first_success_lost_rate": row["first_success_lost_rate"],
            "post_success_hold_rate": row["post_success_hold_rate"],
        })
    return output


def lookup_source(source_rows: Sequence[Dict[str, object]], method: str, epoch: str, perturbation: str, metric: str) -> Tuple[float, float]:
    for row in source_rows:
        if row["method"] == method and row["checkpoint_epoch"] == epoch and row["perturbation"] == perturbation:
            return float(row[f"{metric}_mean"]), float(row[f"{metric}_sem"])
    return 0.0, 0.0


def plot_multiseed_perturbation_ci(source_rows: Sequence[Dict[str, object]]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    x = np.arange(len(PERT_ORDER))
    width = 0.24
    for idx, (method, epoch) in enumerate(METHOD_ORDER):
        offset = (idx - 1) * width
        success = [lookup_source(source_rows, method, epoch, p, "success_rate")[0] * 100 for p in PERT_ORDER]
        success_err = [lookup_source(source_rows, method, epoch, p, "success_rate")[1] * 100 for p in PERT_ORDER]
        post = [lookup_source(source_rows, method, epoch, p, "post_success_hold_rate")[0] * 100 for p in PERT_ORDER]
        post_err = [lookup_source(source_rows, method, epoch, p, "post_success_hold_rate")[1] * 100 for p in PERT_ORDER]
        axes[0].bar(x + offset, success, width, yerr=success_err, color=COLORS[(method, epoch)], label=METHOD_LABELS[(method, epoch)], capsize=2)
        axes[1].bar(x + offset, post, width, yerr=post_err, color=COLORS[(method, epoch)], label=METHOD_LABELS[(method, epoch)], capsize=2)
    axes[0].set_ylabel("Success (%)")
    axes[1].set_ylabel("Post-success hold (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([PERT_LABELS[p] for p in PERT_ORDER])
    axes[0].legend(ncol=3, loc="upper right")
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#E0E0E0", lw=0.5)
    fig.tight_layout()
    for ext in ["svg", "pdf", "tiff"]:
        fig.savefig(OUT / f"fig_multiseed_perturbation_ci.{ext}", dpi=600 if ext == "tiff" else None, bbox_inches="tight")
    plt.close(fig)


def plot_terminal_capture_gap(source_rows: Sequence[Dict[str, object]]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    x = np.arange(len(PERT_ORDER))
    width = 0.24
    for idx, (method, epoch) in enumerate(METHOD_ORDER):
        offset = (idx - 1) * width
        entered = [lookup_source(source_rows, method, epoch, p, "entered_docking_rate")[0] * 100 for p in PERT_ORDER]
        hold = [lookup_source(source_rows, method, epoch, p, "success_hold_docking_rate")[0] * 100 for p in PERT_ORDER]
        lost = [lookup_source(source_rows, method, epoch, p, "first_success_lost_rate")[0] * 100 for p in PERT_ORDER]
        gap = [a - b for a, b in zip(entered, hold)]
        axes[0].bar(x + offset, gap, width, color=COLORS[(method, epoch)], label=METHOD_LABELS[(method, epoch)])
        axes[1].bar(x + offset, lost, width, color=COLORS[(method, epoch)], label=METHOD_LABELS[(method, epoch)])
    axes[0].set_ylabel("Docking entry-to-hold gap (pp)")
    axes[1].set_ylabel("First-success-lost (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([PERT_LABELS[p] for p in PERT_ORDER])
    axes[0].legend(ncol=3, loc="upper right")
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#E0E0E0", lw=0.5)
    fig.tight_layout()
    for ext in ["svg", "pdf", "tiff"]:
        fig.savefig(OUT / f"fig_terminal_capture_gap.{ext}", dpi=600 if ext == "tiff" else None, bbox_inches="tight")
    plt.close(fig)


def write_narrative(path: Path, source_rows: Sequence[Dict[str, object]]) -> None:
    prior_post = mean([float(r["post_success_hold_rate_mean"]) for r in source_rows if r["method"] == "prior-only"])
    bramp25_post = mean([float(r["post_success_hold_rate_mean"]) for r in source_rows if r["method"] == "bramp" and r["checkpoint_epoch"] == "25"])
    bramp39_post = mean([float(r["post_success_hold_rate_mean"]) for r in source_rows if r["method"] == "bramp" and r["checkpoint_epoch"] == "39"])
    target_rows = [r for r in source_rows if str(r["perturbation"]).startswith("target_offset")]
    target_lost = mean([float(r["first_success_lost_rate_mean"]) for r in target_rows])
    text = f"""# Stage-1 Phase B results narrative v2

The Phase B benchmark evaluates selected robustness gains rather than universal robustness improvement. The post-success hold metric is now measured by continuing rollout after first success-hold detection, avoiding termination-induced truncation in the earlier benchmark.

Across the six perturbation conditions and three seeds, the analytic prior-only baseline reached a mean post-success hold rate of {prior_post:.3f}. The low-authority residual candidate reached {bramp25_post:.3f} at epoch 25 and {bramp39_post:.3f} at epoch 39. These values support only a small selected-robustness gain, not a claim that robust docking is solved.

Target-offset perturbations expose the clearest terminal capture failure mode. They show high docking-entry rates but near-zero stable hold, with an average first-success-lost rate of {target_lost:.3f} across method/checkpoint summaries. This indicates terminal hold fragility after entering the docking basin.

Recommended wording: low-authority B+ramp provides selected robustness gains under joint and base perturbations, while target mismatch and base-motion robustness remain unresolved. Avoid calling the 0.04 setting optimal or safe; treat it as a low-authority residual candidate requiring further validation.
"""
    path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    global OUT
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.input)
    source_rows = make_multiseed_source(rows)
    fields = ["method", "checkpoint_epoch", "perturbation", "n_seeds"]
    for metric in METRICS:
        fields.extend([f"{metric}_mean", f"{metric}_sem", f"{metric}_ci95_low", f"{metric}_ci95_high"])
    write_csv(OUT / "source_data_multiseed_perturbation_ci.csv", source_rows, fields)

    checkpoint_rows = make_checkpoint_sensitivity(rows)
    write_csv(OUT / "source_data_checkpoint_sensitivity.csv", checkpoint_rows, list(checkpoint_rows[0].keys()) if checkpoint_rows else [])

    failure_rows = make_terminal_hold_failure(rows)
    write_csv(OUT / "source_data_terminal_hold_failure.csv", failure_rows, list(failure_rows[0].keys()) if failure_rows else [])

    plot_multiseed_perturbation_ci(source_rows)
    plot_terminal_capture_gap(source_rows)
    write_narrative(OUT / "stage1_results_narrative_v2.md", source_rows)
    print(f"[PhaseBAssets] wrote assets to {OUT}")


if __name__ == "__main__":
    main()
