#!/usr/bin/env python3
"""Normalize mixed-schema Phase-B perturbation results and write aggregate tables."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

OLD_FIELDS = [
    "method", "seed", "checkpoint_epoch", "checkpoint_path", "perturbation", "episodes", "max_ep_len",
    "prior_gain", "rl_weight", "prior_scale_factor", "residual_action", "success_rate", "success_std",
    "entered_pos_rate", "entered_docking_rate", "success_hold_pos_rate", "success_hold_docking_rate",
    "hold_pos_steps_mean", "hold_docking_steps_mean", "d0_mean", "d1_mean", "e0_mean", "e1_mean",
    "ep_len_mean", "post_success_hold_steps_mean", "post_success_hold_rate",
    "success_hold_detection_steps_mean", "first_success_lost_rate",
]

LEGACY_NEW_FIELDS = [
    "method", "seed", "checkpoint_epoch", "checkpoint_path", "perturbation", "episodes", "max_ep_len",
    "prior_gain", "rl_weight", "prior_scale_factor", "residual_action", "success_rate", "success_std",
    "entered_pos_rate", "entered_docking_rate", "success_hold_pos_rate", "success_hold_docking_rate",
    "hold_pos_steps_mean", "hold_docking_steps_mean", "d0_mean", "d1_mean", "e0_mean", "e1_mean",
    "base_drift_mean", "base_velocity_norm_mean", "base_omega_norm_mean", "ep_len_mean",
    "post_success_hold_steps_mean", "post_success_required_steps", "post_success_hold_rate",
    "post_success_hold_fraction_mean", "success_hold_detection_steps_mean", "first_success_lost_rate",
]

TRACE_FIELDS = [
    "first_docking_step_mean", "first_docking_lost_step_mean", "first_docking_lost_rate",
    "docking_loss_position_rate", "docking_loss_orientation_rate", "docking_loss_other_rate",
    "terminal_hold_shaper", "terminal_hold_active_steps_mean", "terminal_hold_active_rate",
]

TRACE_RESULT_FIELDS = [
    *LEGACY_NEW_FIELDS,
    *[field for field in TRACE_FIELDS if field not in LEGACY_NEW_FIELDS],
]

NEW_FIELDS = [
    "method", "seed", "checkpoint_epoch", "checkpoint_path", "perturbation", "episodes", "max_ep_len",
    "prior_gain", "rl_weight", "prior_scale_factor", "residual_action", "success_rate", "success_std",
    "entered_pos_rate", "entered_docking_rate", "success_hold_pos_rate", "success_hold_docking_rate",
    "hold_pos_steps_mean", "hold_docking_steps_mean", "d0_mean", "d1_mean", "e0_mean", "e1_mean",
    "base_drift_mean", "base_velocity_norm_mean", "base_omega_norm_mean",
    "base_attitude_error_mean", "base_constraint_success_rate", "base_constrained_reach_rate",
    "success_mode", "base_attitude_threshold", "base_omega_threshold", "base_drift_threshold", "ep_len_mean",
    "post_success_hold_steps_mean", "post_success_required_steps", "post_success_hold_rate",
    "post_success_hold_fraction_mean", "success_hold_detection_steps_mean", "first_success_lost_rate",
]

DIRECT_BENCHMARK_FIELDS = [
    "method", "perturbation", "success_rate", "success_std", "entered_pos_rate", "entered_docking_rate",
    "success_hold_pos_rate", "success_hold_docking_rate", "hold_pos_steps_mean", "hold_docking_steps_mean",
    "d0_mean", "d1_mean", "e0_mean", "e1_mean", "base_drift_mean", "base_velocity_norm_mean",
    "base_omega_norm_mean", "base_attitude_error_mean", "base_constraint_success_rate",
    "base_constrained_reach_rate", "ep_len_mean", "post_success_hold_steps_mean",
    "post_success_required_steps", "post_success_hold_rate", "post_success_hold_fraction_mean",
    "success_hold_detection_steps_mean", "first_success_lost_rate", "first_docking_step_mean",
    "first_docking_lost_step_mean", "first_docking_lost_rate", "docking_loss_position_rate",
    "docking_loss_orientation_rate", "docking_loss_other_rate", "terminal_hold_active_steps_mean",
    "terminal_hold_active_rate", "success_mode", "base_attitude_threshold", "base_omega_threshold",
    "base_drift_threshold",
]

ALL_FIELDS = [
    "schema_version", "perturbation_family", *NEW_FIELDS,
    *[field for field in TRACE_FIELDS if field not in NEW_FIELDS],
]

NUMERIC_FIELDS = [
    "seed", "episodes", "max_ep_len", "prior_gain", "rl_weight", "prior_scale_factor", "residual_action",
    "success_rate", "success_std", "entered_pos_rate", "entered_docking_rate", "success_hold_pos_rate",
    "success_hold_docking_rate", "hold_pos_steps_mean", "hold_docking_steps_mean", "d0_mean", "d1_mean",
    "e0_mean", "e1_mean", "base_drift_mean", "base_velocity_norm_mean", "base_omega_norm_mean",
    "base_attitude_error_mean", "base_constraint_success_rate", "base_constrained_reach_rate",
    "base_attitude_threshold", "base_omega_threshold", "base_drift_threshold",
    "ep_len_mean", "post_success_hold_steps_mean", "post_success_required_steps", "post_success_hold_rate",
    "post_success_hold_fraction_mean", "success_hold_detection_steps_mean", "first_success_lost_rate",
    "first_docking_step_mean", "first_docking_lost_step_mean", "first_docking_lost_rate",
    "docking_loss_position_rate", "docking_loss_orientation_rate", "docking_loss_other_rate",
    "terminal_hold_shaper", "terminal_hold_active_steps_mean", "terminal_hold_active_rate",
]

AGGREGATE_METRICS = [
    "success_rate", "entered_pos_rate", "entered_docking_rate", "success_hold_pos_rate",
    "success_hold_docking_rate", "hold_pos_steps_mean", "hold_docking_steps_mean", "d0_mean", "d1_mean",
    "e0_mean", "e1_mean", "base_drift_mean", "base_velocity_norm_mean", "base_omega_norm_mean",
    "base_attitude_error_mean", "base_constraint_success_rate", "base_constrained_reach_rate",
    "ep_len_mean", "post_success_hold_steps_mean", "post_success_hold_rate", "post_success_hold_fraction_mean",
    "success_hold_detection_steps_mean", "first_success_lost_rate", "first_docking_lost_rate",
    "docking_loss_position_rate", "docking_loss_orientation_rate", "docking_loss_other_rate",
    "terminal_hold_active_steps_mean", "terminal_hold_active_rate",
]


def perturbation_family(name: str) -> str:
    if name in {"joint_noise_0deg", "base_omega_0.00"}:
        return "nominal-equivalent"
    if name.startswith("joint_noise"):
        return "joint-noise"
    if name.startswith("target_offset"):
        return "target-offset"
    if name.startswith("base_"):
        return "base-motion"
    return "other"


def parse_mixed_rows(path: Path) -> tuple[List[Dict[str, str]], Counter]:
    with path.open(newline="") as f:
        raw_rows = list(csv.reader(f))
    if not raw_rows:
        return [], Counter()

    rows: List[Dict[str, str]] = []
    schema_counts: Counter = Counter()
    for line_number, cells in enumerate(raw_rows[1:], start=2):
        if len(cells) == len(OLD_FIELDS):
            fields = OLD_FIELDS
            schema = "old"
        elif len(cells) == len(LEGACY_NEW_FIELDS):
            fields = LEGACY_NEW_FIELDS
            schema = "new"
        elif len(cells) == len(NEW_FIELDS):
            fields = NEW_FIELDS
            schema = "base_constrained"
        elif len(cells) == len(TRACE_RESULT_FIELDS):
            fields = TRACE_RESULT_FIELDS
            schema = "trace"
        elif len(cells) == len(DIRECT_BENCHMARK_FIELDS):
            fields = DIRECT_BENCHMARK_FIELDS
            schema = "direct"
        elif len(cells) == len(ALL_FIELDS) - 2:
            fields = [field for field in ALL_FIELDS if field not in {"schema_version", "perturbation_family"}]
            schema = "trace"
        else:
            raise ValueError(f"Unexpected row width at line {line_number}: {len(cells)}")
        row = {field: "" for field in ALL_FIELDS}
        row.update(dict(zip(fields, cells)))
        row["schema_version"] = schema
        row["perturbation_family"] = perturbation_family(row.get("perturbation", ""))
        if not row.get("post_success_required_steps"):
            row["post_success_required_steps"] = "100" if row.get("post_success_hold_rate") != "" else ""
        if not row.get("post_success_hold_fraction_mean") and row.get("post_success_hold_steps_mean"):
            required = to_float(row.get("post_success_required_steps")) or 100.0
            hold_steps = to_float(row.get("post_success_hold_steps_mean")) or 0.0
            row["post_success_hold_fraction_mean"] = str(min(1.0, hold_steps / max(1.0, required)))
        rows.append(row)
        schema_counts[schema] += 1
    return rows, schema_counts


def to_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result):
        return None
    return result


def mean(values: Iterable[float | None]) -> float | None:
    finite = [value for value in values if value is not None]
    if not finite:
        return None
    return sum(finite) / len(finite)


def format_value(value: object) -> str:
    numeric = to_float(value)
    if numeric is None:
        return "" if value is None else str(value)
    return f"{numeric:.10g}"


def write_rows(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: format_value(row.get(field, "")) for field in fieldnames})


def aggregate_rows(rows: Sequence[Dict[str, str]], group_fields: Sequence[str]) -> List[Dict[str, object]]:
    grouped: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field, "") for field in group_fields)].append(row)

    output: List[Dict[str, object]] = []
    for key in sorted(grouped):
        group = grouped[key]
        result: Dict[str, object] = {field: value for field, value in zip(group_fields, key)}
        result["n"] = len(group)
        for metric in AGGREGATE_METRICS:
            result[metric] = mean(to_float(row.get(metric)) for row in group)
        output.append(result)
    return output


def normalize_and_aggregate(
    source: Path,
    normalized_output: Path,
    by_method_output: Path,
    by_perturbation_output: Path,
    by_family_output: Path,
) -> Dict[str, object]:
    rows, schema_counts = parse_mixed_rows(source)
    write_rows(normalized_output, rows, ALL_FIELDS)

    by_method = aggregate_rows(rows, ["method", "checkpoint_epoch"])
    by_perturbation = aggregate_rows(rows, ["perturbation", "method", "checkpoint_epoch"])
    by_family = aggregate_rows(rows, ["perturbation_family", "method", "checkpoint_epoch"])

    aggregate_fields = ["n", *AGGREGATE_METRICS]
    write_rows(by_method_output, by_method, ["method", "checkpoint_epoch", *aggregate_fields])
    write_rows(by_perturbation_output, by_perturbation, ["perturbation", "method", "checkpoint_epoch", *aggregate_fields])
    write_rows(by_family_output, by_family, ["perturbation_family", "method", "checkpoint_epoch", *aggregate_fields])

    return {
        "source": str(source),
        "rows": len(rows),
        "schema_counts": dict(schema_counts),
        "normalized_output": str(normalized_output),
        "by_method_output": str(by_method_output),
        "by_perturbation_output": str(by_perturbation_output),
        "by_family_output": str(by_family_output),
        "perturbation_count": len({row.get("perturbation", "") for row in rows}),
        "method_count": len({(row.get("method", ""), row.get("checkpoint_epoch", "")) for row in rows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("runs/phase_b_multiseed_perturbation.csv"))
    parser.add_argument("--normalized-output", type=Path, default=Path("runs/phase_b_multiseed_perturbation_normalized.csv"))
    parser.add_argument("--by-method-output", type=Path, default=Path("runs/phase_b_aggregate_by_method.csv"))
    parser.add_argument("--by-perturbation-output", type=Path, default=Path("runs/phase_b_aggregate_by_perturbation.csv"))
    parser.add_argument("--by-family-output", type=Path, default=Path("runs/phase_b_aggregate_by_family.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("runs/phase_b_normalization_summary.json"))
    args = parser.parse_args()

    summary = normalize_and_aggregate(
        args.source,
        args.normalized_output,
        args.by_method_output,
        args.by_perturbation_output,
        args.by_family_output,
    )
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
