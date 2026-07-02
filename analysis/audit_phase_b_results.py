#!/usr/bin/env python3
"""Audit Phase B aggregate benchmark results for protocol integrity."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "runs" / "phase_b_multiseed_perturbation.csv"
DEFAULT_TXT = ROOT / "runs" / "phase_b_multiseed_perturbation_audit.txt"
DEFAULT_CSV = ROOT / "runs" / "phase_b_multiseed_perturbation_audit.csv"

EXPECTED_SEEDS = {"7", "42", "123"}
EXPECTED_CHECKPOINT_EPOCHS = {"25", "39"}
EXPECTED_PERTURBATIONS = {
    "joint_noise_5deg",
    "joint_noise_10deg",
    "target_offset_0.02",
    "target_offset_0.05",
    "base_omega_0.03",
    "base_v_0.01",
}
RATE_FIELDS = [
    "success_rate",
    "entered_pos_rate",
    "entered_docking_rate",
    "success_hold_pos_rate",
    "success_hold_docking_rate",
    "post_success_hold_rate",
    "first_success_lost_rate",
]
PROTOCOL_FIELDS = {
    "episodes": "30",
    "max_ep_len": "300",
    "prior_gain": "2.0",
    "rl_weight": "0.04",
    "prior_scale_factor": "1.0",
    "residual_action": "0",
}


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def condition_key(row: Dict[str, str]) -> Tuple[str, str, str, str]:
    return (row["method"], row["seed"], row["checkpoint_epoch"], row["perturbation"])


def expected_keys() -> set[Tuple[str, str, str, str]]:
    keys = set()
    for seed in EXPECTED_SEEDS:
        for perturbation in EXPECTED_PERTURBATIONS:
            keys.add(("prior-only", seed, "analytic", perturbation))
            for epoch in EXPECTED_CHECKPOINT_EPOCHS:
                keys.add(("bramp", seed, epoch, perturbation))
    return keys


def add_issue(issues: List[Dict[str, str]], issue_type: str, key: str, detail: str) -> None:
    issues.append({"issue_type": issue_type, "key": key, "detail": detail})


def audit_rows(rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    expected = expected_keys()
    observed = [condition_key(row) for row in rows]
    observed_set = set(observed)

    if len(rows) != 54:
        add_issue(issues, "row_count", "file", f"expected 54 rows, found {len(rows)}")

    duplicate_keys = [key for key, count in Counter(observed).items() if count > 1]
    for key in sorted(duplicate_keys):
        add_issue(issues, "duplicate_keys", repr(key), f"count={Counter(observed)[key]}")

    for key in sorted(expected - observed_set):
        add_issue(issues, "missing_conditions", repr(key), "expected condition is absent")

    for key in sorted(observed_set - expected):
        add_issue(issues, "unexpected_conditions", repr(key), "condition is outside the Phase B protocol")

    for row_idx, row in enumerate(rows, start=2):
        key = repr(condition_key(row))
        if row.get("method") == "bramp":
            ckpt = Path(row.get("checkpoint_path", ""))
            if not ckpt.exists():
                add_issue(issues, "checkpoint_missing", key, str(ckpt))
        elif row.get("checkpoint_path"):
            add_issue(issues, "protocol_mismatch", key, "prior-only row should not have checkpoint_path")

        for field, expected_value in PROTOCOL_FIELDS.items():
            if row.get(field) != expected_value:
                add_issue(issues, "protocol_mismatch", key, f"{field}={row.get(field)!r}, expected {expected_value!r}")

        for field in RATE_FIELDS:
            try:
                value = float(row[field])
            except (KeyError, ValueError) as exc:
                add_issue(issues, "rate_parse_error", key, f"{field}: {exc}")
                continue
            if not 0.0 <= value <= 1.0:
                add_issue(issues, "rate_out_of_range", key, f"{field}={value}")

        try:
            success = float(row["success_rate"])
            hold = float(row["success_hold_docking_rate"])
            post = float(row["post_success_hold_rate"])
        except (KeyError, ValueError):
            continue
        if hold > success + 1e-9:
            add_issue(issues, "metric_relation", key, f"hold_docking_rate {hold} > success_rate {success}")
        if post > hold + 1e-9:
            add_issue(issues, "metric_relation", key, f"post_success_hold_rate {post} > success_hold_docking_rate {hold}")

        for field in ["d0_mean", "d1_mean", "e0_mean", "e1_mean", "ep_len_mean"]:
            try:
                float(row[field])
            except (KeyError, ValueError) as exc:
                add_issue(issues, "numeric_parse_error", key, f"row {row_idx} {field}: {exc}")

    return issues


def write_issue_csv(path: Path, issues: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["issue_type", "key", "detail"])
        writer.writeheader()
        writer.writerows(issues)


def write_text_report(path: Path, rows: Sequence[Dict[str, str]], issues: Sequence[Dict[str, str]]) -> None:
    by_method = Counter(row["method"] for row in rows)
    by_seed = Counter(row["seed"] for row in rows)
    by_epoch = Counter(row["checkpoint_epoch"] for row in rows)
    by_pert = Counter(row["perturbation"] for row in rows)
    issue_counts = Counter(issue["issue_type"] for issue in issues)
    lines = [
        "# Phase B multiseed perturbation audit",
        "",
        f"Input rows: {len(rows)}",
        f"Expected rows: 54",
        f"Status: {'PASS' if not issues else 'FAIL'}",
        "",
        "## Counts",
        f"by_method: {dict(sorted(by_method.items()))}",
        f"by_seed: {dict(sorted(by_seed.items()))}",
        f"by_checkpoint_epoch: {dict(sorted(by_epoch.items()))}",
        f"by_perturbation: {dict(sorted(by_pert.items()))}",
        "",
        "## Issue counts",
        f"{dict(sorted(issue_counts.items())) if issue_counts else {}}",
        "",
        "## Issues",
    ]
    if issues:
        lines.extend(f"- {i['issue_type']}: {i['key']} :: {i['detail']}" for i in issues)
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--txt-output", type=Path, default=DEFAULT_TXT)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    rows = read_rows(args.input)
    issues = audit_rows(rows)
    write_issue_csv(args.csv_output, issues)
    write_text_report(args.txt_output, rows, issues)
    print(f"[PhaseBAudit] rows={len(rows)} issues={len(issues)}")
    print(f"[PhaseBAudit] wrote {args.txt_output}")
    print(f"[PhaseBAudit] wrote {args.csv_output}")
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
