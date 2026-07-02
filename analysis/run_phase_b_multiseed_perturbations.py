#!/usr/bin/env python3
"""Resume-able multi-seed perturbation benchmark driver for Stage-1 Phase B.

The driver runs one condition at a time through ``perturbation_benchmark.py`` and
appends normalized rows to a single CSV. Existing condition rows are skipped, so
interrupted runs can be resumed safely.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "perturbation_benchmark.py"
DEFAULT_OUTPUT = ROOT / "runs" / "phase_b_multiseed_perturbation.csv"

BRAMP_RUN_TEMPLATE = (
    "stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_"
    "g2.0_ws10_reg0.001_seed{seed}"
)

DEFAULT_PERTURBATIONS = [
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

RESULT_FIELDS = [
    "method",
    "seed",
    "checkpoint_epoch",
    "checkpoint_path",
    "perturbation",
    "episodes",
    "max_ep_len",
    "prior_gain",
    "rl_weight",
    "prior_scale_factor",
    "residual_action",
    "success_rate",
    "success_std",
    "entered_pos_rate",
    "entered_docking_rate",
    "success_hold_pos_rate",
    "success_hold_docking_rate",
    "hold_pos_steps_mean",
    "hold_docking_steps_mean",
    "d0_mean",
    "d1_mean",
    "e0_mean",
    "e1_mean",
    "base_drift_mean",
    "base_velocity_norm_mean",
    "base_omega_norm_mean",
    "base_attitude_error_mean",
    "base_constraint_success_rate",
    "base_constrained_reach_rate",
    "success_mode",
    "base_attitude_threshold",
    "base_omega_threshold",
    "base_drift_threshold",
    "ep_len_mean",
    "post_success_hold_steps_mean",
    "post_success_required_steps",
    "post_success_hold_rate",
    "post_success_hold_fraction_mean",
    "success_hold_detection_steps_mean",
    "first_success_lost_rate",
    "first_docking_step_mean",
    "first_docking_lost_step_mean",
    "first_docking_lost_rate",
    "docking_loss_position_rate",
    "docking_loss_orientation_rate",
    "docking_loss_other_rate",
    "terminal_hold_shaper",
    "terminal_hold_active_steps_mean",
    "terminal_hold_active_rate",
]


@dataclass(frozen=True)
class Condition:
    method: str
    seed: int
    checkpoint_epoch: str
    checkpoint_path: str
    perturbation: str

    @property
    def key(self) -> Tuple[str, str, str, str]:
        return (self.method, str(self.seed), self.checkpoint_epoch, self.perturbation)


def parse_csv_list(value: str, cast=str) -> List:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def read_completed(path: Path) -> Set[Tuple[str, str, str, str]]:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return {
            (row["method"], row["seed"], row["checkpoint_epoch"], row["perturbation"])
            for row in reader
        }


def append_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_conditions(seeds: Sequence[int], checkpoint_epochs: Sequence[int], perturbations: Sequence[str]) -> List[Condition]:
    conditions: List[Condition] = []
    for seed in seeds:
        for perturbation in perturbations:
            conditions.append(Condition("prior-only", seed, "analytic", "", perturbation))
        for epoch in checkpoint_epochs:
            ckpt = ROOT / "runs" / BRAMP_RUN_TEMPLATE.format(seed=seed) / f"model_epoch{epoch}.pt"
            for perturbation in perturbations:
                conditions.append(Condition("bramp", seed, str(epoch), str(ckpt), perturbation))
    return conditions


def command_for_condition(condition: Condition, args: argparse.Namespace, tmp_csv: Path) -> List[str]:
    command = [
        sys.executable,
        str(BENCHMARK),
        "--episodes",
        str(args.episodes),
        "--max-ep-len",
        str(args.max_ep_len),
        "--output",
        str(tmp_csv),
        "--prior-gain",
        str(args.prior_gain),
        "--rl-weight",
        str(args.rl_weight),
        "--prior-scale-factor",
        str(args.prior_scale_factor),
        "--perturbations",
        condition.perturbation,
        "--perturb-seed",
        str(condition.seed),
        "--post-success-steps",
        str(args.post_success_steps),
        "--success-mode",
        str(getattr(args, "success_mode", "docking_hold")),
        "--base-attitude-threshold",
        str(getattr(args, "base_attitude_threshold", 0.20)),
        "--base-omega-threshold",
        str(getattr(args, "base_omega_threshold", 0.03)),
        "--base-drift-threshold",
        str(getattr(args, "base_drift_threshold", 0.50)),
    ]
    if getattr(args, "terminal_hold_shaper", False):
        command.extend([
            "--terminal-hold-shaper",
            "--terminal-hold-activation-distance",
            str(args.terminal_hold_activation_distance),
            "--terminal-hold-position-scale",
            str(args.terminal_hold_position_scale),
            "--terminal-hold-orientation-scale",
            str(args.terminal_hold_orientation_scale),
            "--terminal-hold-guard-threshold",
            str(args.terminal_hold_guard_threshold),
            "--terminal-hold-guard-orientation-scale",
            str(args.terminal_hold_guard_orientation_scale),
            "--terminal-hold-smoothing",
            str(args.terminal_hold_smoothing),
        ])
        if getattr(args, "terminal_hold_require_entered_docking", True):
            command.append("--terminal-hold-require-entered-docking")
        else:
            command.append("--terminal-hold-no-require-entered-docking")
    if condition.method == "bramp":
        command.extend(["--no-prior-only", "--checkpoint", condition.checkpoint_path])
    else:
        command.append("--prior-only")
    if args.residual_action:
        command.append("--residual-action")
    return command


def normalize_row(row: Dict[str, str], condition: Condition, args: argparse.Namespace) -> Dict[str, object]:
    normalized = {field: row.get(field, "") for field in RESULT_FIELDS}
    normalized.update(
        {
            "method": condition.method,
            "seed": condition.seed,
            "checkpoint_epoch": condition.checkpoint_epoch,
            "checkpoint_path": condition.checkpoint_path,
            "perturbation": condition.perturbation,
            "episodes": args.episodes,
            "max_ep_len": args.max_ep_len,
            "prior_gain": args.prior_gain,
            "rl_weight": args.rl_weight,
            "prior_scale_factor": args.prior_scale_factor,
            "success_mode": getattr(args, "success_mode", "docking_hold"),
            "base_attitude_threshold": getattr(args, "base_attitude_threshold", 0.20),
            "base_omega_threshold": getattr(args, "base_omega_threshold", 0.03),
            "base_drift_threshold": getattr(args, "base_drift_threshold", 0.50),
            "post_success_required_steps": args.post_success_steps,
            "terminal_hold_shaper": int(getattr(args, "terminal_hold_shaper", False)),
            "residual_action": int(args.residual_action),
        }
    )
    return normalized


def read_single_condition_rows(tmp_csv: Path, condition: Condition, args: argparse.Namespace) -> List[Dict[str, object]]:
    with tmp_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    matched = [row for row in rows if row.get("method") == condition.method and row.get("perturbation") == condition.perturbation]
    if len(matched) != 1:
        raise RuntimeError(f"Expected exactly one row for {condition}, found {len(matched)} in {tmp_csv}")
    return [normalize_row(matched[0], condition, args)]


def validate_conditions(conditions: Iterable[Condition]) -> None:
    missing = [c.checkpoint_path for c in conditions if c.method == "bramp" and not Path(c.checkpoint_path).exists()]
    if missing:
        sample = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing B+ramp checkpoints:\n{sample}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="7,42,123", help="Comma-separated protocol seeds")
    parser.add_argument("--checkpoint-epochs", default="25,39", help="Comma-separated B+ramp checkpoint epochs")
    parser.add_argument("--perturbations", default=",".join(DEFAULT_PERTURBATIONS))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-ep-len", type=int, default=300)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prior-gain", type=float, default=2.0)
    parser.add_argument("--rl-weight", type=float, default=0.04)
    parser.add_argument("--prior-scale-factor", type=float, default=1.0)
    parser.add_argument("--post-success-steps", type=int, default=100)
    parser.add_argument("--success-mode", choices=["docking_hold", "base_constrained_reach"], default="docking_hold")
    parser.add_argument("--base-attitude-threshold", type=float, default=0.20)
    parser.add_argument("--base-omega-threshold", type=float, default=0.03)
    parser.add_argument("--base-drift-threshold", type=float, default=0.50)
    parser.add_argument("--terminal-hold-shaper", action="store_true")
    parser.add_argument("--terminal-hold-activation-distance", type=float, default=0.10)
    parser.add_argument("--terminal-hold-position-scale", type=float, default=1.0)
    parser.add_argument("--terminal-hold-orientation-scale", type=float, default=1.0)
    parser.add_argument("--terminal-hold-guard-threshold", type=float, default=0.15)
    parser.add_argument("--terminal-hold-guard-orientation-scale", type=float, default=1.0)
    parser.add_argument("--terminal-hold-smoothing", type=float, default=0.25)
    parser.add_argument("--terminal-hold-require-entered-docking", action="store_true", default=True)
    parser.add_argument("--terminal-hold-no-require-entered-docking", dest="terminal_hold_require_entered_docking", action="store_false")
    parser.add_argument("--residual-action", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = parse_csv_list(args.seeds, int)
    checkpoint_epochs = parse_csv_list(args.checkpoint_epochs, int)
    perturbations = parse_csv_list(args.perturbations, str)
    conditions = build_conditions(seeds, checkpoint_epochs, perturbations)

    completed = read_completed(args.output)
    pending = [condition for condition in conditions if condition.key not in completed]

    print(f"[PhaseB] total={len(conditions)} completed={len(completed)} pending={len(pending)} output={args.output}")
    if args.dry_run:
        for condition in pending:
            print(f"[PhaseB] pending {condition}")
        return

    validate_conditions(pending)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/root/.mujoco/mujoco210/bin:" + env.get("LD_LIBRARY_PATH", "")

    for idx, condition in enumerate(pending, start=1):
        print(f"[PhaseB] ({idx}/{len(pending)}) running {condition}")
        with tempfile.TemporaryDirectory(prefix="phase_b_pert_") as tmpdir:
            tmp_csv = Path(tmpdir) / "condition.csv"
            subprocess.run(command_for_condition(condition, args, tmp_csv), cwd=str(ROOT), env=env, check=True)
            append_rows(args.output, read_single_condition_rows(tmp_csv, condition, args))
        print(f"[PhaseB] recorded {condition.key}")


if __name__ == "__main__":
    main()
