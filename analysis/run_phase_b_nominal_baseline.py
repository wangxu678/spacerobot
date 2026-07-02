#!/usr/bin/env python3
"""Run nominal Phase B baseline evaluations using the zero-perturbation protocol."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "perturbation_benchmark.py"
DEFAULT_OUTPUT = ROOT / "runs" / "phase_b_nominal_baseline.csv"
BRAMP_RUN_TEMPLATE = (
    "stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_"
    "g2.0_ws10_reg0.001_seed{seed}"
)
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
    "ep_len_mean",
    "post_success_hold_steps_mean",
    "post_success_hold_rate",
    "success_hold_detection_steps_mean",
    "first_success_lost_rate",
]


@dataclass(frozen=True)
class Condition:
    method: str
    seed: int
    checkpoint_epoch: str
    checkpoint_path: str
    perturbation: str = "joint_noise_0deg"

    @property
    def key(self) -> Tuple[str, str, str, str]:
        return (self.method, str(self.seed), self.checkpoint_epoch, self.perturbation)


def parse_csv_list(value: str, cast=str) -> List:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def read_completed(path: Path) -> set[Tuple[str, str, str, str]]:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {(r["method"], r["seed"], r["checkpoint_epoch"], r["perturbation"]) for r in csv.DictReader(f)}


def build_conditions(seeds: Sequence[int], checkpoint_epochs: Sequence[int]) -> List[Condition]:
    conditions = []
    for seed in seeds:
        conditions.append(Condition("prior-only", seed, "analytic", ""))
        for epoch in checkpoint_epochs:
            ckpt = ROOT / "runs" / BRAMP_RUN_TEMPLATE.format(seed=seed) / f"model_epoch{epoch}.pt"
            conditions.append(Condition("bramp", seed, str(epoch), str(ckpt)))
    return conditions


def command_for(condition: Condition, args: argparse.Namespace, tmp_csv: Path) -> List[str]:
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
        "joint_noise_0deg",
        "--perturb-seed",
        str(condition.seed),
    ]
    if condition.method == "bramp":
        command.extend(["--checkpoint", condition.checkpoint_path])
    else:
        command.append("--prior-only")
    if args.residual_action:
        command.append("--residual-action")
    return command


def normalize(row: Dict[str, str], condition: Condition, args: argparse.Namespace) -> Dict[str, object]:
    output = {field: row.get(field, "") for field in RESULT_FIELDS}
    output.update({
        "method": condition.method,
        "seed": condition.seed,
        "checkpoint_epoch": condition.checkpoint_epoch,
        "checkpoint_path": condition.checkpoint_path,
        "perturbation": "joint_noise_0deg",
        "episodes": args.episodes,
        "max_ep_len": args.max_ep_len,
        "prior_gain": args.prior_gain,
        "rl_weight": args.rl_weight,
        "prior_scale_factor": args.prior_scale_factor,
        "residual_action": int(args.residual_action),
    })
    return output


def append_rows(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def read_result(tmp_csv: Path, condition: Condition, args: argparse.Namespace) -> Dict[str, object]:
    with tmp_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    matched = [row for row in rows if row["method"] == condition.method and row["perturbation"] == "joint_noise_0deg"]
    if len(matched) != 1:
        raise RuntimeError(f"Expected one nominal row for {condition}, found {len(matched)}")
    return normalize(matched[0], condition, args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="7,42,123")
    parser.add_argument("--checkpoint-epochs", default="25,39")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-ep-len", type=int, default=300)
    parser.add_argument("--prior-gain", type=float, default=2.0)
    parser.add_argument("--rl-weight", type=float, default=0.04)
    parser.add_argument("--prior-scale-factor", type=float, default=1.0)
    parser.add_argument("--residual-action", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conditions = build_conditions(parse_csv_list(args.seeds, int), parse_csv_list(args.checkpoint_epochs, int))
    missing = [condition.checkpoint_path for condition in conditions if condition.method == "bramp" and not Path(condition.checkpoint_path).exists()]
    if missing:
        raise FileNotFoundError("\n".join(missing[:10]))
    completed = read_completed(args.output)
    pending = [condition for condition in conditions if condition.key not in completed]
    print(f"[PhaseBNominal] total={len(conditions)} completed={len(completed)} pending={len(pending)} output={args.output}")
    if args.dry_run:
        for condition in pending:
            print(condition)
        return

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/root/.mujoco/mujoco210/bin:" + env.get("LD_LIBRARY_PATH", "")
    for idx, condition in enumerate(pending, start=1):
        print(f"[PhaseBNominal] ({idx}/{len(pending)}) running {condition}")
        with tempfile.TemporaryDirectory(prefix="phase_b_nominal_") as tmpdir:
            tmp_csv = Path(tmpdir) / "condition.csv"
            subprocess.run(command_for(condition, args, tmp_csv), cwd=str(ROOT), env=env, check=True)
            append_rows(args.output, [read_result(tmp_csv, condition, args)])
        print(f"[PhaseBNominal] recorded {condition.key}")


if __name__ == "__main__":
    main()
