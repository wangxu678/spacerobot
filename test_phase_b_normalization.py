import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = ROOT / "analysis" / "normalize_phase_b_results.py"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _write_mixed_schema_csv(path: Path) -> None:
    old_fields = [
        "method", "seed", "checkpoint_epoch", "checkpoint_path", "perturbation", "episodes", "max_ep_len",
        "prior_gain", "rl_weight", "prior_scale_factor", "residual_action", "success_rate", "success_std",
        "entered_pos_rate", "entered_docking_rate", "success_hold_pos_rate", "success_hold_docking_rate",
        "hold_pos_steps_mean", "hold_docking_steps_mean", "d0_mean", "d1_mean", "e0_mean", "e1_mean",
        "ep_len_mean", "post_success_hold_steps_mean", "post_success_hold_rate",
        "success_hold_detection_steps_mean", "first_success_lost_rate",
    ]
    new_fields = [
        "method", "seed", "checkpoint_epoch", "checkpoint_path", "perturbation", "episodes", "max_ep_len",
        "prior_gain", "rl_weight", "prior_scale_factor", "residual_action", "success_rate", "success_std",
        "entered_pos_rate", "entered_docking_rate", "success_hold_pos_rate", "success_hold_docking_rate",
        "hold_pos_steps_mean", "hold_docking_steps_mean", "d0_mean", "d1_mean", "e0_mean", "e1_mean",
        "base_drift_mean", "base_velocity_norm_mean", "base_omega_norm_mean", "ep_len_mean",
        "post_success_hold_steps_mean", "post_success_required_steps", "post_success_hold_rate",
        "post_success_hold_fraction_mean", "success_hold_detection_steps_mean", "first_success_lost_rate",
    ]
    old_row = {
        "method": "prior-only", "seed": "7", "checkpoint_epoch": "analytic", "checkpoint_path": "",
        "perturbation": "joint_noise_2deg", "episodes": "30", "max_ep_len": "300", "prior_gain": "2.0",
        "rl_weight": "0.04", "prior_scale_factor": "1.0", "residual_action": "0", "success_rate": "0.1",
        "success_std": "0.2", "entered_pos_rate": "1.0", "entered_docking_rate": "0.8",
        "success_hold_pos_rate": "0.5", "success_hold_docking_rate": "0.1", "hold_pos_steps_mean": "20",
        "hold_docking_steps_mean": "8", "d0_mean": "0.12", "d1_mean": "0.13", "e0_mean": "0.2",
        "e1_mean": "0.3", "ep_len_mean": "200", "post_success_hold_steps_mean": "8",
        "post_success_hold_rate": "0.0", "success_hold_detection_steps_mean": "8", "first_success_lost_rate": "0.4",
    }
    new_row = {
        "method": "bramp", "seed": "7", "checkpoint_epoch": "25", "checkpoint_path": "ckpt.pt",
        "perturbation": "base_v_0.03", "episodes": "30", "max_ep_len": "300", "prior_gain": "2.0",
        "rl_weight": "0.04", "prior_scale_factor": "1.0", "residual_action": "0", "success_rate": "0.0",
        "success_std": "0.0", "entered_pos_rate": "0.2", "entered_docking_rate": "0.1",
        "success_hold_pos_rate": "0.0", "success_hold_docking_rate": "0.0", "hold_pos_steps_mean": "3",
        "hold_docking_steps_mean": "1", "d0_mean": "3.0", "d1_mean": "3.1", "e0_mean": "0.5",
        "e1_mean": "0.55", "base_drift_mean": "3.5", "base_velocity_norm_mean": "0.03",
        "base_omega_norm_mean": "0.017", "ep_len_mean": "290", "post_success_hold_steps_mean": "0",
        "post_success_required_steps": "100", "post_success_hold_rate": "0.0", "post_success_hold_fraction_mean": "0.0",
        "success_hold_detection_steps_mean": "0", "first_success_lost_rate": "0.0",
    }
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=old_fields)
        writer.writeheader()
        writer.writerow(old_row)
        f.write(",".join(new_row[field] for field in new_fields) + "\n")


def test_normalize_phase_b_results_handles_mixed_schema(tmp_path):
    module = _load_module(SCRIPT_PATH, "normalize_phase_b_results")
    raw = tmp_path / "mixed.csv"
    normalized = tmp_path / "normalized.csv"
    by_method = tmp_path / "by_method.csv"
    by_perturbation = tmp_path / "by_perturbation.csv"
    by_family = tmp_path / "by_family.csv"
    _write_mixed_schema_csv(raw)

    summary = module.normalize_and_aggregate(raw, normalized, by_method, by_perturbation, by_family)

    assert summary["rows"] == 2
    assert summary["schema_counts"] == {"old": 1, "new": 1}
    with normalized.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert "post_success_hold_fraction_mean" in rows[0]
    assert "base_constrained_reach_rate" in rows[0]
    assert "base_constraint_success_rate" in rows[0]
    assert "base_attitude_error_mean" in rows[0]
    assert rows[0]["schema_version"] == "old"
    assert rows[1]["schema_version"] == "new"
    assert rows[1]["perturbation_family"] == "base-motion"
    assert rows[0]["base_velocity_norm_mean"] == ""

    with by_method.open(newline="") as f:
        method_rows = list(csv.DictReader(f))
    labels = {(row["method"], row["checkpoint_epoch"]) for row in method_rows}
    assert ("prior-only", "analytic") in labels
    assert ("bramp", "25") in labels

    with by_family.open(newline="") as f:
        family_rows = list(csv.DictReader(f))
    assert {row["perturbation_family"] for row in family_rows} == {"joint-noise", "base-motion"}


def test_normalize_phase_b_results_handles_direct_benchmark_schema(tmp_path):
    module = _load_module(SCRIPT_PATH, "normalize_phase_b_results_direct")
    raw = tmp_path / "direct.csv"
    normalized = tmp_path / "normalized.csv"
    by_method = tmp_path / "by_method.csv"
    by_perturbation = tmp_path / "by_perturbation.csv"
    by_family = tmp_path / "by_family.csv"
    fields = [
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
    row = {field: "0" for field in fields}
    row.update({
        "method": "prior-only",
        "perturbation": "base_omega_0.01",
        "base_constrained_reach_rate": "0.5",
        "base_constraint_success_rate": "0.5",
        "base_attitude_error_mean": "0.18",
        "success_mode": "base_constrained_reach",
        "base_attitude_threshold": "0.2",
        "base_omega_threshold": "0.03",
        "base_drift_threshold": "0.5",
    })
    with raw.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)

    summary = module.normalize_and_aggregate(raw, normalized, by_method, by_perturbation, by_family)

    assert summary["rows"] == 1
    assert summary["schema_counts"] == {"direct": 1}
    with normalized.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["schema_version"] == "direct"
    assert rows[0]["base_constrained_reach_rate"] == "0.5"
    assert rows[0]["success_mode"] == "base_constrained_reach"
