#!/usr/bin/env python3
"""Trace one Stage-1 hybrid GJM episode step by step."""
import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT.parent / "spacerobot-venv" / "lib" / "python3.11" / "site-packages"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "RL_algorithms" / "Torch" / "MARL_SAC"))
sys.path.insert(0, str(PROJECT_ROOT / "utils"))

import gym
import numpy as np

import SpaceRobotEnv  # noqa: F401
from controllers import Stage1HybridConfig, Stage1HybridGJMController
from perturbation_benchmark import parse_step_result


def make_env():
    try:
        return gym.make("SpaceRobotQuadArm-v0", disable_env_checker=True).unwrapped
    except TypeError:
        return gym.make("SpaceRobotQuadArm-v0").unwrapped


def metric_row(env, step, info, controller):
    rdict = info.get("reward_dict", {})
    diag = controller.last_diagnostics
    try:
        e0 = float(env._compute_orientation_error(0))
        e1 = float(env._compute_orientation_error(1))
    except Exception:
        e0 = 999.0
        e1 = 999.0
    return {
        "step": step,
        "phase": controller.last_phase,
        "d0": float(rdict.get("d0", diag.get("d0", 999.0))),
        "d1": float(rdict.get("d1", diag.get("d1", 999.0))),
        "e0": e0,
        "e1": e1,
        "base_velocity": float(diag.get("base_velocity", 0.0)),
        "terminal_ori_scale": float(diag.get("terminal_ori_scale", 0.0)),
        "terminal_pos_scale": float(diag.get("terminal_pos_scale", 0.0)),
        "terminal_tube_servo_arm0": float(diag.get("terminal_tube_servo_arm0", 0.0)),
        "terminal_tube_servo_arm1": float(diag.get("terminal_tube_servo_arm1", 0.0)),
        "terminal_safety_score": float(diag.get("terminal_safety_score", -1.0)),
        "terminal_safety_safe_candidate_count": int(diag.get("terminal_safety_safe_candidate_count", -1)),
        "entered_pos": int(bool(rdict.get("entered_pos_10cm", 0.0))),
        "entered_docking": int(bool(rdict.get("entered_docking_relaxed", 0.0))),
        "hold_pos_steps": int(rdict.get("hold_pos_10cm_steps", 0.0)),
        "hold_docking_steps": int(rdict.get("hold_docking_relaxed_steps", 0.0)),
        "max_hold_pos_steps": int(rdict.get("max_hold_pos_10cm_steps", 0.0)),
        "max_hold_docking_steps": int(rdict.get("max_hold_docking_relaxed_steps", 0.0)),
        "success_hold_docking": int(bool(rdict.get("success_hold_docking_relaxed", 0.0))),
        "action_norm": float(np.linalg.norm(controller.last_action)) if controller.last_action is not None else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/hybrid_gjm_trace.csv"))
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--continue-after-success", action="store_true")
    parser.add_argument("--terminal-ori-scale", type=float, default=None)
    parser.add_argument("--terminal-guard-threshold", type=float, default=None)
    parser.add_argument("--terminal-guard-ori-scale", type=float, default=None)
    parser.add_argument("--terminal-boost-threshold", type=float, default=None)
    parser.add_argument("--terminal-boost-ori-scale", type=float, default=None)
    parser.add_argument("--enable-terminal-tube-servo", action="store_true")
    parser.add_argument("--terminal-tube-trend-threshold", type=float, default=None)
    parser.add_argument("--terminal-tube-boundary-threshold", type=float, default=None)
    parser.add_argument("--terminal-tube-position-scale", type=float, default=None)
    parser.add_argument("--terminal-tube-boundary-ori-scale", type=float, default=None)
    parser.add_argument("--terminal-tube-trend-ori-scale", type=float, default=None)
    parser.add_argument("--terminal-tube-max-action-norm", type=float, default=None)
    parser.add_argument("--disable-terminal-safety-shield", action="store_true")
    parser.add_argument("--terminal-safety-activation-threshold", type=float, default=None)
    parser.add_argument("--terminal-safety-trend-activation-threshold", type=float, default=None)
    parser.add_argument("--terminal-safety-refinement-rounds", type=int, default=None)
    parser.add_argument("--enable-terminal-safety-rescue", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    env = make_env()
    try:
        env.seed(args.seed)
    except Exception:
        pass
    try:
        env.action_space.seed(args.seed)
    except Exception:
        pass

    config_kwargs = {}
    if args.terminal_ori_scale is not None:
        config_kwargs["terminal_ori_scale"] = args.terminal_ori_scale
    if args.terminal_guard_threshold is not None:
        config_kwargs["terminal_guard_threshold"] = args.terminal_guard_threshold
    if args.terminal_guard_ori_scale is not None:
        config_kwargs["terminal_guard_ori_scale"] = args.terminal_guard_ori_scale
    if args.terminal_boost_threshold is not None:
        config_kwargs["terminal_boost_threshold"] = args.terminal_boost_threshold
    if args.terminal_boost_ori_scale is not None:
        config_kwargs["terminal_boost_ori_scale"] = args.terminal_boost_ori_scale
    if args.enable_terminal_tube_servo:
        config_kwargs["terminal_tube_servo_enabled"] = True
    if args.terminal_tube_trend_threshold is not None:
        config_kwargs["terminal_tube_trend_threshold"] = args.terminal_tube_trend_threshold
    if args.terminal_tube_boundary_threshold is not None:
        config_kwargs["terminal_tube_boundary_threshold"] = args.terminal_tube_boundary_threshold
    if args.terminal_tube_position_scale is not None:
        config_kwargs["terminal_tube_position_scale"] = args.terminal_tube_position_scale
    if args.terminal_tube_boundary_ori_scale is not None:
        config_kwargs["terminal_tube_boundary_ori_scale"] = args.terminal_tube_boundary_ori_scale
    if args.terminal_tube_trend_ori_scale is not None:
        config_kwargs["terminal_tube_trend_ori_scale"] = args.terminal_tube_trend_ori_scale
    if args.terminal_tube_max_action_norm is not None:
        config_kwargs["terminal_tube_max_action_norm"] = args.terminal_tube_max_action_norm
    if args.disable_terminal_safety_shield:
        config_kwargs["terminal_safety_shield_enabled"] = False
    if args.terminal_safety_activation_threshold is not None:
        config_kwargs["terminal_safety_activation_threshold"] = args.terminal_safety_activation_threshold
    if args.terminal_safety_trend_activation_threshold is not None:
        config_kwargs["terminal_safety_trend_activation_threshold"] = args.terminal_safety_trend_activation_threshold
    if args.terminal_safety_refinement_rounds is not None:
        config_kwargs["terminal_safety_refinement_rounds"] = args.terminal_safety_refinement_rounds
    if args.enable_terminal_safety_rescue:
        config_kwargs["terminal_safety_rescue_enabled"] = True

    obs_dict = env.reset()
    obs = obs_dict["observation"]
    controller = Stage1HybridGJMController(Stage1HybridConfig(**config_kwargs))
    controller.reset()

    rows = []
    info = {}
    first_success_seen = False
    first_success_lost = False
    first_success_step = None
    for step in range(1, args.steps + 1):
        action = controller.act(env, obs)
        next_obs, reward, done, info = parse_step_result(env.step(action))
        obs = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
        row = metric_row(env, step, info, controller)
        if row["success_hold_docking"] and not first_success_seen:
            first_success_seen = True
            first_success_step = step
        if first_success_seen and not row["success_hold_docking"]:
            first_success_lost = True
            if row["d0"] >= 0.10 or row["d1"] >= 0.10:
                row["lost_reason"] = "position"
            elif row["e0"] >= 0.20 or row["e1"] >= 0.20:
                row["lost_reason"] = "orientation"
            else:
                row["lost_reason"] = "hold_counter"
        else:
            row["lost_reason"] = ""
        row["first_success_lost"] = int(first_success_lost)
        row["first_success_step"] = int(first_success_step or 0)
        rows.append(row)
        if step % args.log_every == 0 or row["success_hold_docking"] or row["lost_reason"]:
            print(
                f"step={step:04d} phase={row['phase']} "
                f"d=({row['d0']:.3f},{row['d1']:.3f}) e=({row['e0']:.3f},{row['e1']:.3f}) "
                f"hold={row['hold_docking_steps']} max_hold={row['max_hold_docking_steps']} "
                f"base_v={row['base_velocity']:.3f} action={row['action_norm']:.3f} "
                f"ori_scale={row['terminal_ori_scale']:.2f} tube=({row['terminal_tube_servo_arm0']:.2f},{row['terminal_tube_servo_arm1']:.2f}) "
                f"safe={row['terminal_safety_safe_candidate_count']} "
                f"score={row['terminal_safety_score']:.3f} lost={row['lost_reason']}"
            )
        if done and not args.continue_after_success:
            break
        if first_success_lost:
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"trace saved to {args.output}")
    env.close()


if __name__ == "__main__":
    main()
