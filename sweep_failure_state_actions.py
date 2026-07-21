#!/usr/bin/env python3
"""Sweep one-step actions from a pre-loss Stage-1 hold state."""
import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Dict, Iterable, List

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


def parse_float_list(value: str) -> List[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def snapshot_sim_state(env) -> Dict[str, object]:
    last_actions = getattr(env, "_last_actions", None)
    return {
        "sim_state": copy.deepcopy(env.sim.get_state()),
        "qpos": env.sim.data.qpos.copy(),
        "qvel": env.sim.data.qvel.copy(),
        "ctrl": env.sim.data.ctrl.copy(),
        "actuator_force": env.sim.data.actuator_force.copy(),
        "last_actions": None if last_actions is None else last_actions.copy(),
        "counters": Stage1HybridGJMController._snapshot_env_counters(env),
    }


def restore_sim_state(env, snapshot: Dict[str, object]) -> None:
    env.sim.set_state(snapshot["sim_state"])
    env.sim.data.qpos[:] = snapshot["qpos"]
    env.sim.data.qvel[:] = snapshot["qvel"]
    env.sim.data.ctrl[:] = snapshot["ctrl"]
    env.sim.data.actuator_force[:] = snapshot["actuator_force"]
    env.sim.forward()
    Stage1HybridGJMController._restore_env_counters(env, snapshot["counters"])
    if snapshot["last_actions"] is not None:
        env._last_actions = snapshot["last_actions"].copy()


def score_info(info: dict) -> Dict[str, float]:
    rdict = info.get("reward_dict", {})
    d0 = float(rdict.get("d0", 999.0))
    d1 = float(rdict.get("d1", 999.0))
    e0 = float(rdict.get("e0", 999.0))
    e1 = float(rdict.get("e1", 999.0))
    max_d = max(d0, d1)
    max_e = max(e0, e1)
    return {
        "d0": d0,
        "d1": d1,
        "e0": e0,
        "e1": e1,
        "max_d": max_d,
        "max_e": max_e,
        "hold_safe": float(d0 < 0.10 and d1 < 0.10 and e0 < 0.20 and e1 < 0.20),
        "score": max_e + 3.0 * max_d,
    }


def make_scaled_candidate(action: np.ndarray, arm: int, position_scale: float, orientation_scale: float) -> np.ndarray:
    candidate = action.copy()
    pos_slice = slice(arm * 6, arm * 6 + 3)
    ori_slice = slice(arm * 6 + 3, arm * 6 + 6)
    candidate[pos_slice] *= position_scale
    candidate[ori_slice] *= orientation_scale
    candidate[12:24] = 0.0
    return candidate


def make_orientation_only_candidate(action: np.ndarray, arm: int, orientation_scale: float) -> np.ndarray:
    candidate = np.zeros_like(action)
    ori_slice = slice(arm * 6 + 3, arm * 6 + 6)
    candidate[ori_slice] = action[ori_slice] * orientation_scale
    return candidate


def candidate_grid(
    base_action: np.ndarray,
    position_scales: Iterable[float],
    orientation_scales: Iterable[float],
) -> Iterable[Dict[str, object]]:
    yield {
        "variant": "baseline",
        "arm": -1,
        "position_scale": 1.0,
        "orientation_scale": 1.0,
        "action": base_action.copy(),
    }
    yield {
        "variant": "zero",
        "arm": -1,
        "position_scale": 0.0,
        "orientation_scale": 0.0,
        "action": np.zeros_like(base_action),
    }
    for arm in range(2):
        for position_scale in position_scales:
            for orientation_scale in orientation_scales:
                yield {
                    "variant": "scaled_arm",
                    "arm": arm,
                    "position_scale": position_scale,
                    "orientation_scale": orientation_scale,
                    "action": make_scaled_candidate(base_action, arm, position_scale, orientation_scale),
                }
                yield {
                    "variant": "orientation_only",
                    "arm": arm,
                    "position_scale": 0.0,
                    "orientation_scale": orientation_scale,
                    "action": make_orientation_only_candidate(base_action, arm, orientation_scale),
                }


def failure_state_action_sweep(env, selected_state: Dict[str, object], position_scales: List[float], orientation_scales: List[float]) -> List[Dict[str, object]]:
    rows = []
    base_action = selected_state["action"]
    for idx, spec in enumerate(candidate_grid(base_action, position_scales, orientation_scales)):
        restore_sim_state(env, selected_state["snapshot"])
        action = np.clip(spec["action"], env.action_space.low, env.action_space.high)
        _, _, _, info = Stage1HybridGJMController._step_once(env, action)
        metrics = score_info(info)
        rows.append({
            "candidate_index": idx,
            "pre_step": selected_state["step"],
            "variant": spec["variant"],
            "arm": spec["arm"],
            "position_scale": spec["position_scale"],
            "orientation_scale": spec["orientation_scale"],
            "pre_d0": selected_state["pre_errors"]["d0"],
            "pre_d1": selected_state["pre_errors"]["d1"],
            "pre_e0": selected_state["pre_errors"]["e0"],
            "pre_e1": selected_state["pre_errors"]["e1"],
            "action_norm": float(np.linalg.norm(action)),
            **metrics,
        })
    restore_sim_state(env, selected_state["snapshot"])
    return rows


def select_failure_state(args) -> Dict[str, object]:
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

    config = Stage1HybridConfig(
        terminal_safety_rescue_enabled=args.enable_terminal_safety_rescue,
        terminal_safety_trend_activation_threshold=args.terminal_safety_trend_activation_threshold,
    )
    controller = Stage1HybridGJMController(config)
    controller.reset()
    obs_dict = env.reset()
    obs = obs_dict["observation"]

    first_success_seen = False
    target_state = None
    immediate_pre_loss = None
    failure_row = None

    for step in range(1, args.steps + 1):
        snapshot = snapshot_sim_state(env)
        pre_errors = controller._stage1_errors(env, obs)
        pre_max_e = max(pre_errors["e0"], pre_errors["e1"])
        action = controller.act(env, obs)
        state_record = {
            "step": step,
            "snapshot": snapshot,
            "pre_errors": copy.deepcopy(pre_errors),
            "action": action.copy(),
        }
        if first_success_seen and pre_max_e <= args.target_pre_loss_e_max:
            target_state = copy.deepcopy(state_record)
        if first_success_seen:
            immediate_pre_loss = copy.deepcopy(state_record)

        next_obs, _, done, info = parse_step_result(env.step(action))
        obs = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
        rdict = info.get("reward_dict", {})
        success = bool(rdict.get("success_hold_docking_relaxed", 0.0))
        if success and not first_success_seen:
            first_success_seen = True
        if first_success_seen and not success:
            metrics = score_info(info)
            failure_row = {"step": step, **metrics}
            break
        if done and not args.continue_after_success:
            break

    if failure_row is None:
        env.close()
        raise RuntimeError("No post-success hold loss found; increase --steps or use --continue-after-success")
    selected_state = target_state or immediate_pre_loss
    if selected_state is None:
        env.close()
        raise RuntimeError("No pre-loss state captured")
    selected_state["failure_row"] = failure_row
    selected_state["env"] = env
    return selected_state


def write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: List[Dict[str, object]], selected_state: Dict[str, object]) -> None:
    safe_rows = [row for row in rows if row["hold_safe"] >= 1.0]
    ranked = sorted(rows, key=lambda row: (row["hold_safe"] < 1.0, row["score"], row["max_e"], row["max_d"]))
    pre = selected_state["pre_errors"]
    failure = selected_state["failure_row"]
    print(
        f"selected_pre_step={selected_state['step']} "
        f"pre_d=({pre['d0']:.3f},{pre['d1']:.3f}) pre_e=({pre['e0']:.3f},{pre['e1']:.3f}) "
        f"failure_step={failure['step']} failure_d=({failure['d0']:.3f},{failure['d1']:.3f}) "
        f"failure_e=({failure['e0']:.3f},{failure['e1']:.3f})"
    )
    print(f"candidates={len(rows)} safe_candidates={len(safe_rows)}")
    for row in ranked[:10]:
        print(
            f"rank candidate={row['candidate_index']} variant={row['variant']} arm={row['arm']} "
            f"pos_scale={row['position_scale']} ori_scale={row['orientation_scale']} "
            f"d=({row['d0']:.3f},{row['d1']:.3f}) e=({row['e0']:.3f},{row['e1']:.3f}) "
            f"safe={int(row['hold_safe'])} score={row['score']:.3f} action_norm={row['action_norm']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/failure_state_action_sweep_seed42.csv"))
    parser.add_argument("--continue-after-success", action="store_true")
    parser.add_argument("--target-pre-loss-e-max", type=float, default=0.16)
    parser.add_argument("--position-scales", type=parse_float_list, default=parse_float_list("0,0.25,0.5,0.75,1.0,1.25"))
    parser.add_argument("--orientation-scales", type=parse_float_list, default=parse_float_list("-3,-2,-1,-0.5,0,0.5,1,1.5,2,2.5,3"))
    parser.add_argument("--terminal-safety-trend-activation-threshold", type=float, default=0.12)
    parser.add_argument("--enable-terminal-safety-rescue", action="store_true")
    args = parser.parse_args()

    selected_state = select_failure_state(args)
    env = selected_state.pop("env")
    try:
        rows = failure_state_action_sweep(env, selected_state, args.position_scales, args.orientation_scales)
        write_rows(args.output, rows)
        print_summary(rows, selected_state)
        print(f"sweep saved to {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
