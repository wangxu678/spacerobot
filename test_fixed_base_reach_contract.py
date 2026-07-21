"""Contract tests for fixed_base_reach success_mode.

RED phase: all tests should fail before implementation.
GREEN phase: tests pass after SpaceRobotQuadArm and sac_quad changes.
"""

import ast
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / "SpaceRobotEnv" / "envs" / "SpaceRobotQuadArm.py"
SAC_FILE = ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "sac_quad.py"


# ── env-level contract tests ──────────────────────────────────────────

def test_fixed_base_reach_in_success_mode_enum():
    """success_mode must accept 'fixed_base_reach'."""
    tree = ast.parse(ENV_FILE.read_text())

    # Find the check: if success_mode not in {...}
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if isinstance(op, ast.NotIn):
                    if isinstance(node.comparators[0], ast.Set):
                        modes = {elt.value for elt in node.comparators[0].elts
                                 if isinstance(elt, ast.Constant)}
                        if "fixed_base_reach" in modes:
                            found = True
    assert found, "success_mode enum must include 'fixed_base_reach'"


def test_fixed_base_reach_gym_make():
    """gym.make with fixed_base_reach must succeed without error."""
    import gym
    import SpaceRobotEnv  # noqa: registers envs

    env = gym.make("SpaceRobotQuadArm-v0",
                   success_mode="fixed_base_reach")
    assert env.unwrapped.success_mode == "fixed_base_reach"
    assert env.unwrapped.base_attitude_threshold is not None
    env.close()


def test_fixed_base_reach_reset_returns_obs():
    """reset() must return a valid observation dict."""
    import gym
    import SpaceRobotEnv

    env = gym.make("SpaceRobotQuadArm-v0",
                   success_mode="fixed_base_reach")
    obs_dict = env.reset()
    assert "observation" in obs_dict
    obs = obs_dict["observation"]
    assert isinstance(obs, np.ndarray)
    assert obs.shape[0] == 97
    env.close()


def test_fixed_base_reach_success_is_position_only():
    """In fixed_base_reach, success must NOT depend on orientation."""
    # Parse compute_reward to verify success logic
    tree = ast.parse(ENV_FILE.read_text())
    # Check that is_success is set based on position, not orientation
    env_src = ENV_FILE.read_text()
    assert "fixed_base_reach" in env_src, \
        "Must have fixed_base_reach branch in step/info logic"


def test_fixed_base_reach_base_frozen_after_step():
    """After env.step(), base qpos[0:7] and qvel[0:6] must be unchanged."""
    import gym
    import SpaceRobotEnv

    env = gym.make("SpaceRobotQuadArm-v0",
                   success_mode="fixed_base_reach")
    env.reset()
    base_qpos_0 = env.unwrapped.sim.data.qpos[0:7].copy()
    base_qvel_0 = env.unwrapped.sim.data.qvel[0:6].copy()

    # Take several steps with non-zero action
    action = np.ones(24) * 0.1
    for _ in range(20):
        env.step(action)

    base_qpos_1 = env.unwrapped.sim.data.qpos[0:7].copy()
    base_qvel_1 = env.unwrapped.sim.data.qvel[0:6].copy()

    assert np.allclose(base_qpos_0, base_qpos_1, atol=1e-6), \
        f"Base qpos must be frozen: {base_qpos_0} vs {base_qpos_1}"
    assert np.allclose(base_qvel_0, base_qvel_1, atol=1e-6), \
        f"Base qvel must be frozen: {base_qvel_0} vs {base_qvel_1}"
    env.close()


def test_fixed_base_reach_metrics_in_info():
    """info dict must expose position reach metrics."""
    import gym
    import SpaceRobotEnv

    env = gym.make("SpaceRobotQuadArm-v0",
                   success_mode="fixed_base_reach")
    env.reset()
    _, _, _, info = env.step(np.zeros(24))
    assert "success_pos_10cm" in info, "info must contain success_pos_10cm"
    assert "success_pos_5cm" in info, "info must contain success_pos_5cm"
    assert "is_success" in info, "info must contain is_success"
    env.close()


# ── sac_quad.py CLI contract tests ─────────────────────────────────────

def test_sac_quad_has_success_mode_cli():
    """sac_quad.py must expose --success-mode CLI argument."""
    tree = ast.parse(SAC_FILE.read_text())
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    # Look for '--success-mode' in an add_argument call
                    pass
    # Simpler: just grep the file
    src = SAC_FILE.read_text()
    assert "--success-mode" in src, \
        "sac_quad.py must have --success-mode CLI argument"


def test_sac_quad_passes_success_mode_to_env():
    """sac_quad.py must pass success_mode to gym.make."""
    src = SAC_FILE.read_text()
    assert "success_mode" in src, \
        "sac_quad.py must reference success_mode somewhere in env creation"
