import ast
import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BENCHMARK_PATH = ROOT / "perturbation_benchmark.py"
DRIVER_PATH = ROOT / "analysis" / "run_phase_b_multiseed_perturbations.py"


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


def _module_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def _string_dict_keys(tree: ast.Module, variable_name: str) -> set[str]:
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == variable_name:
                if isinstance(node.value, ast.Dict):
                    return {key.value for key in node.value.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)}
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == variable_name for target in node.targets):
                if isinstance(node.value, ast.Dict):
                    return {key.value for key in node.value.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)}
    raise AssertionError(f"{variable_name} dict not found")


def _string_list_values(tree: ast.Module, variable_name: str) -> list[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == variable_name for target in node.targets):
                if isinstance(node.value, ast.List):
                    return [elt.value for elt in node.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
    raise AssertionError(f"{variable_name} list not found")


def test_phase_b_perturbation_names_are_aligned():
    benchmark_tree = _module_ast(BENCHMARK_PATH)
    driver_tree = _module_ast(DRIVER_PATH)

    benchmark_names = _string_dict_keys(benchmark_tree, "PERTURBATIONS")
    driver_defaults = _string_list_values(driver_tree, "DEFAULT_PERTURBATIONS")

    expected_phase_b_names = {
        "joint_noise_0deg",
        "joint_noise_2deg",
        "joint_noise_5deg",
        "joint_noise_10deg",
        "target_offset_0.02",
        "target_offset_0.05",
        "base_omega_0.00",
        "base_omega_0.01",
        "base_omega_0.03",
        "base_omega_0.05",
        "base_v_0.01",
        "base_v_0.03",
    }
    assert expected_phase_b_names <= benchmark_names
    assert set(driver_defaults) <= benchmark_names


def test_phase_b_driver_builds_isolated_prior_and_bramp_commands(tmp_path):
    driver = _load_module(DRIVER_PATH, "phase_b_driver")
    args = Namespace(
        episodes=1,
        max_ep_len=5,
        prior_gain=2.0,
        rl_weight=0.04,
        prior_scale_factor=1.0,
        residual_action=False,
        post_success_steps=7,
    )

    prior = driver.Condition("prior-only", 7, "analytic", "", "joint_noise_0deg")
    bramp = driver.Condition("bramp", 7, "25", "runs/example/model_epoch25.pt", "joint_noise_5deg")

    prior_command = driver.command_for_condition(prior, args, tmp_path / "prior.csv")
    bramp_command = driver.command_for_condition(bramp, args, tmp_path / "bramp.csv")

    assert "--prior-only" in prior_command
    assert "--no-prior-only" not in prior_command
    assert "--checkpoint" not in prior_command

    assert "--no-prior-only" in bramp_command
    assert "--checkpoint" in bramp_command
    assert "--prior-only" not in bramp_command
    assert "--post-success-steps" in bramp_command
    assert bramp_command[bramp_command.index("--post-success-steps") + 1] == "7"


def test_phase_b_driver_dry_run_can_list_pending_without_checkpoint_validation():
    driver = _load_module(DRIVER_PATH, "phase_b_driver_dryrun")
    source = DRIVER_PATH.read_text()
    dry_run_idx = source.index("if args.dry_run:")
    validate_pending_idx = source.index("validate_conditions(pending)")

    assert dry_run_idx < validate_pending_idx
    assert driver.build_conditions([7], [25], ["joint_noise_0deg"])[1].checkpoint_path.endswith("model_epoch25.pt")


def test_phase_b_result_fields_include_motion_and_post_success_metadata():
    benchmark = BENCHMARK_PATH.read_text()
    driver = _load_module(DRIVER_PATH, "phase_b_driver_fields")
    required_fields = {
        "base_drift_mean",
        "base_velocity_norm_mean",
        "base_omega_norm_mean",
        "post_success_hold_steps_mean",
        "post_success_hold_rate",
        "post_success_hold_fraction_mean",
        "post_success_required_steps",
        "success_hold_detection_steps_mean",
        "first_success_lost_rate",
    }
    for field in required_fields:
        assert field in benchmark
        assert field in driver.RESULT_FIELDS


def test_post_success_hold_rate_uses_configured_fraction_not_hardcoded_100():
    benchmark = BENCHMARK_PATH.read_text()
    assert "post_success_hold_steps'] >= 100" not in benchmark
    assert "post_success_hold_fraction'] >= 1.0" in benchmark


def test_phase_b_perturbations_update_sim_state_without_flattened_shape_assumptions():
    benchmark = BENCHMARK_PATH.read_text()
    perturbation_block_start = benchmark.index("def perturb_joint_noise")
    perturbation_block_end = benchmark.index("def no_perturb")
    perturbation_block = benchmark[perturbation_block_start:perturbation_block_end]
    assert "set_state_from_flattened" not in perturbation_block
    assert "env.sim.data.qpos[:] = qpos" in perturbation_block
    assert "env.sim.data.qvel[:] = qvel" in perturbation_block


def test_replay_buffer_clears_optional_feature_slots_on_overwrite():
    memory = _load_module(ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "memory.py", "marl_memory_contract")
    replay = memory.ReplayBuffer(obs_dim=2, act_dim=3, size=1, dynamics_feature_dim=2)

    replay.store(
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        1.0,
        np.array([3.0, 4.0], dtype=np.float32),
        False,
        prior_action=np.array([0.5, 0.6, 0.7], dtype=np.float32),
        dynamics_feature=np.array([9.0, 8.0], dtype=np.float32),
        dynamics_feature2=np.array([7.0, 6.0], dtype=np.float32),
    )
    replay.store(
        np.array([5.0, 6.0], dtype=np.float32),
        np.array([0.4, 0.5, 0.6], dtype=np.float32),
        2.0,
        np.array([7.0, 8.0], dtype=np.float32),
        True,
    )

    assert np.allclose(replay.prior_buf[0], np.zeros(3, dtype=np.float32))
    assert np.allclose(replay.dyn_feat_buf[0], np.zeros(2, dtype=np.float32))
    assert np.allclose(replay.dyn_feat2_buf[0], np.zeros(2, dtype=np.float32))


def test_sac_dynamics_features_are_captured_before_and_after_env_step():
    trainer = (ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "sac_quad.py").read_text()
    current_feature_idx = trainer.index("dynamics_feature_current =")
    step_idx = trainer.index("step_result = env.step(action)")
    next_prior_idx = trainer.index("_, prior_a2 = get_action(next_obs")
    next_feature_idx = trainer.index("dynamics_feature_next =")
    store_idx = trainer.index("replay_buffer.store(", next_feature_idx)

    assert current_feature_idx < step_idx
    assert step_idx < next_prior_idx < next_feature_idx < store_idx
    assert "dynamics_feature=dynamics_feature_current" in trainer
    assert "dynamics_feature2=dynamics_feature_next" in trainer


def test_checkpoint_evaluation_loads_actor_weights_across_critic_feature_modes():
    benchmark = BENCHMARK_PATH.read_text()

    assert "critic_extra_dim = int(ckpt.get" in benchmark
    assert "dynamics_feature_dim" in benchmark
    assert "residual_act_scale = float(ckpt.get" in benchmark
    assert "key.startswith(\"actors.\")" in benchmark
    assert "strict=False" in benchmark


def test_terminal_hold_action_shaper_scales_near_docking_actions():
    benchmark = _load_module(BENCHMARK_PATH, "phase_b_terminal_hold_shaper")

    class FakeActionSpace:
        low = -10.0 * np.ones(24, dtype=np.float64)
        high = 10.0 * np.ones(24, dtype=np.float64)

    class FakeEnv:
        action_space = FakeActionSpace()
        unwrapped = None

        def __init__(self):
            self.unwrapped = self

        def _compute_orientation_error(self, arm, desired_goal_i=None):
            return 0.18 if arm == 0 else 0.12

    obs = np.zeros(97, dtype=np.float64)
    obs[61:64] = np.array([0.0, 0.0, 0.0])
    obs[64:67] = np.array([0.0, 0.0, 0.0])
    obs[85:88] = np.array([0.05, 0.0, 0.0])
    obs[88:91] = np.array([0.06, 0.0, 0.0])
    action = np.ones(24, dtype=np.float64)

    config = benchmark.TerminalHoldShaperConfig(
        enabled=True,
        activation_distance=0.10,
        position_scale=0.50,
        orientation_scale=0.80,
        guard_threshold=0.15,
        guard_orientation_scale=1.40,
        smoothing=0.0,
        require_entered_docking=False,
    )
    shaper = benchmark.TerminalHoldActionShaper(config)
    shaped = shaper.shape(FakeEnv(), obs, action)

    assert np.allclose(shaped[0:3], 0.50)
    assert np.allclose(shaped[3:6], 1.40)
    assert np.allclose(shaped[6:9], 0.50)
    assert np.allclose(shaped[9:12], 0.80)
    assert np.allclose(shaped[12:24], 0.0)
    assert shaper.episode_metrics()["terminal_hold_active_steps"] == 1.0


def test_phase_b_records_docking_loss_trace_and_terminal_hold_metrics():
    benchmark = BENCHMARK_PATH.read_text()
    driver = _load_module(DRIVER_PATH, "phase_b_driver_terminal_hold_fields")
    required_fields = {
        "terminal_hold_shaper",
        "terminal_hold_active_steps_mean",
        "terminal_hold_active_rate",
        "first_docking_step_mean",
        "first_docking_lost_step_mean",
        "first_docking_lost_rate",
        "docking_loss_position_rate",
        "docking_loss_orientation_rate",
        "docking_loss_other_rate",
    }
    for field in required_fields:
        assert field in benchmark
        assert field in driver.RESULT_FIELDS


def test_phase_b_driver_forwards_terminal_hold_shaper_args(tmp_path):
    driver = _load_module(DRIVER_PATH, "phase_b_driver_terminal_hold_args")
    args = Namespace(
        episodes=1,
        max_ep_len=5,
        prior_gain=2.0,
        rl_weight=0.04,
        prior_scale_factor=1.0,
        residual_action=False,
        post_success_steps=7,
        terminal_hold_shaper=True,
        terminal_hold_activation_distance=0.10,
        terminal_hold_position_scale=0.50,
        terminal_hold_orientation_scale=0.80,
        terminal_hold_guard_threshold=0.15,
        terminal_hold_guard_orientation_scale=1.40,
        terminal_hold_smoothing=0.25,
        terminal_hold_require_entered_docking=True,
    )
    condition = driver.Condition("bramp", 7, "25", "runs/example/model_epoch25.pt", "base_v_0.03")

    command = driver.command_for_condition(condition, args, tmp_path / "condition.csv")

    assert "--terminal-hold-shaper" in command
    assert command[command.index("--terminal-hold-activation-distance") + 1] == "0.1"
    assert command[command.index("--terminal-hold-guard-orientation-scale") + 1] == "1.4"
    assert "--terminal-hold-require-entered-docking" in command

    prior = (ROOT / "utils" / "quad_arm_gjm_prior.py").read_text()
    core = (ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "core_quad.py").read_text()
    memory = (ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "memory.py").read_text()
    trainer = (ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "sac_quad.py").read_text()

    assert "STAGE1_DYNAMICS_FEATURE_DIM = 10" in prior
    assert "def compute_stage1_dynamics_features" in prior
    assert "base_coupling" in prior
    assert "prior_norm" in prior

    assert "critic_extra_dim=0" in core
    assert "arm_obs_dim * num_agents + critic_extra_dim" in core

    assert "dynamics_feature_dim=0" in memory
    assert "dyn_feat_buf" in memory
    assert "dyn_feat2_buf" in memory
    assert "dynamics_feature" in memory
    assert "dynamics_feature2" in memory

    assert "dynamics_feature_mode=\"none\"" in trainer
    assert "--dynamics-feature-mode" in trainer
    assert "STAGE1_DYNAMICS_FEATURE_DIM" in trainer
    assert "compute_stage1_dynamics_features" in trainer
    assert "critic_extra_dim=dynamics_feature_dim" in trainer
    assert "global_obs_with_features" in trainer
    assert "next_global_obs_with_features" in trainer
    assert "dynamics_feature_mode == \"critic\" and n_envs > 1" in trainer
    assert "dynamics_feature_mode': dynamics_feature_mode" in trainer
    assert "critic_extra_dim': dynamics_feature_dim" in trainer


def test_sac_cli_exposes_minimal_short_run_controls_for_dynamics_ablation():
    trainer = (ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "sac_quad.py").read_text()

    required_cli_flags = {
        "--start-steps",
        "--update-after",
        "--update-every",
        "--replay-size",
    }
    for flag in required_cli_flags:
        assert flag in trainer

    required_call_through = {
        "replay_size=args.replay_size",
        "start_steps=args.start_steps",
        "update_after=args.update_after",
        "update_every=args.update_every",
    }
    for snippet in required_call_through:
        assert snippet in trainer


def test_stage1_dynamics_features_are_normalized_and_named():
    prior = (ROOT / "utils" / "quad_arm_gjm_prior.py").read_text()
    trainer = (ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "sac_quad.py").read_text()

    assert "STAGE1_DYNAMICS_FEATURE_NAMES" in prior
    assert "base_linear_velocity_norm" in prior
    assert "base_angular_velocity_norm" in prior
    assert "np.clip(features" in prior
    assert "STAGE1_DYNAMICS_FEATURE_NAMES" in trainer
    assert "dynamics_feature_names" in trainer


def test_base_constrained_reach_fields_are_exposed():
    env_file = (ROOT / "SpaceRobotEnv" / "envs" / "SpaceRobotQuadArm.py").read_text()
    trainer = (ROOT / "RL_algorithms" / "Torch" / "MARL_SAC" / "sac_quad.py").read_text()
    benchmark = BENCHMARK_PATH.read_text()
    driver = _load_module(DRIVER_PATH, "phase_b_driver_base_constrained_fields")

    required_env_fields = {
        "success_base_constrained_reach",
        "success_base_constraint",
        "base_attitude_error",
        "base_omega_norm",
        "base_attitude_threshold",
        "base_drift_threshold",
        "base_reward_scale",
        "r_base_constrained",
        "_base_constraint_metrics",
    }
    for field in required_env_fields:
        assert field in env_file

    required_cli_flags = {
        "--success-mode",
        "--base-attitude-threshold",
        "--base-omega-threshold",
        "--base-drift-threshold",
        "--base-reward-scale",
    }
    for flag in required_cli_flags:
        assert flag in trainer
        assert flag in benchmark

    required_result_fields = {
        "base_attitude_error_mean",
        "base_constraint_success_rate",
        "base_constrained_reach_rate",
        "success_mode",
        "base_attitude_threshold",
        "base_omega_threshold",
        "base_drift_threshold",
    }
    for field in required_result_fields:
        assert field in benchmark
        assert field in driver.RESULT_FIELDS
