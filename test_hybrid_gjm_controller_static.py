from pathlib import Path

ROOT = Path(__file__).resolve().parent


def test_hybrid_gjm_controller_terminal_hold_contract():
    controller = (ROOT / "controllers" / "stage1_hybrid_gjm_controller.py").read_text()
    trace = (ROOT / "trace_hybrid_gjm_episode.py").read_text()
    benchmark = (ROOT / "perturbation_benchmark.py").read_text()

    sweep = (ROOT / "sweep_failure_state_actions.py").read_text()

    residual_policy = (ROOT / "residual_policy.py").read_text()
    collector = (ROOT / "collect_gjm_rollouts.py").read_text()
    train_bc = (ROOT / "train_residual_bc.py").read_text()
    evaluator = (ROOT / "evaluate_residual_policy.py").read_text()
    train_onpolicy = (ROOT / "train_onpolicy_residual.py").read_text()

    assert "class Stage1HybridConfig" in controller
    assert "class Stage1HybridGJMController" in controller
    assert "terminal_hold_enabled" in controller
    assert "terminal_ori_scale" in controller
    assert "terminal_guard_threshold" in controller
    assert "terminal_guard_ori_scale" in controller
    assert "terminal_boost_threshold" in controller
    assert "terminal_boost_ori_scale" in controller
    assert "terminal_tube_servo_enabled: bool = False" in controller
    assert "terminal_tube_trend_threshold" in controller
    assert "terminal_tube_boundary_ori_scale" in controller
    assert "last_tube_errors" in controller
    assert "def _apply_tube_servo_shaping" in controller
    assert "terminal_safety_position_weight: float = 3.0" in controller
    assert "terminal_safety_margin_weight: float = 20.0" in controller
    assert "terminal_safety_barrier_start" in controller
    assert "terminal_safety_barrier_weight" in controller
    assert "terminal_safety_trend_activation_threshold: float = 0.12" in controller
    assert "--terminal-safety-trend-activation-threshold" in trace
    assert "--hybrid-terminal-safety-trend-activation-threshold" in benchmark
    assert "terminal_safety_trend_activation_threshold" in controller
    assert "terminal_safety_trend_weight" in controller
    assert "orientation_barrier" in controller
    assert "orientation_trend_risk" in controller
    assert "activation_e = min(" in controller
    assert "self.config.terminal_safety_trend_activation_threshold," in controller
    assert "--enable-terminal-safety-rescue" in trace
    assert "--hybrid-enable-terminal-safety-rescue" in benchmark
    assert "terminal_safety_rescue_enabled: bool = False" in controller
    assert "terminal_safety_rescue_threshold" in controller
    assert "terminal_safety_rescue_ori_scales" in controller
    assert "terminal_safety_rescue_position_scales" in controller
    assert "def _terminal_rescue_candidates" in controller
    assert "self._terminal_rescue_candidates(action)" in controller
    assert "terminal_safety_shield_enabled" in controller
    assert "terminal_safety_activation_threshold: float = 0.155" in controller
    assert "terminal_safety_refinement_rounds: int = 2" in controller
    assert "terminal_safety_lookahead_enabled: bool = False" in controller
    assert "terminal_safety_lookahead_top_k: int = 4" in controller
    assert "terminal_safety_lookahead_activation_threshold" in controller
    assert "def _terminal_safety_lookahead_candidates" in controller
    assert "def _should_use_two_step_lookahead" in controller
    assert "terminal_safety_lookahead_enabled" in controller
    assert "def _select_with_two_step_lookahead" in controller
    assert "range(max(1, int(self.config.terminal_safety_refinement_rounds)))" in controller
    assert "def _apply_one_step_safety_shield" in controller
    assert "candidate = np.clip(candidate, env.action_space.low, env.action_space.high)" in controller
    assert "terminal_ori_scale_arm" in controller
    assert "def _apply_terminal_hold_shaping" in controller
    assert "freeze_after_success: bool = False" in controller
    assert "terminal_tube_servo_enabled: bool = False" in controller
    assert "terminal_safety_rescue_enabled: bool = False" in controller
    assert "terminal_safety_lookahead_enabled: bool = False" in controller
    assert "raw_prior[12:24] = 0.0" in controller
    assert "np.clip(action, env.action_space.low, env.action_space.high)" in controller

    assert "--target-pre-loss-e-max" in sweep
    assert "--position-scales" in sweep
    assert "--orientation-scales" in sweep
    assert "failure_state_action_sweep" in sweep
    assert "snapshot_sim_state" in sweep

    assert "--continue-after-success" in trace
    assert "class ResidualPolicy" in residual_policy
    assert "def residual_action" in residual_policy
    assert "def combine_prior_residual" in residual_policy
    assert "def load_residual_policy" in residual_policy
    assert "--episodes" in collector
    assert "--output" in collector
    assert "np.savez_compressed" in collector
    assert "prior_actions" in collector
    assert "reward_dicts" in collector
    assert "max_hold_docking" in collector
    assert "--continue-after-success" in collector
    assert "--stop-on-first-loss" in collector
    assert "continue_after_success" in collector
    assert "if done and not (continue_after_success and first_success_seen):" in collector
    assert "hold_only" in train_bc
    assert "zero_residual" in train_bc
    assert "np.zeros_like(active_actions)" in train_bc
    assert "--dataset" in train_bc
    assert "--checkpoint" in train_bc
    assert "behavior_cloning_train" in train_bc
    assert "torch.save" in train_bc
    assert "--checkpoint" in evaluator
    assert "--residual-scale" in evaluator
    assert "evaluate_residual_policy" in evaluator
    assert "gjm_action" in evaluator
    assert "--bc-checkpoint" in train_onpolicy
    assert "--episodes" in train_onpolicy
    assert "onpolicy_residual_train" in train_onpolicy
    assert "returns_to_go" in train_onpolicy
    assert "torch.distributions.Normal" in train_onpolicy
    assert "def evaluate_policy_max_hold" in train_onpolicy
    assert "def safe_update_gate" in train_onpolicy
    assert "best_safe_score" in train_onpolicy
    assert "rollback_state_dict" in train_onpolicy
    assert "--eval-episodes" in train_onpolicy
    assert "--baseline-max-hold" in train_onpolicy
    assert "--safe-margin" in train_onpolicy
    assert "safe_update_accepted" in train_onpolicy

    assert "--continue-after-success" in trace
    assert "--enable-terminal-tube-servo" in trace
    assert "terminal_tube_servo_arm0" in trace
    assert "first_success_lost" in trace
    assert "lost_reason" in trace
    assert "terminal_ori_scale" in trace

    assert "evaluate_hybrid_controller" in benchmark
    assert "--hybrid-enable-terminal-tube-servo" in benchmark
    assert "hybrid_terminal_tube_boundary_ori_scale" in benchmark
    assert "episode_reset_fn=controller.reset" in benchmark
    assert "--hybrid-controller" in benchmark
    assert "--hybrid-terminal-ori-scale" in benchmark
