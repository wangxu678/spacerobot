"""Hybrid GJM safety controller for Stage-1 side-arm docking."""
from dataclasses import dataclass
from typing import Dict, Optional, Union
import copy

import numpy as np

try:
    from core_quad import ORI_ACT_LIMIT, POS_ACT_LIMIT
except ImportError:
    POS_ACT_LIMIT = 2.0942
    ORI_ACT_LIMIT = 3.14

try:
    from quad_arm_gjm_prior import QuadArmGJMPrior
except ImportError:
    from utils.quad_arm_gjm_prior import QuadArmGJMPrior


ACTIVE_AGENT_SLICES = (
    slice(0, 3),
    slice(3, 6),
    slice(6, 9),
    slice(9, 12),
)


@dataclass
class Stage1HybridConfig:
    prior_gain: float = 2.0
    prior_damping: float = 1e-3
    prior_scale_factor: float = 1.0
    close_radius: float = 0.15
    approach_pos_threshold: float = 0.10
    hold_pos_threshold: float = 0.10
    recover_pos_threshold: float = 0.18
    recover_ori_threshold: float = 0.45
    hold_ori_threshold: float = 0.20
    base_velocity_limit: float = 0.20
    align_position_scale: float = 1.0
    align_orientation_scale: float = 1.0
    hold_gain: float = 2.0
    hold_action_scale: float = 1.0
    terminal_hold_enabled: bool = True
    terminal_pos_scale: float = 0.85
    terminal_ori_scale: float = 0.45
    terminal_guard_threshold: float = 0.17
    terminal_guard_ori_scale: float = 0.90
    terminal_boost_threshold: float = 0.16
    terminal_boost_ori_scale: float = 1.30
    terminal_tube_servo_enabled: bool = False
    terminal_tube_trend_threshold: float = 0.135
    terminal_tube_boundary_threshold: float = 0.17
    terminal_tube_position_scale: float = 0.60
    terminal_tube_boundary_ori_scale: float = 1.80
    terminal_tube_trend_ori_scale: float = 1.35
    terminal_tube_max_action_norm: float = 3.2
    terminal_safety_shield_enabled: bool = True
    terminal_safety_activation_threshold: float = 0.155
    terminal_safety_refinement_rounds: int = 2
    terminal_safety_lookahead_enabled: bool = False
    terminal_safety_lookahead_activation_threshold: float = 0.17
    terminal_safety_lookahead_position_threshold: float = 0.085
    terminal_safety_lookahead_top_k: int = 4
    terminal_safety_lookahead_weight: float = 0.50
    terminal_safety_dead_end_penalty: float = 5.0
    terminal_safety_position_weight: float = 3.0
    terminal_safety_margin_weight: float = 20.0
    terminal_safety_barrier_start: float = 0.165
    terminal_safety_barrier_weight: float = 120.0
    terminal_safety_trend_activation_threshold: float = 0.12
    terminal_safety_trend_weight: float = 35.0
    terminal_safety_rescue_enabled: bool = False
    terminal_safety_rescue_threshold: float = 0.12
    terminal_safety_rescue_ori_scales: tuple = (1.5, 2.0, 2.5, -0.5, -1.0)
    terminal_safety_rescue_position_scales: tuple = (0.0, 0.35, 0.65, 1.0)
    freeze_after_success: bool = False
    freeze_action_scale: float = 0.0
    recovery_action_scale: float = 0.65
    max_action_norm: float = 3.8
    action_smoothing: float = 0.20


class Stage1HybridGJMController:
    """Finite-state GJM controller with terminal orientation hold shaping."""

    def __init__(self, config: Optional[Stage1HybridConfig] = None):
        self.config = config or Stage1HybridConfig()
        self.prior = QuadArmGJMPrior(
            gain=self.config.prior_gain,
            damping=self.config.prior_damping,
            close_radius=self.config.close_radius,
            hold_radius=0.0,
            max_arm_action_norm=self.config.max_action_norm,
        )
        self.hold_prior = QuadArmGJMPrior(
            gain=self.config.hold_gain,
            damping=self.config.prior_damping,
            close_radius=self.config.close_radius,
            hold_radius=0.0,
            max_arm_action_norm=self.config.max_action_norm,
            velocity_damping=0.8,
        )
        self.last_phase = "approach"
        self.success_latched = False
        self.last_action: Optional[np.ndarray] = None
        self.last_tube_errors: Optional[Dict[str, float]] = None
        self.last_diagnostics: Dict[str, Union[float, str]] = {}

    def reset(self) -> None:
        self.last_phase = "approach"
        self.success_latched = False
        self.last_action = None
        self.last_tube_errors = None
        self.last_diagnostics = {}

    def act(self, env, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        phase = self.select_phase(env, obs)
        goals = self._goals_from_obs(obs)

        if phase == "freeze":
            action = np.zeros(24, dtype=np.float64)
            if self.last_action is not None:
                action = self.config.freeze_action_scale * self.last_action
        elif phase == "hold":
            action = self._normalized_prior_action(env, goals, self.hold_prior)
            action = self._apply_terminal_hold_shaping(action, errors=self.last_diagnostics)
            action = self._apply_tube_servo_shaping(action, errors=self.last_diagnostics)
            action *= self.config.hold_action_scale
        elif phase == "align":
            action = self._normalized_prior_action(env, goals, self.prior)
            action = self._scale_position_orientation(
                action,
                position_scale=self.config.align_position_scale,
                orientation_scale=self.config.align_orientation_scale,
            )
        elif phase == "recover":
            action = self._normalized_prior_action(env, goals, self.prior)
            action *= self.config.recovery_action_scale
        else:
            action = self._normalized_prior_action(env, goals, self.prior)

        action = self._limit_agent_norms(action)
        action = self._limit_tube_servo_norm(action, phase)
        action = self._smooth(action, phase)
        action = self._enforce_phase_scale(action, phase)
        action[12:24] = 0.0
        action = np.clip(action, env.action_space.low, env.action_space.high)
        if phase == "hold":
            action = self._apply_one_step_safety_shield(env, action)
        self.last_action = action.copy()
        self.last_phase = phase
        return action

    def __call__(self, env, obs: np.ndarray) -> np.ndarray:
        return self.act(env, obs)

    def select_phase(self, env, obs: np.ndarray) -> str:
        errors = self._stage1_errors(env, obs)
        max_d = max(errors["d0"], errors["d1"])
        max_e = max(errors["e0"], errors["e1"])
        base_velocity = self._base_velocity_norm(env)

        if self.config.freeze_after_success and self.success_latched:
            phase = "freeze"
        elif base_velocity > self.config.base_velocity_limit:
            phase = "recover"
        elif max_d > self.config.recover_pos_threshold and self.last_phase in ("hold", "align"):
            phase = "recover"
        elif max_e > self.config.recover_ori_threshold and self.last_phase in ("hold", "align"):
            phase = "recover"
        elif max_d > self.config.recover_pos_threshold or max_e > self.config.recover_ori_threshold:
            phase = "approach"
        elif max_d <= self.config.hold_pos_threshold and max_e <= self.config.hold_ori_threshold:
            phase = "hold"
        elif max_d <= self.config.approach_pos_threshold:
            phase = "align"
        else:
            phase = "approach"

        self.last_diagnostics = {
            **errors,
            "max_d": float(max_d),
            "max_e": float(max_e),
            "base_velocity": float(base_velocity),
            "phase": phase,
        }
        if phase == "hold" and self._has_successful_relaxed_hold(env):
            self.success_latched = True
        elif phase != "hold" and not self.success_latched:
            self.last_tube_errors = None
        return phase

    def _normalized_prior_action(self, env, goals: np.ndarray, prior: QuadArmGJMPrior) -> np.ndarray:
        raw_prior = prior.compute_prior_action_per_agent(env.sim, goals, grasp_state=None)
        raw_prior[12:24] = 0.0
        prior_normalized = np.zeros(24, dtype=np.float64)
        combined_threshold = np.sqrt(POS_ACT_LIMIT ** 2 + ORI_ACT_LIMIT ** 2)
        for arm in range(4):
            pos_prior = raw_prior[arm * 6:arm * 6 + 3]
            ori_prior = raw_prior[arm * 6 + 3:arm * 6 + 6]
            combined = np.concatenate([pos_prior, ori_prior])
            combined_norm = np.linalg.norm(combined) + 1e-6
            if combined_norm > combined_threshold:
                scale = (combined_threshold / combined_norm) * self.config.prior_scale_factor
            else:
                scale = self.config.prior_scale_factor
            prior_normalized[arm * 6:arm * 6 + 3] = pos_prior * scale
            prior_normalized[arm * 6 + 3:arm * 6 + 6] = ori_prior * scale
        return prior_normalized

    @staticmethod
    def _goals_from_obs(obs: np.ndarray) -> np.ndarray:
        return np.array([obs[85:88], obs[88:91], obs[91:94], obs[94:97]], dtype=np.float64)

    def _stage1_errors(self, env, obs: np.ndarray) -> Dict[str, float]:
        d0 = float(np.linalg.norm(obs[85:88] - obs[61:64]))
        d1 = float(np.linalg.norm(obs[88:91] - obs[64:67]))
        try:
            e0 = float(env.unwrapped._compute_orientation_error(0, desired_goal_i=obs[85:88]))
            e1 = float(env.unwrapped._compute_orientation_error(1, desired_goal_i=obs[88:91]))
        except Exception:
            e0 = 999.0
            e1 = 999.0
        return {"d0": d0, "d1": d1, "e0": e0, "e1": e1}

    @staticmethod
    def _base_velocity_norm(env) -> float:
        try:
            qvel = np.asarray(env.sim.data.qvel[:6], dtype=np.float64)
            return float(np.linalg.norm(qvel))
        except Exception:
            return 0.0

    @staticmethod
    def _has_successful_relaxed_hold(env) -> bool:
        try:
            return bool(getattr(env, "_hold_docking_relaxed_steps", 0) >= 5)
        except Exception:
            return False

    @staticmethod
    def _scale_position_orientation(action: np.ndarray, position_scale: float, orientation_scale: float) -> np.ndarray:
        scaled = action.copy()
        for arm in range(2):
            scaled[arm * 6:arm * 6 + 3] *= position_scale
            scaled[arm * 6 + 3:arm * 6 + 6] *= orientation_scale
        scaled[12:24] = 0.0
        return scaled

    def _apply_terminal_hold_shaping(self, action: np.ndarray, errors: Dict[str, Union[float, str]]) -> np.ndarray:
        if not self.config.terminal_hold_enabled:
            return action
        shaped = action.copy()
        max_e = max(float(errors.get("e0", 999.0)), float(errors.get("e1", 999.0)))
        ori_scale = self.config.terminal_ori_scale
        if max_e >= self.config.terminal_guard_threshold:
            ori_scale = self.config.terminal_guard_ori_scale
        for arm in range(2):
            shaped[arm * 6:arm * 6 + 3] *= self.config.terminal_pos_scale
            arm_ori_scale = ori_scale
            err_key = f"e{arm}"
            err_now = float(errors.get(err_key, 999.0))
            if err_now >= self.config.terminal_boost_threshold:
                arm_ori_scale = max(arm_ori_scale, self.config.terminal_boost_ori_scale)
            shaped[arm * 6 + 3:arm * 6 + 6] *= arm_ori_scale
            self.last_diagnostics[f"terminal_ori_scale_arm{arm}"] = float(arm_ori_scale)
        shaped[12:24] = 0.0
        self.last_diagnostics["terminal_ori_scale"] = float(ori_scale)
        self.last_diagnostics["terminal_pos_scale"] = float(self.config.terminal_pos_scale)
        return shaped

    def _apply_tube_servo_shaping(self, action: np.ndarray, errors: Dict[str, Union[float, str]]) -> np.ndarray:
        if not self.config.terminal_tube_servo_enabled or not self.success_latched:
            return action
        shaped = action.copy()
        for arm in range(2):
            err_key = f"e{arm}"
            err_now = float(errors.get(err_key, 999.0))
            err_prev = err_now if self.last_tube_errors is None else float(self.last_tube_errors.get(err_key, err_now))
            err_rising = err_now > err_prev + 1e-4
            near_trend = err_now >= self.config.terminal_tube_trend_threshold and err_rising
            near_boundary = err_now >= self.config.terminal_tube_boundary_threshold
            if near_trend or near_boundary:
                shaped[arm * 6:arm * 6 + 3] *= self.config.terminal_tube_position_scale
                if near_boundary:
                    ori_scale = self.config.terminal_tube_boundary_ori_scale
                else:
                    ori_scale = self.config.terminal_tube_trend_ori_scale
                shaped[arm * 6 + 3:arm * 6 + 6] *= ori_scale
                self.last_diagnostics[f"terminal_tube_servo_arm{arm}"] = float(ori_scale)
        shaped[12:24] = 0.0
        self.last_tube_errors = {
            "e0": float(errors.get("e0", 999.0)),
            "e1": float(errors.get("e1", 999.0)),
        }
        return shaped

    def _limit_tube_servo_norm(self, action: np.ndarray, phase: str) -> np.ndarray:
        if phase != "hold" or not self.config.terminal_tube_servo_enabled or not self.success_latched:
            return action
        limited = action.copy()
        max_norm = self.config.terminal_tube_max_action_norm
        if max_norm <= 0:
            return limited
        for agent_slice in ACTIVE_AGENT_SLICES:
            norm = np.linalg.norm(limited[agent_slice])
            if norm > max_norm:
                limited[agent_slice] *= max_norm / (norm + 1e-12)
        return limited

    def _apply_one_step_safety_shield(self, env, action: np.ndarray) -> np.ndarray:
        if not self.config.terminal_safety_shield_enabled:
            return action
        max_e = float(self.last_diagnostics.get("max_e", 999.0))
        max_d = float(self.last_diagnostics.get("max_d", 999.0))
        activation_e = min(
            self.config.terminal_safety_activation_threshold,
            self.config.terminal_safety_barrier_start,
            self.config.terminal_safety_trend_activation_threshold,
        )
        if max_e < activation_e and max_d < 0.085:
            return action
        candidates = self._terminal_safety_candidates(action)
        candidates.extend(self._terminal_rescue_candidates(action))
        try:
            state = copy.deepcopy(env.sim.get_state())
            qpos0 = env.sim.data.qpos.copy()
            qvel0 = env.sim.data.qvel.copy()
            ctrl0 = env.sim.data.ctrl.copy()
            actuator_force0 = env.sim.data.actuator_force.copy()
            env_counters = self._snapshot_env_counters(env)
            last_actions0 = getattr(env, "_last_actions", None)
            if last_actions0 is not None:
                last_actions0 = last_actions0.copy()
            controller_tube_errors0 = copy.deepcopy(self.last_tube_errors)
            controller_success_latched0 = bool(self.success_latched)
            controller_diagnostics0 = copy.deepcopy(self.last_diagnostics)
        except Exception:
            return action

        best_action = action
        best_score = float("inf")
        best_metrics = None
        safe_candidate_count = 0
        candidate_count = 0
        evaluated = []
        current_candidates = candidates
        for _ in range(max(1, int(self.config.terminal_safety_refinement_rounds))):
            for candidate in current_candidates:
                candidate = np.clip(candidate, env.action_space.low, env.action_space.high)
                candidate_count += 1
                try:
                    env.sim.set_state(state)
                    env.sim.data.qpos[:] = qpos0
                    env.sim.data.qvel[:] = qvel0
                    env.sim.data.ctrl[:] = ctrl0
                    env.sim.data.actuator_force[:] = actuator_force0
                    env.sim.forward()
                    self._restore_env_counters(env, env_counters)
                    if last_actions0 is not None:
                        env._last_actions = last_actions0.copy()
                    self.last_tube_errors = copy.deepcopy(controller_tube_errors0)
                    self.success_latched = controller_success_latched0
                    self.last_diagnostics = copy.deepcopy(controller_diagnostics0)
                    _, _, _, info = self._step_once(env, candidate)
                    metrics = self._score_step_info(info)
                except Exception:
                    continue
                if self._metrics_are_hold_safe(metrics):
                    safe_candidate_count += 1
                evaluated.append((metrics["score"], candidate.copy(), metrics))
                if metrics["score"] < best_score:
                    best_score = metrics["score"]
                    best_action = candidate
                    best_metrics = metrics
            current_candidates = self._terminal_safety_candidates(best_action)
            current_candidates.extend(self._terminal_rescue_candidates(best_action))

        if self.config.terminal_safety_lookahead_enabled and evaluated and self._should_use_two_step_lookahead():
            best_action, best_score, best_metrics = self._select_with_two_step_lookahead(
                env,
                sorted(evaluated, key=lambda item: item[0])[:max(1, int(self.config.terminal_safety_lookahead_top_k))],
                state,
                qpos0,
                qvel0,
                ctrl0,
                actuator_force0,
                env_counters,
                last_actions0,
                controller_tube_errors0,
                controller_success_latched0,
                controller_diagnostics0,
            )

        try:
            env.sim.set_state(state)
            env.sim.data.qpos[:] = qpos0
            env.sim.data.qvel[:] = qvel0
            env.sim.data.ctrl[:] = ctrl0
            env.sim.data.actuator_force[:] = actuator_force0
            env.sim.forward()
            self._restore_env_counters(env, env_counters)
            if last_actions0 is not None:
                env._last_actions = last_actions0.copy()
            self.last_tube_errors = copy.deepcopy(controller_tube_errors0)
            self.success_latched = controller_success_latched0
            self.last_diagnostics = copy.deepcopy(controller_diagnostics0)
        except Exception:
            pass

        if best_metrics is not None:
            self.last_diagnostics["terminal_safety_score"] = float(best_score)
            self.last_diagnostics["terminal_safety_candidate_count"] = int(candidate_count)
            self.last_diagnostics["terminal_safety_safe_candidate_count"] = int(safe_candidate_count)
            self.last_diagnostics["terminal_safety_action_norm"] = float(np.linalg.norm(best_action))
            self.last_diagnostics["terminal_safety_d0"] = float(best_metrics["d0"])
            self.last_diagnostics["terminal_safety_d1"] = float(best_metrics["d1"])
            self.last_diagnostics["terminal_safety_e0"] = float(best_metrics["e0"])
            self.last_diagnostics["terminal_safety_e1"] = float(best_metrics["e1"])
            self.last_diagnostics["terminal_safety_orientation_barrier"] = float(best_metrics.get("orientation_barrier", 0.0))
            self.last_diagnostics["terminal_safety_orientation_trend_risk"] = float(best_metrics.get("orientation_trend_risk", 0.0))
        return np.clip(best_action, env.action_space.low, env.action_space.high)

    def _select_with_two_step_lookahead(
        self,
        env,
        top_candidates: list,
        state,
        qpos0: np.ndarray,
        qvel0: np.ndarray,
        ctrl0: np.ndarray,
        actuator_force0: np.ndarray,
        env_counters: Dict[str, object],
        last_actions0: Optional[np.ndarray],
        controller_tube_errors0: Optional[Dict[str, float]],
        controller_success_latched0: bool,
        controller_diagnostics0: Dict[str, Union[float, str]],
    ):
        best_action = top_candidates[0][1]
        best_metrics = top_candidates[0][2]
        best_total_score = float("inf")
        for one_step_score, candidate, metrics in top_candidates:
            try:
                env.sim.set_state(state)
                env.sim.data.qpos[:] = qpos0
                env.sim.data.qvel[:] = qvel0
                env.sim.data.ctrl[:] = ctrl0
                env.sim.data.actuator_force[:] = actuator_force0
                env.sim.forward()
                self._restore_env_counters(env, env_counters)
                if last_actions0 is not None:
                    env._last_actions = last_actions0.copy()
                self.last_tube_errors = copy.deepcopy(controller_tube_errors0)
                self.success_latched = controller_success_latched0
                self.last_diagnostics = copy.deepcopy(controller_diagnostics0)
                next_obs, _, _, _ = self._step_once(env, candidate)
                next_obs_arr = next_obs["observation"] if isinstance(next_obs, dict) else next_obs
                next_phase = self.select_phase(env, next_obs_arr)
                if next_phase != "hold":
                    future_score = self.config.terminal_safety_dead_end_penalty
                    safe_future_count = 0
                else:
                    goals = self._goals_from_obs(next_obs_arr)
                    next_action = self._normalized_prior_action(env, goals, self.hold_prior)
                    next_action = self._apply_terminal_hold_shaping(next_action, errors=self.last_diagnostics)
                    next_action = self._apply_tube_servo_shaping(next_action, errors=self.last_diagnostics)
                    next_action *= self.config.hold_action_scale
                    next_action = self._limit_agent_norms(next_action)
                    next_action = self._enforce_phase_scale(next_action, next_phase)
                    next_action[12:24] = 0.0
                    next_action = np.clip(next_action, env.action_space.low, env.action_space.high)
                    future_score = float("inf")
                    safe_future_count = 0
                    for future_candidate in self._terminal_safety_lookahead_candidates(next_action):
                        future_candidate = np.clip(future_candidate, env.action_space.low, env.action_space.high)
                        env.sim.set_state(state)
                        env.sim.data.qpos[:] = qpos0
                        env.sim.data.qvel[:] = qvel0
                        env.sim.data.ctrl[:] = ctrl0
                        env.sim.data.actuator_force[:] = actuator_force0
                        env.sim.forward()
                        self._restore_env_counters(env, env_counters)
                        if last_actions0 is not None:
                            env._last_actions = last_actions0.copy()
                        self.last_tube_errors = copy.deepcopy(controller_tube_errors0)
                        self.success_latched = controller_success_latched0
                        self.last_diagnostics = copy.deepcopy(controller_diagnostics0)
                        self._step_once(env, candidate)
                        _, _, _, future_info = self._step_once(env, future_candidate)
                        future_metrics = self._score_step_info(future_info)
                        future_score = min(future_score, future_metrics["score"])
                        if self._metrics_are_hold_safe(future_metrics):
                            safe_future_count += 1
                    if safe_future_count == 0:
                        future_score += self.config.terminal_safety_dead_end_penalty
                total_score = one_step_score + self.config.terminal_safety_lookahead_weight * future_score
                if total_score < best_total_score:
                    best_total_score = total_score
                    best_action = candidate
                    best_metrics = metrics
                    self.last_diagnostics["terminal_safety_lookahead_score"] = float(total_score)
                    self.last_diagnostics["terminal_safety_future_safe_count"] = int(safe_future_count)
            except Exception:
                continue
        return best_action, best_total_score, best_metrics

    def _should_use_two_step_lookahead(self) -> bool:
        max_e = float(self.last_diagnostics.get("max_e", 999.0))
        max_d = float(self.last_diagnostics.get("max_d", 999.0))
        return (
            max_e >= self.config.terminal_safety_lookahead_activation_threshold
            or max_d >= self.config.terminal_safety_lookahead_position_threshold
        )

    def _terminal_safety_lookahead_candidates(self, action: np.ndarray) -> list:
        candidates = [action.copy(), 0.75 * action, 1.20 * action]
        for arm in range(2):
            boosted = action.copy()
            boosted[arm * 6 + 3:arm * 6 + 6] *= 1.6
            candidates.append(boosted)
        return [candidate.astype(np.float64, copy=False) for candidate in candidates]

    def _terminal_safety_candidates(self, action: np.ndarray) -> list:
        candidates = [action.copy()]
        for full_scale in (0.85, 1.0, 1.15, 1.30, 1.50):
            candidates.append(action * full_scale)
        for arm in range(2):
            for ori_scale in (0.0, 0.65, 1.0, 1.3, 1.6, 2.0):
                candidate = action.copy()
                candidate[arm * 6 + 3:arm * 6 + 6] *= ori_scale
                candidates.append(candidate)
            for reverse_scale in (-0.25, -0.5, -1.0):
                candidate = action.copy()
                candidate[arm * 6 + 3:arm * 6 + 6] *= reverse_scale
                candidates.append(candidate)
        zero = np.zeros_like(action)
        candidates.append(zero)
        pos_only = action.copy()
        pos_only[3:6] = 0.0
        pos_only[9:12] = 0.0
        candidates.append(pos_only)
        return [candidate.astype(np.float64, copy=False) for candidate in candidates]

    def _terminal_rescue_candidates(self, action: np.ndarray) -> list:
        if not self.config.terminal_safety_rescue_enabled:
            return []
        candidates = []
        for arm in range(2):
            err_now = float(self.last_diagnostics.get(f"e{arm}", 999.0))
            if err_now < self.config.terminal_safety_rescue_threshold:
                continue
            pos_slice = slice(arm * 6, arm * 6 + 3)
            ori_slice = slice(arm * 6 + 3, arm * 6 + 6)
            other_arm = 1 - arm
            other_pos_slice = slice(other_arm * 6, other_arm * 6 + 3)
            for position_scale in self.config.terminal_safety_rescue_position_scales:
                for ori_scale in self.config.terminal_safety_rescue_ori_scales:
                    candidate = action.copy()
                    candidate[pos_slice] *= position_scale
                    candidate[ori_slice] *= ori_scale
                    candidate[other_pos_slice] *= min(1.0, max(0.35, position_scale))
                    candidates.append(candidate)
                    orientation_only = np.zeros_like(action)
                    orientation_only[ori_slice] = action[ori_slice] * ori_scale
                    candidates.append(orientation_only)
        return [candidate.astype(np.float64, copy=False) for candidate in candidates]

    def _score_step_info(self, info: dict) -> Dict[str, float]:
        rdict = info.get("reward_dict", {})
        d0 = float(rdict.get("d0", 999.0))
        d1 = float(rdict.get("d1", 999.0))
        e0 = float(rdict.get("e0", 999.0))
        e1 = float(rdict.get("e1", 999.0))
        max_d = max(d0, d1)
        max_e = max(e0, e1)
        position_violation = max(0.0, max_d - self.config.hold_pos_threshold)
        orientation_violation = max(0.0, max_e - self.config.hold_ori_threshold)
        margin_risk = max(0.0, max_e - 0.18)
        orientation_barrier = sum(
            max(0.0, error - self.config.terminal_safety_barrier_start) ** 2
            for error in (e0, e1)
        )
        previous_e0 = float(self.last_diagnostics.get("e0", e0))
        previous_e1 = float(self.last_diagnostics.get("e1", e1))
        orientation_trend_risk = sum(
            max(0.0, error - previous_error) * max(0.0, error - self.config.terminal_safety_trend_activation_threshold)
            for error, previous_error in ((e0, previous_e0), (e1, previous_e1))
        )
        score = (
            max_e
            + self.config.terminal_safety_position_weight * max_d
            + 100.0 * orientation_violation
            + 100.0 * position_violation
            + self.config.terminal_safety_margin_weight * margin_risk
            + self.config.terminal_safety_barrier_weight * orientation_barrier
            + self.config.terminal_safety_trend_weight * orientation_trend_risk
        )
        return {
            "score": score,
            "d0": d0,
            "d1": d1,
            "e0": e0,
            "e1": e1,
            "orientation_barrier": orientation_barrier,
            "orientation_trend_risk": orientation_trend_risk,
        }

    def _metrics_are_hold_safe(self, metrics: Dict[str, float]) -> bool:
        return (
            metrics["d0"] < self.config.hold_pos_threshold
            and metrics["d1"] < self.config.hold_pos_threshold
            and metrics["e0"] < self.config.hold_ori_threshold
            and metrics["e1"] < self.config.hold_ori_threshold
        )

    @staticmethod
    def _step_once(env, action: np.ndarray):
        result = env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            return obs, reward, bool(terminated or truncated), info
        obs, reward, done, info = result
        return obs, reward, bool(done), info

    @staticmethod
    def _snapshot_env_counters(env) -> Dict[str, object]:
        names = (
            "_entered_pos_10cm",
            "_entered_docking_relaxed",
            "_hold_pos_10cm_steps",
            "_hold_docking_relaxed_steps",
            "_max_hold_pos_10cm_steps",
            "_max_hold_docking_relaxed_steps",
            "_ori_consecutive_steps",
        )
        snapshot = {}
        for name in names:
            if hasattr(env, name):
                snapshot[name] = copy.deepcopy(getattr(env, name))
        return snapshot

    @staticmethod
    def _restore_env_counters(env, snapshot: Dict[str, object]) -> None:
        for name, value in snapshot.items():
            setattr(env, name, copy.deepcopy(value))

    def _limit_agent_norms(self, action: np.ndarray) -> np.ndarray:
        limited = action.copy()
        if self.config.max_action_norm <= 0:
            return limited
        for agent_slice in ACTIVE_AGENT_SLICES:
            norm = np.linalg.norm(limited[agent_slice])
            if norm > self.config.max_action_norm:
                limited[agent_slice] *= self.config.max_action_norm / (norm + 1e-12)
        return limited

    def _smooth(self, action: np.ndarray, phase: str) -> np.ndarray:
        if self.last_action is None or self.config.action_smoothing <= 0:
            return action
        if phase != self.last_phase:
            return action
        beta = float(np.clip(self.config.action_smoothing, 0.0, 0.95))
        return (1.0 - beta) * action + beta * self.last_action

    def _enforce_phase_scale(self, action: np.ndarray, phase: str) -> np.ndarray:
        if phase not in ("hold", "recover", "freeze"):
            return action
        max_norm = self.config.max_action_norm
        if phase == "hold":
            max_norm *= max(1.0, self.config.hold_action_scale)
        elif phase == "freeze":
            max_norm *= max(0.0, self.config.freeze_action_scale)
        else:
            max_norm *= self.config.recovery_action_scale
        if max_norm <= 0:
            return action
        limited = action.copy()
        for agent_slice in ACTIVE_AGENT_SLICES:
            norm = np.linalg.norm(limited[agent_slice])
            if norm > max_norm:
                limited[agent_slice] *= max_norm / (norm + 1e-12)
        return limited
