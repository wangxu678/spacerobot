import os

import copy
import numpy as np

import gym
from gym import spaces
from gym.utils import seeding

from gym.envs.robotics import utils
from gym.envs.robotics import rotations

import mujoco_py


PATH = os.getcwd()
MODEL_XML_PATH = os.path.join(PATH,'SpaceRobotEnv','assets', 'spacerobot', 'spacerobot_quadarm.xml')
DEFAULT_SIZE = 500


def goal_distance(goal_a, goal_b):
    assert goal_a.shape == goal_b.shape
    return np.linalg.norm(goal_a - goal_b, axis=-1)


class RobotEnv(gym.GoalEnv):
    def __init__(self, model_path, initial_qpos, n_substeps):

        # load model and simulator
        self.model = mujoco_py.load_model_from_path(model_path)
        self.sim = mujoco_py.MjSim(self.model, nsubsteps=n_substeps)

        # render setting
        self.viewer = None
        self._viewers = {}
        self.metadata = {
            "render.modes": ["human", "rgb_array"],
            "video.frames_per_second": int(np.round(1.0 / self.dt)),
        }

        # seed
        self.seed()

        # initalization
        self._env_setup(initial_qpos=initial_qpos)
        self.initial_state = copy.deepcopy(self.sim.get_state())
        self.goal, self.goal1, self.goal2, self.goal3 = self._sample_goal()

        # set action_space and observation_space
        obs = self._get_obs()
        self._set_action_space()
        self.observation_space = spaces.Dict(
            dict(
                observation=spaces.Box(
                    -np.inf, np.inf, shape=obs["observation"].shape, dtype="float32"
                ),
                achieved_goal=spaces.Box(
                    -np.inf, np.inf, shape=obs["achieved_goal"].shape, dtype="float32"
                ),
                achieved_goal1=spaces.Box(
                    -np.inf, np.inf, shape=obs["achieved_goal1"].shape, dtype="float32"
                ),
                achieved_goal2=spaces.Box(
                    -np.inf, np.inf, shape=obs["achieved_goal2"].shape, dtype="float32"
                ),
                achieved_goal3=spaces.Box(
                    -np.inf, np.inf, shape=obs["achieved_goal3"].shape, dtype="float32"
                ),
                desired_goal=spaces.Box(
                    -np.inf, np.inf, shape=obs["desired_goal"].shape, dtype="float32"
                ),
                desired_goal1=spaces.Box(
                    -np.inf, np.inf, shape=obs["desired_goal1"].shape, dtype="float32"
                ),
                desired_goal2=spaces.Box(
                    -np.inf, np.inf, shape=obs["desired_goal2"].shape, dtype="float32"
                ),
                desired_goal3=spaces.Box(
                    -np.inf, np.inf, shape=obs["desired_goal3"].shape, dtype="float32"
                ),
            )
        )

    def _set_action_space(self):
        bounds = self.model.actuator_ctrlrange.copy()
        low, high = bounds.T
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        return self.action_space

    @property
    def dt(self):
        return self.sim.model.opt.timestep * self.sim.nsubsteps

    def _detecte_collision(self):
        self.collision = self.sim.data.ncon
        return self.collision

    def _sensor_torque(self):
        self.sensor_data = self.sim.data.sensordata
        return self.sensor_data

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action, t= None):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._set_action(action)  # do one step simulation here
        self._step_callback()
        # fixed_base_reach: freeze base attitude/position after sim step
        if getattr(self, 'success_mode', 'docking_hold') == 'fixed_base_reach':
            self.sim.data.qpos[0:7] = self._fixed_base_qpos
            self.sim.data.qvel[0:6] = self._fixed_base_qvel
            self.sim.forward()
        # 2-phase docking: lock targetsat to chasersat after docking success
        if getattr(self, '_targetsat_locked', False):
            chaser_pos = self.sim.data.get_body_xpos("chasersat").copy()
            chaser_quat = self.sim.data.get_body_xquat("chasersat").copy()
            target_body_id = self.sim.model.body_name2id("targetsat")
            target_qpos_addr = self.sim.model.body_jntadr[target_body_id]
            self.sim.data.qpos[target_qpos_addr:target_qpos_addr+3] = chaser_pos + self._targetsat_offset
            self.sim.data.qvel[target_qpos_addr-1:target_qpos_addr+5] = 0.0
            self.sim.forward()
        obs = self._get_obs()
        done = False  # always non-terminal in this environment
        terminated = False
        truncated = False

        # obs 转 float32 ndarray
        if isinstance(obs, dict):
            obs_arr = obs['observation'].astype(np.float32)
        else:
            obs_arr = obs.astype(np.float32) if hasattr(obs, 'astype') else obs

        # Train-time observation noise (joint positions + tip positions)
        if getattr(self, '_obs_noise_sigma', 0.0) > 0:
            s = self._obs_noise_sigma
            obs_arr[7:31] += np.random.normal(0, s, 24)       # arm joint angles
            obs_arr[61:73] += np.random.normal(0, s * 2, 12)  # tip positions (×2 scale)

        # 保存上一步 action，用于 reward 中的动作平滑项
        if not hasattr(self, '_last_actions'):
            self._last_actions = np.zeros(24)

        info = {
            # Stage 1: 只判侧臂 (arm0+arm1) 的位置+朝向
            "is_success": (self._is_success(obs["achieved_goal"], self.goal)
            and self._is_success(obs["achieved_goal1"], self.goal1)
            and self._compute_orientation_error(0) < 0.005
            and self._compute_orientation_error(1) < 0.005),
            "base_drift": np.linalg.norm(
                self.sim.data.get_body_xpos("chasersat") - self.initial_base_pos),
        }
        # 每臂的 action 和上一步 action
        for i in range(4):
            info[f'action_{i}'] = action[i*6:(i+1)*6]
            info[f'last_action_{i}'] = self._last_actions[i*6:(i+1)*6]

        g = np.concatenate([self.goal, self.goal1, self.goal2, self.goal3])
        ag = np.concatenate([obs["achieved_goal"], obs["achieved_goal1"],
                             obs["achieved_goal2"], obs["achieved_goal3"]])
        reward = self.compute_reward(ag, g, info)
        if isinstance(reward, dict):
            success_mode = getattr(self, 'success_mode', 'docking_hold')
            if success_mode == "base_constrained_reach":
                info['is_success'] = bool(reward.get('success_base_constrained_reach', False))
            elif success_mode == "fixed_base_reach":
                info['is_success'] = bool(reward.get('success_pos_10cm', False))
            elif success_mode == "parallel_docking":
                info['is_success'] = (bool(reward.get('success_docking_relaxed', False))
                                      and bool(reward.get('base_attitude_ok', False)))
            elif success_mode == "two_phase_docking":
                info['is_success'] = (
                    bool(reward.get('success_docking_relaxed', False))
                    and reward.get('d2', 999) < 0.10
                    and reward.get('d3', 999) < 0.10
                )
            else:
                info['is_success'] = bool(reward.get('success_docking_relaxed', False))
            info['success_strict'] = bool(reward.get('success_strict', False))
            info['success_pos_10cm'] = bool(reward.get('success_pos_10cm', False))
            info['success_pos_5cm'] = bool(reward.get('success_pos_5cm', False))
            info['success_ori_0.05'] = bool(reward.get('success_ori_0.05', False))
            info['entered_pos_10cm'] = bool(reward.get('entered_pos_10cm', False))
            info['entered_docking_relaxed'] = bool(reward.get('entered_docking_relaxed', False))
            info['hold_pos_10cm_steps'] = int(reward.get('hold_pos_10cm_steps', 0))
            info['hold_docking_relaxed_steps'] = int(reward.get('hold_docking_relaxed_steps', 0))
            info['max_hold_pos_10cm_steps'] = int(reward.get('max_hold_pos_10cm_steps', 0))
            info['max_hold_docking_relaxed_steps'] = int(reward.get('max_hold_docking_relaxed_steps', 0))
            info['success_hold_pos_10cm'] = bool(reward.get('success_hold_pos_10cm', False))
            info['success_hold_docking_relaxed'] = bool(reward.get('success_hold_docking_relaxed', False))
            info['base_attitude_ok'] = bool(reward.get('base_attitude_ok', False))
            info['base_omega_ok'] = bool(reward.get('base_omega_ok', False))
            info['base_drift_ok'] = bool(reward.get('base_drift_ok', False))
            info['success_base_constraint'] = bool(reward.get('success_base_constraint', False))
            info['success_base_constrained_reach'] = bool(reward.get('success_base_constrained_reach', False))
            info['base_attitude_error'] = float(reward.get('base_attitude_error', np.nan))
            info['base_omega_norm'] = float(reward.get('base_omega_norm', np.nan))
            info['base_drift'] = float(reward.get('base_drift_metric', info.get('base_drift', np.nan)))
            if success_mode == "base_constrained_reach":
                done = bool(reward.get('success_base_constrained_reach', False))
            elif success_mode == "parallel_docking":
                info["is_success"] = (bool(reward.get("success_docking_relaxed", False)) and reward.get("base_attitude_ok", False))
            elif success_mode == "parallel_docking":
                done = bool(reward.get("success_docking_relaxed", False)) and bool(reward.get("base_attitude_ok", False))
            elif success_mode == "fixed_base_reach":
                done = bool(reward.get('success_pos_10cm', False))
            elif success_mode == "two_phase_docking":
                docking_success = bool(reward.get('success_hold_docking_relaxed', False))
                # Lock targetsat after docking, continue for arm2/arm3
                if docking_success and not getattr(self, '_targetsat_locked', False):
                    chaser_pos = self.sim.data.get_body_xpos("chasersat").copy()
                    target_pos = self.sim.data.get_body_xpos("targetsat").copy()
                    self._targetsat_offset = target_pos - chaser_pos
                    self._targetsat_locked = True
                    # Update arm2/arm3 goals to targetsat surface
                    self.goal2 = target_pos + np.array([0.15, 0.15, 0])
                    self.goal3 = target_pos + np.array([-0.15, -0.15, 0])
                # Done only when all arms succeed
                all_reach = (reward.get('d2', 999) < 0.10 and reward.get('d3', 999) < 0.10)
                done = docking_success and all_reach and getattr(self, '_targetsat_locked', False)
            else:
                done = bool(reward.get('success_hold_docking_relaxed', False))
        self._last_actions = action.copy()  # 保存用于下一步 reward
        if t is not None:
            cost = self.compute_cost(t)

        # 把 reward dict 的各分量存入 info，返回 dense float 给 gym
        if isinstance(reward, dict):
            info['reward_dict'] = reward
            reward_val = float(reward.get('dense', reward.get('sparse', 0.0)))
        else:
            reward_val = float(reward)

        if self.pro_type == 'CMDP':
            return obs_arr, reward_val, done, {**info, "cost": cost}
        return obs_arr, reward_val, done, info

    def reset(self):
        """Reset the simulator. Returns dict observation (GoalEnv API)."""
        did_reset_sim = False
        while not did_reset_sim:
            did_reset_sim = self._reset_sim()

        self.goal, self.goal1, self.goal2, self.goal3 = self._sample_goal()
        obs = self._get_obs()

        body_id = self.sim.model.geom_name2id("cube")
        self.sim.model.geom_pos[body_id] = np.array([0, 0, 6])
        return obs

    def close(self):
        if self.viewer is not None:
            self.viewer = None
            self._viewers = {}

    def render(self, mode="human", width=DEFAULT_SIZE, height=DEFAULT_SIZE):
        if mode == "rgb_array":
            self._get_viewer(mode).render(width, height)
            datargb, datadepth = self._get_viewer(mode).read_pixels(
                width, height, depth=True
            )
            return datargb[::-1, :, :], datadepth[::-1]
        elif mode == "human":
            self._get_viewer(mode).render()

    def _get_viewer(self, mode):
        self.viewer = self._viewers.get(mode)

        if self.viewer is None:
            if mode == "human":
                self.viewer = mujoco_py.MjViewer(self.sim)
                self._viewer_setup()

            elif mode == "rgb_array":
                self.viewer = mujoco_py.MjRenderContextOffscreen(self.sim, device_id=-1)
                self._viewer_setup()
                # Camera preset: [lookat_x, lookat_y, lookat_z, distance, elevation, azimuth]
                cam_presets = {
                    "default":  np.array([0.5, 0, 4, 5.0, -20, 45]),    # right-front
                    "opposite": np.array([0.5, 0, 4, 5.0, -20, -135]),  # left-back, facing both sats
                    "front":    np.array([0.5, 0, 4, 5.0, -10, 0]),     # straight front
                    "top":      np.array([0.5, 0, 4, 5.0, -60, 0]),     # top-down
                }
                cam_mode = getattr(self, '_camera_mode', 'default')
                cam_pos = cam_presets.get(cam_mode, cam_presets['default'])
                for i in range(3):
                    self.viewer.cam.lookat[i] = cam_pos[i]
                self.viewer.cam.distance = cam_pos[3]
                self.viewer.cam.elevation = cam_pos[4]
                self.viewer.cam.azimuth = cam_pos[5]

            self._viewers[mode] = self.viewer
        return self.viewer

    def _reset_sim(self):
        self.sim.set_state(self.initial_state)
        self.sim.forward()
        return True

    def _get_obs(self):
        raise NotImplementedError()

    def _set_action(self, action):
        raise NotImplementedError()

    def _is_success(self, achieved_goal, desired_goal):
        raise NotImplementedError()

    def _sample_goal(self):
        raise NotImplementedError()

    def _env_setup(self, initial_qpos):
        pass

    def _viewer_setup(self):
        pass

    def _render_callback(self):
        pass

    def _step_callback(self):
        pass


class SpacerobotEnv(RobotEnv):
    """Superclass for all SpaceRobot environments."""

    def __init__(
        self,
        model_path,
        n_substeps,
        distance_threshold,
        initial_qpos,
        reward_type,
        pro_type,
        c_coeff,
    ):
        self.n_substeps = n_substeps
        self.distance_threshold = distance_threshold
        self.reward_type = reward_type
        self.c_coeff = c_coeff
        self.pro_type = pro_type

        super(SpacerobotEnv, self).__init__(
            model_path=model_path,
            n_substeps=n_substeps,
            initial_qpos=initial_qpos,
        )

    def compute_reward(self, achieved_goal, desired_goal, info):
        d = goal_distance(achieved_goal, desired_goal)
        d0 = goal_distance(achieved_goal[0:3], desired_goal[0:3])
        d1 = goal_distance(achieved_goal[3:6], desired_goal[3:6])
        d2 = goal_distance(achieved_goal[6:9], desired_goal[6:9])
        d3 = goal_distance(achieved_goal[9:12], desired_goal[9:12])

        reward = {
            "sparse": -(d > self.distance_threshold).astype(np.float32),
            "d0": d0,
            "d1": d1,
            "d2": d2,
            "d3": d3,
            "dense": -(0.001 * d ** 2 + np.log10(d ** 2 + 1e-6)),
        }

        return reward

    def compute_cost(self, t):
        post_base_att = self.sim.data.get_body_xquat("chasersat").copy()
        post_base_pos = self.sim.data.get_body_xpos("chasersat").copy()

        cost = (
            self.c_coeff
            * t
            * (
                goal_distance(post_base_att, self.initial_base_att)
                + goal_distance(post_base_pos, self.initial_base_pos)
            )
        )

        return cost

    def _set_action(self, action):
        assert action.shape == (24,)
        # 2-phase: lock arm2/arm3 at initial position until docking success
        lock_top = (getattr(self, 'success_mode', 'docking_hold') == 'two_phase_docking'
                    and not getattr(self, '_targetsat_locked', False))
        if lock_top:
            action = action.copy()
            action[12:24] = 0.0
        ctrl = action * 0.2
        self.sim.data.ctrl[:] = ctrl
        f = self.sim.data.actuator_force.copy()
        f[12:24] = 0.0
        self.sim.data.actuator_force[:] = f
        for _ in range(self.n_substeps):
            if lock_top:
                self.sim.data.qpos[19:31] = self._init_arm23_qpos
                self.sim.data.qvel[18:30] = 0.0
            if getattr(self, '_base_damping', 0.0) > 0:
                self.sim.data.qvel[0:6] *= (1.0 - self._base_damping)
            self.sim.step()

    def _get_obs(self):
        # positions
        grip_pos = self.sim.data.get_body_xpos("tip_frame")
        grip_pos1 = self.sim.data.get_body_xpos("tip_frame1")
        grip_pos2 = self.sim.data.get_body_xpos("tip_frame2")
        grip_pos3 = self.sim.data.get_body_xpos("tip_frame3")

        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        grip_velp = self.sim.data.get_body_xvelp("tip_frame") * dt
        grip_velp1 = self.sim.data.get_body_xvelp("tip_frame1") * dt
        grip_velp2 = self.sim.data.get_body_xvelp("tip_frame2") * dt
        grip_velp3 = self.sim.data.get_body_xvelp("tip_frame3") * dt

        obs = np.concatenate(
            [
                self.sim.data.qpos[:31].copy(),   # base(7) + 4 arms(24)
                self.sim.data.qvel[:30].copy(),   # base(6) + 4 arms(24)
                grip_pos,
                grip_pos1,
                grip_pos2,
                grip_pos3,
                grip_velp,
                grip_velp1,
                grip_velp2,
                grip_velp3,
                self.goal.copy(),
                self.goal1.copy(),
                self.goal2.copy(),
                self.goal3.copy(),
            ]
        )

        return {
            "observation": obs.copy(),
            "achieved_goal": grip_pos.copy(),
            "achieved_goal1": grip_pos1.copy(),
            "achieved_goal2": grip_pos2.copy(),
            "achieved_goal3": grip_pos3.copy(),
            "desired_goal": self.goal.copy(),
            "desired_goal1": self.goal1.copy(),
            "desired_goal2": self.goal2.copy(),
            "desired_goal3": self.goal3.copy(),
        }

    def _viewer_setup(self):
        body_id = self.sim.model.body_name2id("chasersat")
        lookat = self.sim.data.body_xpos[body_id]
        for idx, value in enumerate(lookat):
            self.viewer.cam.lookat[idx] = value
        self.viewer.cam.distance = 3.0
        self.viewer.cam.azimuth = -45.0
        self.viewer.cam.elevation = -25.0

    def _reset_sim(self):
        self.sim.set_state(self.initial_state)
        self.sim.forward()
        if getattr(self, 'success_mode', 'docking_hold') == 'fixed_base_reach':
            self._fixed_base_qpos = self.sim.data.qpos[0:7].copy()
            self._fixed_base_qvel = self.sim.data.qvel[0:6].copy()
        return True

    def _sample_goal(self):
        goal_pos = self.sim.data.get_body_xpos("tip_frame").copy()
        goal_pos1 = self.sim.data.get_body_xpos("tip_frame1").copy()
        goal_pos2 = self.sim.data.get_body_xpos("tip_frame2").copy()
        goal_pos3 = self.sim.data.get_body_xpos("tip_frame3").copy()

        goal_pos[0] = self.sim.data.get_body_xpos("tip_frame")[0] + np.random.uniform(-0.40, 0.0)
        goal_pos[1] = self.sim.data.get_body_xpos("tip_frame")[1] + np.random.uniform(-0.25, 0.30)
        goal_pos[2] = self.sim.data.get_body_xpos("tip_frame")[2] + np.random.uniform(0.0, 0.30)

        goal_pos1[0] = self.sim.data.get_body_xpos("tip_frame1")[0] + np.random.uniform(-0.40, 0.0)
        goal_pos1[1] = self.sim.data.get_body_xpos("tip_frame1")[1] + np.random.uniform(-0.30, 0.25)
        goal_pos1[2] = self.sim.data.get_body_xpos("tip_frame1")[2] + np.random.uniform(0.0, 0.30)

        goal_pos2[0] = self.sim.data.get_body_xpos("tip_frame2")[0] + np.random.uniform(-0.40, 0.0)
        goal_pos2[1] = self.sim.data.get_body_xpos("tip_frame2")[1] + np.random.uniform(-0.25, 0.30)
        goal_pos2[2] = self.sim.data.get_body_xpos("tip_frame2")[2] + np.random.uniform(0.0, 0.30)

        goal_pos3[0] = self.sim.data.get_body_xpos("tip_frame3")[0] + np.random.uniform(-0.40, 0.0)
        goal_pos3[1] = self.sim.data.get_body_xpos("tip_frame3")[1] + np.random.uniform(-0.30, 0.25)
        goal_pos3[2] = self.sim.data.get_body_xpos("tip_frame3")[2] + np.random.uniform(0.0, 0.30)

        goal = goal_pos
        goal1 = goal_pos1
        goal2 = goal_pos2
        goal3 = goal_pos3

        site_id = self.sim.model.site_name2id("target0")
        self.sim.model.site_pos[site_id] = goal_pos
        site_id1 = self.sim.model.site_name2id("target1")
        self.sim.model.site_pos[site_id1] = goal_pos1
        site_id2 = self.sim.model.site_name2id("target2")
        self.sim.model.site_pos[site_id2] = goal_pos2
        site_id3 = self.sim.model.site_name2id("target3")
        self.sim.model.site_pos[site_id3] = goal_pos3
        self.sim.forward()

        return goal.copy(), goal1.copy(), goal2.copy(), goal3.copy()

    def _is_success(self, achieved_goal, desired_goal):
        d = goal_distance(achieved_goal, desired_goal)
        return (d < self.distance_threshold).astype(np.float32)

    def _env_setup(self, initial_qpos):
        for name, value in initial_qpos.items():
            self.sim.data.set_joint_qpos(name, value)
        utils.reset_mocap_welds(self.sim)

        # Extract information for sampling goals.
        self.initial_gripper_xpos = self.sim.data.get_body_xpos("tip_frame").copy()
        self.initial_gripper_xpos1 = self.sim.data.get_body_xpos("tip_frame1").copy()
        self.initial_gripper_xpos2 = self.sim.data.get_body_xpos("tip_frame2").copy()
        self.initial_gripper_xpos3 = self.sim.data.get_body_xpos("tip_frame3").copy()

        # get the initial base attitude
        self.initial_base_att = self.sim.data.get_body_xquat("chasersat").copy()

        # get the initial base position
        self.initial_base_pos = self.sim.data.get_body_xpos("chasersat").copy()

    def render(self, mode="human", width=500, height=500):
        return super(SpacerobotEnv, self).render(mode, width, height)


class SpaceRobotQuadArm(SpacerobotEnv, gym.utils.EzPickle):
    """
    四臂到达任务：4条臂各自到达目标卫星上的目标点

    目标分配：
      Arm1 (侧臂) → dock_left  (目标卫星侧面左)
      Arm2 (侧臂) → dock_right (目标卫星侧面右)
      Arm3 (顶臂) → repair_point1 (目标卫星顶部左)
      Arm4 (顶臂) → repair_point2 (目标卫星顶部右)

    纯轨迹规划任务，不含力控/抓取。
    目标卫星位置在每个 episode 初始随机化。
    """

    # 目标点分配：每条臂对应 targetsat 上的一个 site
    ARM_GOAL_SITES = ["dock_left", "dock_right", "repair_point1", "repair_point2"]
    TIP_NAMES = ["tip_frame", "tip_frame1", "tip_frame2", "tip_frame3"]
    POS_HOLD_WINDOW = 5
    DOCKING_HOLD_WINDOW = 5
    ORI_RELAXED_THRESHOLD = 0.25  # relaxed from 0.20 to account for arm1 GJM condition asymmetry

    def __init__(
        self,
        reward_type="sparse",
        pro_type="MDP",
        ori_weight_scale=1.0,
        event_reward_scale=1.0,
        ori_reward_mode="log_quad",
        ori_quad_weight=0.05,
        success_mode="docking_hold",
        base_attitude_threshold=0.20,
        base_omega_threshold=0.03,
        base_drift_threshold=0.50,
        base_reward_scale=1.0,
        camera_mode="default",
    ):
        if ori_reward_mode not in {"log_quad", "quad"}:
            raise ValueError(f"Unsupported ori_reward_mode: {ori_reward_mode}")
        if success_mode not in {"docking_hold", "base_constrained_reach", "fixed_base_reach", "two_phase_docking", "parallel_docking"}:
            raise ValueError(f"Unsupported success_mode: {success_mode}")
        self._ori_weight_scale = ori_weight_scale  # 诊断用：放大朝向惩罚权重
        self._event_reward_scale = event_reward_scale
        self._ori_reward_mode = ori_reward_mode
        self._ori_quad_weight = ori_quad_weight
        self.success_mode = success_mode
        self._camera_mode = camera_mode
        self._base_damping = 0.0
        self._obs_noise_sigma = 0.0  # train-time observation noise (0=off)
        self.base_attitude_threshold = base_attitude_threshold
        self.base_omega_threshold = base_omega_threshold
        self.base_drift_threshold = base_drift_threshold
        self.base_reward_scale = base_reward_scale
        # 初始位姿：参考 demo 效果，臂预弯曲在卫星侧面，靠近目标
        # 目标方向：dock_left/dock_right 在卫星侧面（Y方向偏移）
        # 侧臂需要：肩向Y方向旋、肘弯折、末端朝向目标
        import math
        initial_qpos = {
            "arm:shoulder_pan_joint": 0.0,
            "arm:shoulder_lift_joint": 0.0,
            "arm:elbow_joint": 0.0,
            "arm:wrist_1_joint": 0.0,
            "arm:wrist_2_joint": 0.0,
            "arm:wrist_3_joint": 0.0,
            "arm:shoulder_pan_joint1": 0.0,
            "arm:shoulder_lift_joint1": 0.0,
            "arm:elbow_joint1": 0.0,
            "arm:wrist_1_joint1": 0.0,
            "arm:wrist_2_joint1": 0.0,
            "arm:wrist_3_joint1": 0.0,
            "arm:shoulder_pan_joint2": 0.0,
            "arm:shoulder_lift_joint2": 0.0,
            "arm:elbow_joint2": 0.0,
            "arm:wrist_1_joint2": 0.0,
            "arm:wrist_2_joint2": 0.0,
            "arm:wrist_3_joint2": 0.0,
            "arm:shoulder_pan_joint3": 0.0,
            "arm:shoulder_lift_joint3": 0.0,
            "arm:elbow_joint3": 0.0,
            "arm:wrist_1_joint3": 0.0,
            "arm:wrist_2_joint3": 0.0,
            "arm:wrist_3_joint3": 0.0,
        }
        SpacerobotEnv.__init__(
            self,
            MODEL_XML_PATH,
            n_substeps=20,
            distance_threshold=0.05,
            initial_qpos=initial_qpos,
            reward_type=reward_type,
            pro_type=pro_type,
            c_coeff=0.1,
        )
        gym.utils.EzPickle.__init__(
            self,
            success_mode=success_mode,
            base_attitude_threshold=base_attitude_threshold,
            base_omega_threshold=base_omega_threshold,
            base_drift_threshold=base_drift_threshold,
            base_reward_scale=base_reward_scale,
        )
        self._d_init = None  # 在 _env_setup 后计算
        self._ori_consecutive_steps = {0: 0, 1: 0}  # Fix B1: 连续保持计数器
        self._reset_docking_event_state()

    def _reset_docking_event_state(self):
        self._entered_pos_10cm = False
        self._entered_docking_relaxed = False
        self._hold_pos_10cm_steps = 0
        self._hold_docking_relaxed_steps = 0
        self._max_hold_pos_10cm_steps = 0
        self._max_hold_docking_relaxed_steps = 0

    def _env_setup(self, initial_qpos):
        super()._env_setup(initial_qpos)
        # 计算初始到目标的平均距离（用于 reward 归一化）
        target_pos = self.sim.data.get_body_xpos("targetsat")
        dists = []
        for site_name in self.ARM_GOAL_SITES:
            dists.append(np.linalg.norm(
                self.sim.data.get_site_xpos(site_name) - target_pos))
        self._d_init = np.mean(dists)

    def _reset_sim(self):
        self._reset_docking_event_state()
        self.sim.set_state(self.initial_state)
        self.sim.forward()
        if getattr(self, 'success_mode', 'docking_hold') == 'fixed_base_reach':
            self._fixed_base_qpos = self.sim.data.qpos[0:7].copy()
            self._fixed_base_qvel = self.sim.data.qvel[0:6].copy()

        # Reset 2-phase docking lock
        self._targetsat_locked = False
        self._targetsat_offset = np.zeros(3)
        self._init_arm23_qpos = self.sim.data.qpos[19:31].copy()

        # 目标卫星固定位置
        target_x = 0.95
        target_y = 0.0
        target_z = 4.0
        self.sim.data.set_joint_qpos("targetsat:joint",
            [target_x, target_y, target_z, 1.0, 0.0, 0.0, 0.0])
        self.sim.data.set_joint_qvel("targetsat:joint", np.zeros(6))
        self.sim.forward()
        return True

    def _sample_goal(self):
        # 目标点 = targetsat 上的 site 位置 + 法向外偏移 0.1m
        # 这样臂到达的是"对接准备位"，不会碰到 targetsat
        target_center = self.sim.data.get_body_xpos("targetsat").copy()
        goals = []
        for site_name in self.ARM_GOAL_SITES:
            site_pos = self.sim.data.get_site_xpos(site_name).copy()
            # 法向方向：从 targetsat 中心指向 site
            normal = site_pos - target_center
            normal_norm = np.linalg.norm(normal)
            if normal_norm > 1e-6:
                normal = normal / normal_norm
            # 沿法向偏移 0.1m
            goal_pos = site_pos + normal * 0.1
            goals.append(goal_pos)

        # 设置可视化 target site
        for i, (site_name, goal) in enumerate(zip(["target0", "target1", "target2", "target3"], goals)):
            sid = self.sim.model.site_name2id(site_name)
            self.sim.model.site_pos[sid] = goal
        self.sim.forward()

        return goals[0], goals[1], goals[2], goals[3]

    def _is_success(self, achieved_goal, desired_goal):
        d = goal_distance(achieved_goal, desired_goal)
        return (d < self.distance_threshold).astype(np.float32)

    def _get_obs(self):
        # 基座 + 臂关节
        qpos = self.sim.data.qpos[:31].copy()   # base(7) + 4 arms(24)
        qvel = self.sim.data.qvel[:30].copy()   # base(6) + 4 arms(24)

        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        # 4 个末端位置和速度
        tip_pos = np.concatenate([
            self.sim.data.get_body_xpos(tip).copy() for tip in self.TIP_NAMES
        ])
        tip_vel = np.concatenate([
            self.sim.data.get_body_xvelp(tip).copy() * dt for tip in self.TIP_NAMES
        ])
        # 4 个目标位置
        goals = np.concatenate([
            self.goal.copy(), self.goal1.copy(),
            self.goal2.copy(), self.goal3.copy(),
        ])

        obs = np.concatenate([
            qpos,          # 31D
            qvel,          # 30D
            tip_pos,       # 12D
            tip_vel,       # 12D
            goals,         # 12D
        ])
        # Total: 31+30+12+12+12 = 97D

        return {
            "observation": obs.copy(),
            "achieved_goal": tip_pos[0:3].copy(),
            "achieved_goal1": tip_pos[3:6].copy(),
            "achieved_goal2": tip_pos[6:9].copy(),
            "achieved_goal3": tip_pos[9:12].copy(),
            "desired_goal": self.goal.copy(),
            "desired_goal1": self.goal1.copy(),
            "desired_goal2": self.goal2.copy(),
            "desired_goal3": self.goal3.copy(),
        }

    WRIST_BODIES = ["wrist_3_link", "wrist_3_link1", "wrist_3_link2", "wrist_3_link3"]
    # 每条臂的工具朝向轴（末端法兰的哪个轴指向工具）
    # 侧臂(Arm0/Arm1): y轴, 顶臂(Arm2/Arm3): z轴
    TOOL_AXIS_INDICES = [1, 1, 2, 2]  # 0=x, 1=y, 2=z

    def compute_reward(self, achieved_goal, desired_goal, info):
        """
        Stage 1论文主线：双侧臂对接 reward。

        当前论文聚焦 arm0/arm1 双侧臂自主对接，顶部 arm2/arm3 保留在
        MuJoCo 四臂模型中但在动作、prior 和 reward 中锁定。这样既保持
        整星惯量/耦合背景一致，又避免把未闭环的维修阶段混入本文主结果。

        Reward v7: goal-direction orientation + continuous orientation gate
                   + multi-level docking success metrics.
        """
        w_pos, w_ori, w2, w3, w4 = 0.001, 0.01, 1.0, 0.01, 0.05
        eps = 1e-6

        epoch = getattr(self, '_current_epoch', 500)
        base_progress = min(epoch / 500.0, 1.0)
        w_phi = 0.05 * base_progress
        w_omega = 0.01 * base_progress

        active_arms = [0, 1] if getattr(self, 'success_mode', 'docking_hold') == 'parallel_docking' else [0, 1, 2, 3]
        if not hasattr(self, '_ori_consecutive_steps'):
            self._ori_consecutive_steps = {i: 0 for i in range(4)}
        consecutive_bonus = 0.0
        STABILITY_THRESH = 0.05
        STABILITY_WINDOW = 10
        STABILITY_BONUS = 2.0

        total_reward = 0.0
        r_pos_sum = 0.0
        r_ori_sum = 0.0
        r_smooth_sum = 0.0
        r_energy_sum = 0.0
        d_vals = []
        e_vals = []
        signed_e_vals = []
        ori_gate_vals = []

        for i in active_arms:
            desired_goal_i = desired_goal[i*3:(i+1)*3]
            d = goal_distance(achieved_goal[i*3:(i+1)*3], desired_goal_i)
            e_pos_sq = d ** 2
            e_ori = self._compute_orientation_error(i, desired_goal_i=desired_goal_i)
            signed_e_ori = self._compute_orientation_error(i, desired_goal_i=desired_goal_i, signed=True)
            e_ori_sq = e_ori ** 2

            # Continuous curriculum: orientation matters increasingly inside 30 cm.
            ori_gate = np.clip((0.30 - d) / 0.25, 0.0, 1.0)
            w_ori_eff = w_ori * (1.0 + 4.0 * ori_gate)
            w_ori_eff = w_ori_eff * self._ori_weight_scale

            # Time-differential reward: positive when error decreases
            if not hasattr(self, '_prev_pos_sq'):
                self._prev_pos_sq = {i: e_pos_sq for i in range(4)}
                self._prev_ori_sq = {i: e_ori_sq for i in range(4)}
            prev_p = self._prev_pos_sq.get(i, e_pos_sq)
            prev_o = self._prev_ori_sq.get(i, e_ori_sq)
            r_pos_td = prev_p - e_pos_sq
            r_ori_td = prev_o - e_ori_sq
            self._prev_pos_sq[i] = e_pos_sq
            self._prev_ori_sq[i] = e_ori_sq

            # Mix absolute and differential reward (50/50)
            r_pos_abs = -(w_pos * e_pos_sq + np.log(w2 * e_pos_sq + eps))
            r_pos = 0.5 * r_pos_abs + 0.5 * r_pos_td
            if self._ori_reward_mode == "log_quad":
                r_ori_abs = -(w_ori_eff * e_ori_sq + np.log(w2 * e_ori_sq + eps))
            elif self._ori_reward_mode == "quad":
                r_ori_abs = -(self._ori_quad_weight * e_ori_sq)
            else:
                raise ValueError(f"Unsupported ori_reward_mode: {self._ori_reward_mode}")
            r_ori = 0.5 * r_ori_abs + 0.5 * r_ori_td

            if e_ori < STABILITY_THRESH:
                self._ori_consecutive_steps[i] += 1
                if self._ori_consecutive_steps[i] >= STABILITY_WINDOW:
                    consecutive_bonus += STABILITY_BONUS
                    self._ori_consecutive_steps[i] = 0
            else:
                self._ori_consecutive_steps[i] = 0

            u_t = info.get('action_' + str(i), np.zeros(6))
            u_prev = info.get('last_action_' + str(i), np.zeros(6))
            r_smooth = -w3 * np.sum((u_t - u_prev) ** 2)
            r_energy = -w4 * np.sum(u_t ** 2)

            total_reward += r_pos + r_ori + r_smooth + r_energy
            r_pos_sum += r_pos
            r_ori_sum += r_ori
            r_smooth_sum += r_smooth
            r_energy_sum += r_energy
            d_vals.append(d)
            e_vals.append(e_ori)
            signed_e_vals.append(signed_e_ori)
            ori_gate_vals.append(float(ori_gate))

        r_collision = self._compute_collision_penalty()

        base_quat = self.sim.data.get_body_xquat("chasersat").copy()
        body_id = self.sim.model.body_name2id("chasersat")
        base_angvel = self.sim.data.body_xvelr[body_id].copy()
        quat_err_angle = self._quat_error(base_quat, self.initial_base_att)
        r_base = -w_phi * quat_err_angle**2 - w_omega * np.sum(base_angvel**2)
        base_attitude_error, base_omega_norm, base_drift = self._base_constraint_metrics()
        base_attitude_ok = base_attitude_error < self.base_attitude_threshold
        base_omega_ok = base_omega_norm < self.base_omega_threshold
        base_drift_ok = base_drift < self.base_drift_threshold
        success_base_constraint = base_attitude_ok and base_omega_ok and base_drift_ok
        r_base_constrained = -float(self.base_reward_scale) * (
            (base_attitude_error / max(self.base_attitude_threshold, 1e-6)) ** 2
            + (base_omega_norm / max(self.base_omega_threshold, 1e-6)) ** 2
            + (base_drift / max(self.base_drift_threshold, 1e-6)) ** 2
        )

        d0, d1, d2, d3 = d_vals if len(d_vals) >= 4 else (d_vals[0], d_vals[1], 999.0, 999.0)
        e0, e1, e2, e3 = e_vals if len(e_vals) >= 4 else (e_vals[0], e_vals[1], 999.0, 999.0)
        signed_e0, signed_e1 = signed_e_vals[:2]
        success_pos_10cm = (d0 < 0.10) and (d1 < 0.10)
        success_pos_5cm = (d0 < 0.05) and (d1 < 0.05)
        success_ori_0_05 = (e0 < 0.05) and (e1 < 0.05)
        ori_window_relaxed = (e0 < self.ORI_RELAXED_THRESHOLD) and (e1 < self.ORI_RELAXED_THRESHOLD)
        success_docking_relaxed = success_pos_10cm and ori_window_relaxed
        success_base_constrained_reach = success_pos_10cm and success_base_constraint
        success_strict = success_pos_5cm and (e0 < 0.005) and (e1 < 0.005)

        event_bonus = 0.0
        entered_pos_now = bool(success_pos_10cm)
        entered_docking_now = bool(success_docking_relaxed)
        if entered_pos_now:
            if not self._entered_pos_10cm:
                event_bonus += 20.0
            self._entered_pos_10cm = True
            self._hold_pos_10cm_steps += 1
        else:
            self._hold_pos_10cm_steps = 0

        if entered_docking_now:
            if not self._entered_docking_relaxed:
                event_bonus += 50.0
            self._entered_docking_relaxed = True
            self._hold_docking_relaxed_steps += 1
        else:
            self._hold_docking_relaxed_steps = 0

        self._max_hold_pos_10cm_steps = max(self._max_hold_pos_10cm_steps, self._hold_pos_10cm_steps)
        self._max_hold_docking_relaxed_steps = max(
            self._max_hold_docking_relaxed_steps, self._hold_docking_relaxed_steps)

        if entered_pos_now:
            event_bonus += 2.0
        if entered_docking_now:
            event_bonus += 5.0

        success_hold_pos_10cm = self._hold_pos_10cm_steps >= self.POS_HOLD_WINDOW
        success_hold_docking_relaxed = self._hold_docking_relaxed_steps >= self.DOCKING_HOLD_WINDOW
        if success_hold_docking_relaxed:
            event_bonus += 100.0
        event_bonus *= self._event_reward_scale

        reward = {
            "sparse": float(success_docking_relaxed),
            "dense": total_reward + r_collision + r_base + (
                r_base_constrained if self.success_mode in ("base_constrained_reach", "parallel_docking") else 0.0
            ) + consecutive_bonus + event_bonus,
            "d0": float(d0), "d1": float(d1),
            "d2": float(d2), "d3": float(d3),
            "d_mean": float(np.mean(d_vals)),
            "e0": float(e0), "e1": float(e1),
            "signed_e0": float(signed_e0), "signed_e1": float(signed_e1),
            "ori_gate0": float(ori_gate_vals[0]), "ori_gate1": float(ori_gate_vals[1]),
            "success_pos_10cm": float(success_pos_10cm),
            "success_pos_5cm": float(success_pos_5cm),
            "success_ori_0.05": float(success_ori_0_05),
            "success_docking_relaxed": float(success_docking_relaxed),
            "success_strict": float(success_strict),
            "entered_pos_10cm": float(self._entered_pos_10cm),
            "entered_docking_relaxed": float(self._entered_docking_relaxed),
            "hold_pos_10cm_steps": float(self._hold_pos_10cm_steps),
            "hold_docking_relaxed_steps": float(self._hold_docking_relaxed_steps),
            "max_hold_pos_10cm_steps": float(self._max_hold_pos_10cm_steps),
            "max_hold_docking_relaxed_steps": float(self._max_hold_docking_relaxed_steps),
            "success_hold_pos_10cm": float(success_hold_pos_10cm),
            "success_hold_docking_relaxed": float(success_hold_docking_relaxed),
            "r_pos": float(r_pos_sum), "r_ori": float(r_ori_sum),
            "r_smooth": float(r_smooth_sum), "r_energy": float(r_energy_sum),
            "r_collision": float(r_collision), "r_base": float(r_base),
            "base_attitude_error": float(base_attitude_error),
            "base_omega_norm": float(base_omega_norm),
            "base_drift_metric": float(base_drift),
            "base_attitude_ok": float(base_attitude_ok),
            "base_omega_ok": float(base_omega_ok),
            "base_drift_ok": float(base_drift_ok),
            "success_base_constraint": float(success_base_constraint),
            "success_base_constrained_reach": float(success_base_constrained_reach),
            "r_base_constrained": float(r_base_constrained),
            "r_stability": float(consecutive_bonus),
            "r_event": float(event_bonus),
        }
        return reward

    def _base_constraint_metrics(self):
        base_quat = self.sim.data.get_body_xquat("chasersat").copy()
        base_pos = self.sim.data.get_body_xpos("chasersat").copy()
        body_id = self.sim.model.body_name2id("chasersat")
        base_angvel = self.sim.data.body_xvelr[body_id].copy()
        base_attitude_error = self._quat_error(base_quat, self.initial_base_att)
        base_drift = float(np.linalg.norm(base_pos - self.initial_base_pos))
        base_omega_norm = float(np.linalg.norm(base_angvel))
        return base_attitude_error, base_omega_norm, base_drift

    def _compute_orientation_error(self, arm_idx, desired_goal_i=None, signed=False):
        """
        计算第 i 条臂末端工具轴与对接目标方向的余弦距离。
        期望方向: 末端 → 当前臂的 desired goal。

        默认返回 1 - |alignment|，保持 v7 训练稳定性；signed=True 时返回
        1 - alignment，用于诊断工具轴是否真正正向朝向目标。
        """
        if desired_goal_i is None:
            desired_goal_i = getattr(self, ["goal", "goal1", "goal2", "goal3"][arm_idx]).copy()
        tip_pos = self.sim.data.get_body_xpos(self.TIP_NAMES[arm_idx]).copy()
        wrist_mat = self.sim.data.get_body_xmat(self.WRIST_BODIES[arm_idx]).reshape(3, 3).copy()

        tool_axis = wrist_mat[:, self.TOOL_AXIS_INDICES[arm_idx]]
        direction = np.asarray(desired_goal_i, dtype=np.float64) - tip_pos
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return 0.0
        direction = direction / dist

        alignment = float(np.clip(np.dot(tool_axis, direction), -1.0, 1.0))
        if signed:
            return 1.0 - alignment
        return 1.0 - abs(alignment)

    @staticmethod
    def _quat_error(q1, q2):
        """两个四元数之间的测地角距离（弧度），避免欧拉角奇异"""
        dot = np.clip(np.abs(np.dot(q1, q2)), 0.0, 1.0)
        return 2.0 * np.arccos(dot)

    def _compute_collision_penalty(self):
        """检测碰撞并返回惩罚值（臂-臂、臂-基座）"""
        penalty = 0.0
        for ci in range(self.sim.data.ncon):
            c = self.sim.data.contact[ci]
            g1 = self.sim.model.geom_id2name(c.geom1)
            g2 = self.sim.model.geom_id2name(c.geom2)
            if ('arm' in g1 and 'arm' in g2 and g1 != g2):
                penalty -= 0.5
            elif ('chasersat' == g1 and 'arm' in g2) or ('chasersat' == g2 and 'arm' in g1):
                penalty -= 0.3
        return penalty


class SpaceRobotCaptureRepair(SpacerobotEnv, gym.utils.EzPickle):
    """
    两阶段捕获-维修任务：
      Phase 1: 侧臂 arm1→dock_left, arm2→dock_right （捕获目标卫星）
      Phase 2: 顶臂 arm3→repair_point1, arm4→repair_point2 （维修）
    """

    SIDE_ARM_TIPS = ["tip_frame", "tip_frame1"]
    TOP_ARM_TIPS = ["tip_frame2", "tip_frame3"]
    DOCK_SITES = ["dock_left", "dock_right"]
    REPAIR_SITES = ["repair_point1", "repair_point2"]

    DOCK_THRESHOLD = 0.08    # 米：侧臂末端距离dock site小于此值即触发grasp
    REPAIR_THRESHOLD = 0.05  # 米：维修点判定阈值

    # PD虚拟焊接增益
    WELD_KP = 50.0
    WELD_KD = 10.0

    def __init__(self, reward_type="sparse", pro_type="MDP"):
        # 初始化实例变量（在父类__init__中_get_obs可能被调用）
        self.grasp_state = [False, False]
        self.grasp_rel_pos = None

        # 四臂关节初始位置 + 目标卫星自由关节初始位置
        initial_qpos = {
            # Arm1
            "arm:shoulder_pan_joint": 0.0,
            "arm:shoulder_lift_joint": 0.0,
            "arm:elbow_joint": 0.0,
            "arm:wrist_1_joint": 0.0,
            "arm:wrist_2_joint": 0.0,
            "arm:wrist_3_joint": 0.0,
            # Arm2
            "arm:shoulder_pan_joint1": 0.0,
            "arm:shoulder_lift_joint1": 0.0,
            "arm:elbow_joint1": 0.0,
            "arm:wrist_1_joint1": 0.0,
            "arm:wrist_2_joint1": 0.0,
            "arm:wrist_3_joint1": 0.0,
            # Arm3
            "arm:shoulder_pan_joint2": 0.0,
            "arm:shoulder_lift_joint2": 0.0,
            "arm:elbow_joint2": 0.0,
            "arm:wrist_1_joint2": 0.0,
            "arm:wrist_2_joint2": 0.0,
            "arm:wrist_3_joint2": 0.0,
            # Arm4
            "arm:shoulder_pan_joint3": 0.0,
            "arm:shoulder_lift_joint3": 0.0,
            "arm:elbow_joint3": 0.0,
            "arm:wrist_1_joint3": 0.0,
            "arm:wrist_2_joint3": 0.0,
            "arm:wrist_3_joint3": 0.0,
            # Target satellite freejoint (pos + quat)
            "targetsat:joint": [0.8, 0.0, 4.0, 1.0, 0.0, 0.0, 0.0],
        }
        SpacerobotEnv.__init__(
            self,
            MODEL_XML_PATH,
            n_substeps=20,
            distance_threshold=self.REPAIR_THRESHOLD,
            initial_qpos=initial_qpos,
            reward_type=reward_type,
            pro_type=pro_type,
            c_coeff=0.1,
        )
        gym.utils.EzPickle.__init__(self)
        self._ori_consecutive_steps = {0: 0, 1: 0, 2: 0, 3: 0}  # Fix B1: 连续保持计数器
        import importlib
        if importlib.util.find_spec('utils.domain_randomization', package=None) is not None:
            import sys
            sys.path.insert(0, '/workspace/backup/spacerobot')
            from utils.domain_randomization import SpaceRobotDomainRandomization
            self._domain_rand = SpaceRobotDomainRandomization()
            self._domain_rand.save_original_params(self.sim)
        else:
            self._domain_rand = None

        # Domain 参数记录
        self._current_domain_params = {}

    def _env_setup(self, initial_qpos):
        super()._env_setup(initial_qpos)
        # 记录目标卫星初始site位置（forward之后才有效）
        self.sim.forward()
        self.initial_target_pos = self.sim.data.get_body_xpos("targetsat").copy()
        self.initial_target_quat = self.sim.data.get_body_xquat("targetsat").copy()

    def reset(self):
        did_reset_sim = False
        while not did_reset_sim:
            did_reset_sim = self._reset_sim()

        # 随机化目标卫星位置（修复碰撞：0.8-1.0m，确保与chasersat不重叠）
        target_x = 0.9 + np.random.uniform(-0.1, 0.1)
        target_y = np.random.uniform(-0.1, 0.1)
        target_z = 4.0 + np.random.uniform(-0.1, 0.1)
        self.sim.data.set_joint_qpos("targetsat:joint",
            [target_x, target_y, target_z, 1.0, 0.0, 0.0, 0.0])
        # 给目标卫星小随机速度
        self.sim.data.set_joint_qvel("targetsat:joint",
            [np.random.uniform(-0.05, 0.05) for _ in range(3)] + [0, 0, 0])

        self.sim.forward()

        # 域随机化（在 sim forward 之后调用）
        if self._domain_rand is not None:
            self._current_domain_params = self._domain_rand.randomize(self.sim)
            self._current_domain_params['target_initial_pos'] = self.sim.data.get_body_xpos("targetsat").tolist()
            self._current_domain_params['target_initial_quat'] = self.sim.data.get_body_xquat("targetsat").tolist()

        # 重置抓取状态
        self.grasp_state = [False, False]
        self.grasp_rel_pos = None

        # 采样目标
        self._update_goals_from_target()
        self.goal, self.goal1, self.goal2, self.goal3 = \
            self.goal.copy(), self.goal1.copy(), self.goal2.copy(), self.goal3.copy()

        # 更新站点可视化
        for site_name, goal in [("target0", self.goal), ("target1", self.goal1),
                                 ("target2", self.goal2), ("target3", self.goal3)]:
            sid = self.sim.model.site_name2id(site_name)
            self.sim.model.site_pos[sid] = goal
        self.sim.forward()

        return self._get_obs()

    def _update_goals_from_target(self):
        """从目标卫星当前位姿更新目标位置"""
        self.goal  = self.sim.data.get_site_xpos("dock_left").copy()
        self.goal1 = self.sim.data.get_site_xpos("dock_right").copy()
        self.goal2 = self.sim.data.get_site_xpos("repair_point1").copy()
        self.goal3 = self.sim.data.get_site_xpos("repair_point2").copy()

    def _update_grasp_state(self):
        """检查侧臂末端是否接近dock site → 触发grasp"""
        for i in range(2):
            if self.grasp_state[i]:
                continue
            tip_pos = self.sim.data.get_body_xpos(self.SIDE_ARM_TIPS[i]).copy()
            dock_pos = self.sim.data.get_site_xpos(self.DOCK_SITES[i]).copy()
            dist = np.linalg.norm(tip_pos - dock_pos)
            if dist < self.DOCK_THRESHOLD:
                self.grasp_state[i] = True
                if self.grasp_rel_pos is None:
                    # 记录首次grasp时的相对位置
                    chaser_pos = self.sim.data.get_body_xpos("chasersat").copy()
                    target_pos = self.sim.data.get_body_xpos("targetsat").copy()
                    self.grasp_rel_pos = target_pos - chaser_pos

    def _apply_virtual_welds(self):
        """PD力约束：grasp后保持chaser-target相对位置和速度一致"""
        if not any(self.grasp_state):
            return
        if self.grasp_rel_pos is None:
            return

        chaser_pos = self.sim.data.get_body_xpos("chasersat").copy()
        target_pos = self.sim.data.get_body_xpos("targetsat").copy()
        chaser_vel = self.sim.data.get_body_xvelp("chasersat").copy()
        target_vel = self.sim.data.get_body_xvelp("targetsat").copy()

        # PD控制力
        rel_pos = target_pos - chaser_pos
        rel_vel = target_vel - chaser_vel
        F = -self.WELD_KP * (rel_pos - self.grasp_rel_pos) - self.WELD_KD * rel_vel

        # 应用到chaser satellite的freejoint（qfrc_applied前3个为力，后3个为力矩）
        self.sim.data.qfrc_applied[0:3] += F

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._set_action(action)
        self._step_callback()

        # 检测grasp
        self._update_grasp_state()
        # 施加虚拟焊接力
        self._apply_virtual_welds()
        # 更新目标
        self._update_goals_from_target()

        obs = self._get_obs()
        terminated = False
        truncated = False

        # 计算reward
        achieved_goal = np.concatenate([
            obs["achieved_goal"], obs["achieved_goal1"],
            obs["achieved_goal2"], obs["achieved_goal3"],
        ])
        desired_goal = np.concatenate([
            self.goal, self.goal1, self.goal2, self.goal3,
        ])
        info = {
            "is_success": self._is_success_raw(achieved_goal, desired_goal),
            "grasp_state": list(self.grasp_state),
        }
        reward = self.compute_reward(achieved_goal, desired_goal, info)

        done = False
        if self.pro_type == 'CMDP':
            cost = self.compute_cost(None)
            return obs, reward, done, {**info, "cost": cost}
        return obs, reward, done, info

    def _get_obs(self):
        # 基本状态：qpos + qvel（包含targetsat的自由关节）
        qpos = self.sim.data.qpos.copy()
        qvel = self.sim.data.qvel.copy()

        dt = self.sim.nsubsteps * self.sim.model.opt.timestep
        tip_pos = np.concatenate([
            self.sim.data.get_body_xpos("tip_frame"),
            self.sim.data.get_body_xpos("tip_frame1"),
            self.sim.data.get_body_xpos("tip_frame2"),
            self.sim.data.get_body_xpos("tip_frame3"),
        ])
        tip_vel = np.concatenate([
            self.sim.data.get_body_xvelp("tip_frame") * dt,
            self.sim.data.get_body_xvelp("tip_frame1") * dt,
            self.sim.data.get_body_xvelp("tip_frame2") * dt,
            self.sim.data.get_body_xvelp("tip_frame3") * dt,
        ])
        goals = np.concatenate([
            self.goal.copy(), self.goal1.copy(),
            self.goal2.copy(), self.goal3.copy(),
        ])
        target_pos = self.sim.data.get_body_xpos("targetsat").copy()
        target_quat = self.sim.data.get_body_xquat("targetsat").copy()
        grasp_float = np.array([float(g) for g in self.grasp_state])

        obs = np.concatenate([
            qpos,          # 38D
            qvel,          # 36D
            tip_pos,       # 12D
            tip_vel,       # 12D
            goals,         # 12D
            target_pos,    # 3D
            target_quat,   # 4D
            grasp_float,   # 2D
        ])
        # Total: 38+36+12+12+12+3+4+2 = 119D

        return {
            "observation": obs.copy(),
            "achieved_goal": tip_pos[0:3].copy(),
            "achieved_goal1": tip_pos[3:6].copy(),
            "achieved_goal2": tip_pos[6:9].copy(),
            "achieved_goal3": tip_pos[9:12].copy(),
            "desired_goal": self.goal.copy(),
            "desired_goal1": self.goal1.copy(),
            "desired_goal2": self.goal2.copy(),
            "desired_goal3": self.goal3.copy(),
        }

    def compute_reward(self, achieved_goal, desired_goal, info):
        d0 = goal_distance(achieved_goal[0:3], desired_goal[0:3])
        d1 = goal_distance(achieved_goal[3:6], desired_goal[3:6])
        d2 = goal_distance(achieved_goal[6:9], desired_goal[6:9])
        d3 = goal_distance(achieved_goal[9:12], desired_goal[9:12])

        both_grasped = self.grasp_state[0] and self.grasp_state[1]

        # 捕获奖励（始终激活）
        capture_progress = -(d0 + d1)

        # 维修奖励（捕获后才激活）
        if both_grasped:
            repair_progress = -(d2 + d3)
        else:
            repair_progress = 0.0

        # 抓取奖金
        grasp_bonus = sum([1.0 * g for g in self.grasp_state])

        # 阶段完成奖金
        phase_bonus = 0.0
        if both_grasped:
            phase_bonus += 5.0
        if both_grasped and d2 < self.REPAIR_THRESHOLD and d3 < self.REPAIR_THRESHOLD:
            phase_bonus += 10.0

        # 基座漂移惩罚
        base_drift = goal_distance(
            self.sim.data.get_body_xpos("chasersat"), self.initial_base_pos)
        coord_penalty = -0.5 * base_drift

        dense = (capture_progress + 2.0 * repair_progress
                 + grasp_bonus + phase_bonus + coord_penalty)

        reward = {
            "dense": dense,
            "sparse": float(info.get("is_success", False)),
            "capture_progress": capture_progress,
            "repair_progress": repair_progress,
            "phase_bonus": phase_bonus,
            "grasp_bonus": grasp_bonus,
        }
        return reward

    def _is_success_raw(self, achieved_goal, desired_goal):
        if not all(self.grasp_state):
            return False
        d2 = goal_distance(achieved_goal[6:9], desired_goal[6:9])
        d3 = goal_distance(achieved_goal[9:12], desired_goal[9:12])
        return bool(d2 < self.REPAIR_THRESHOLD and d3 < self.REPAIR_THRESHOLD)

    def get_domain_params(self) -> dict:
        """返回当前 episode 的 domain randomization 参数（用于日志记录）"""
        return self._current_domain_params.copy() if hasattr(self, '_current_domain_params') else {}
