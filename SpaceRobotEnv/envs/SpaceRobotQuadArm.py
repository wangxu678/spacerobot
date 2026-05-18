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
        obs = self._get_obs()
        done = False  # always non-terminal in this environment
        terminated = False
        truncated = False

        # obs 转 float32 ndarray
        if isinstance(obs, dict):
            obs_arr = obs['observation'].astype(np.float32)
        else:
            obs_arr = obs.astype(np.float32) if hasattr(obs, 'astype') else obs

        # 保存上一步 action，用于 reward 中的动作平滑项
        if not hasattr(self, '_last_actions'):
            self._last_actions = np.zeros(24)

        info = {
            # Stage 1: 只判侧臂 (arm0+arm1) 的位置+朝向
            "is_success": (self._is_success(obs["achieved_goal"], self.goal)
            and self._is_success(obs["achieved_goal1"], self.goal1)
            and self._compute_orientation_error(0) < 0.1
            and self._compute_orientation_error(1) < 0.1),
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
            return obs_arr, reward_val, terminated, truncated, {**info, "cost": cost}
        return obs_arr, reward_val, terminated, truncated, info

    def reset(self):
        """Reset the simulator. Returns dict observation (GoalEnv API)."""
        import gym.core
        obs_dict = gym.core.Env.reset(self)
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
                cam_pos = np.array([0.5, 0, 5, 0.3, -30, 0])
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
        # Stage 1: 顶臂 (arm2+arm3, ctrl[12:24]) 锁定到初始姿态
        action_locked = action.copy()
        action_locked[12:24] = 0.0
        self.sim.data.ctrl[:] = action_locked * 0.2
        for _ in range(self.n_substeps):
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

    def __init__(self, reward_type="sparse", pro_type="MDP"):
        # 初始位姿：参考 demo 效果，臂预弯曲在卫星侧面，靠近目标
        # 目标方向：dock_left/dock_right 在卫星侧面（Y方向偏移）
        # 侧臂需要：肩向Y方向旋、肘弯折、末端朝向目标
        import math
        initial_qpos = {
            # Arm1 (侧臂-左): 肩旋45°朝Y+, 肩抬-40°, 肘弯50°
            "arm:shoulder_pan_joint": math.radians(45),
            "arm:shoulder_lift_joint": math.radians(-40),
            "arm:elbow_joint": math.radians(50),
            "arm:wrist_1_joint": math.radians(10),
            "arm:wrist_2_joint": math.radians(-10),
            "arm:wrist_3_joint": 0.0,
            # Arm2 (侧臂-右): 肩旋45°朝Y-, 肩抬-40°, 肘弯50°
            "arm:shoulder_pan_joint1": math.radians(45),
            "arm:shoulder_lift_joint1": math.radians(-40),
            "arm:elbow_joint1": math.radians(50),
            "arm:wrist_1_joint1": math.radians(-10),
            "arm:wrist_2_joint1": math.radians(10),
            "arm:wrist_3_joint1": 0.0,
            # Arm3 (顶臂-左): 肩旋-30°, 肩抬40°, 肘弯40°
            "arm:shoulder_pan_joint2": math.radians(-30),
            "arm:shoulder_lift_joint2": math.radians(40),
            "arm:elbow_joint2": math.radians(40),
            "arm:wrist_1_joint2": 0.0,
            "arm:wrist_2_joint2": 0.0,
            "arm:wrist_3_joint2": 0.0,
            # Arm4 (顶臂-右): 肩旋30°, 肩抬40°, 肘弯40°
            "arm:shoulder_pan_joint3": math.radians(30),
            "arm:shoulder_lift_joint3": math.radians(40),
            "arm:elbow_joint3": math.radians(40),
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
        gym.utils.EzPickle.__init__(self)

    def _reset_sim(self):
        self.sim.set_state(self.initial_state)
        self.sim.forward()

        # 目标卫星固定位置（先验证 pipeline，后续再加随机化）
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
        Reward v4: 势函数 shaping + 线性靠近奖励 + 连续到达 bonus：连续梯度 + 量纲对齐 + pos/ori 联合 bonus

        设计原则：
          1. d > 0.05m 时无正奖励（消除局部最优陷阱）
          2. 线性项保底梯度（d→0 时不消失）
          3. bonus 连续衰减（消除阈值边缘 chattering）
          4. bonus 仅在 pos+ori 同时达标时发放（防止只刷位置）
          5. r_ori 缩放到和 r_pos 同量级
        """
        # ---- 参数 ----
        # ---- 参数 ----
        k_near = 5.0           # 靠近奖励增益
        k_far = 2.0            # 初始距离惩罚系数
        d_init = 0.35          # 初始平均距离（归一化基准）
        k_bonus = 10.0         # 到达 bonus 幅值
        pos_threshold = 0.05   # m
        ori_threshold = 0.1    # rad
        w_ori = 1.0            # 朝向项权重（与位置同量级）
        w_smooth = 0.01        # 动作平滑
        w_energy = 0.005       # 能耗

        # Base disturbance warm-up
        epoch = getattr(self, '_current_epoch', 200)
        if epoch < 50:
            w_phi, w_omega = 0.0, 0.0
        elif epoch < 200:
            progress = (epoch - 50) / 150.0
            w_phi, w_omega = 0.05 * progress, 0.01 * progress
        else:
            w_phi, w_omega = 0.05, 0.01

        total_reward = 0.0
        r_pos_sum = 0.0
        r_ori_sum = 0.0
        r_smooth_sum = 0.0
        r_energy_sum = 0.0
        active_arms = [0, 1]  # Stage 1: 只训侧臂
        all_arm_success = True

        for i in active_arms:
            # 位置误差 (m)
            d = goal_distance(achieved_goal[i*3:(i+1)*3], desired_goal[i*3:(i+1)*3])

            # 朝向误差 (rad)
            e_ori = self._compute_orientation_error(i)

            # 位置 reward: 靠近奖励 - 初始距离惩罚
            # d=0.35 → -0.70 | d=0.20 → +1.74 | d=0.05 → +4.19
            r_pos = k_near * (1.0 - d / d_init) - k_far * d

            # 朝向 reward: 同结构，用 π 作为归一化基准
            r_ori = w_ori * (k_near * (1.0 - e_ori / np.pi) - k_far * e_ori)

            # 联合到达 bonus（连续衰减，仅 pos+ori 同时达标）
            if d < pos_threshold and e_ori < ori_threshold:
                bonus = k_bonus * np.exp(-d / 0.1) * np.exp(-e_ori / 0.5)
            else:
                bonus = 0.0
                all_arm_success = False

            # 动作平滑项
            u_t = info.get('action_' + str(i), np.zeros(6))
            u_prev = info.get('last_action_' + str(i), np.zeros(6))
            r_smooth = -w_smooth * np.sum((u_t - u_prev) ** 2)

            # 能耗项
            r_energy = -w_energy * np.sum(u_t ** 2)

            total_reward += r_pos + r_ori + bonus + r_smooth + r_energy
            r_pos_sum += r_pos
            r_ori_sum += r_ori
            r_smooth_sum += r_smooth
            r_energy_sum += r_energy

        # 碰撞惩罚
        r_collision = self._compute_collision_penalty()

        # 基座扰动惩罚
        base_quat = self.sim.data.get_body_xquat("chasersat").copy()
        body_id = self.sim.model.body_name2id("chasersat")
        base_angvel = self.sim.data.body_xvelr[body_id].copy()
        quat_err_angle = self._quat_error(base_quat, self.initial_base_att)
        r_base = -w_phi * quat_err_angle**2 - w_omega * np.sum(base_angvel**2)

        # 全臂成功 bonus（稀疏大信号）
        # Stage 1: 全臂成功只判侧臂
        d0 = goal_distance(achieved_goal[0:3], desired_goal[0:3])
        d1 = goal_distance(achieved_goal[3:6], desired_goal[3:6])
        all_success = (d0 < 0.05) and (d1 < 0.05)

        reward = {
            "sparse": float(all_success),
            "dense": total_reward + r_collision + r_base,
            "d0": d0, "d1": d1,
            "r_pos": r_pos_sum, "r_ori": r_ori_sum,
            "r_smooth": r_smooth_sum, "r_energy": r_energy_sum,
            "r_collision": r_collision, "r_base": r_base,
        }
        return reward

    def _compute_orientation_error(self, arm_idx):
        """
        计算第 i 条臂末端工具轴与期望方向的夹角误差 (弧度)
        期望方向: 末端 → targetsat 中心
        """
        target_center = self.sim.data.get_body_xpos("targetsat").copy()
        tip_pos = self.sim.data.get_body_xpos(self.TIP_NAMES[arm_idx]).copy()
        wrist_mat = self.sim.data.get_body_xmat(self.WRIST_BODIES[arm_idx]).reshape(3, 3).copy()

        tool_axis = wrist_mat[:, self.TOOL_AXIS_INDICES[arm_idx]]
        direction = target_center - tip_pos
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return 0.0
        direction = direction / dist

        alignment = np.dot(tool_axis, direction)
        angle = np.arccos(np.clip(np.abs(alignment), 0, 1))
        return angle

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

        # Domain Randomization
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
        import gym.core
        obs_dict = gym.core.Env.reset(self)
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

        if self.pro_type == 'CMDP':
            cost = self.compute_cost(None)
            return obs, reward, terminated, truncated, {**info, "cost": cost}
        return obs, reward, terminated, truncated, info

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
