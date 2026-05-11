"""
GJM-based Inverse Kinematics for Dual-Arm Free-Floating Space Robot
基于广义雅可比矩阵的双臂自由漂浮空间机器人逆运动学

核心思想：
  自由漂浮空间机器人没有固定基座，base姿态会随臂运动而改变。
  标准伪逆 J^+ 无法处理这种耦合，需要使用广义雅可比矩阵(GJM)：
    J_G = J_t - J_b * (I - J_b^+ * J_b)
  其中 J_t 为末端雅可比，J_b 为base雅可比。

参考：
  - 2209.01434 (EfficientLPT): Prior Policy Guidance
  - Maciejewski & Klein, "The Analytical Kinematics of Spatial Manipulators"
"""

import numpy as np
from typing import Tuple, Optional


class DualArmGJMPrior:
    """
    双臂广义雅可比矩阵逆运动学先验策略

    用法：
        prior = DualArmGJMPrior()
        action = prior.compute_prior(obs, goal1, goal2, sim)
    """

    def __init__(self, gain: float = 0.5, damping: float = 1e-4):
        """
        Args:
            gain: 末端速度增益，控制收敛速度
            damping: 阻尼最小二乘的阻尼系数，防止奇异
        """
        self.gain = gain
        self.damping = damping

    def _get_jacobian(self, sim, body_name: str) -> np.ndarray:
        """
        获取指定body相对于world的6×nv雅可比矩阵
        前3行为线速度，后3行为角速度

        Returns: (6, nv) 雅可比矩阵
        """
        import mujoco_py
        nv = sim.model.nv
        jacp = np.zeros(3 * nv)
        jacr = np.zeros(3 * nv)
        body_id = sim.model.body_name2id(body_name)
        mujoco_py.functions.mj_jacBody(sim.model, sim.data, jacp, jacr, body_id)
        jacp = jacp.reshape(3, nv)
        jacr = jacr.reshape(3, nv)
        return np.vstack([jacp, jacr])

    def _damped_pinv(self, J: np.ndarray) -> np.ndarray:
        """
        阻尼最小二乘伪逆：J^+ = J^T (J J^T + λ²I)^{-1}
        """
        JJT = J @ J.T
        n = JJT.shape[0]
        return J.T @ np.linalg.inv(JJT + self.damping * np.eye(n))

    def compute_gjm(self, sim, tip_body: str, base_body: str = "chasersat") -> np.ndarray:
        """
        计算广义雅可比矩阵

        GJM = J_t - J_b * (I - J_b^+ * J_b)

        对于自由漂浮机器人，base有6个自由度（freejoint），
        GJM将base的运动学效应从末端雅可比中"减去"。

        Args:
            sim: MjSim 仿真对象
            tip_body: 末端body名称
            base_body: base body名称

        Returns: (6, nv) 广义雅可比矩阵
        """
        J_t = self._get_jacobian(sim, tip_body)  # (6, nv)
        J_b = self._get_jacobian(sim, base_body)  # (6, nv)

        # J_b^+ 是 base 雅可比的伪逆
        J_b_pinv = self._damped_pinv(J_b)  # (nv, 6)

        # 投影矩阵：I - J_b^+ * J_b
        I_nv = np.eye(sim.model.nv)
        P = I_nv - J_b_pinv @ J_b  # (nv, nv)

        # 广义雅可比矩阵
        J_G = J_t @ P  # (6, nv)

        return J_G

    def compute_prior_action(
        self,
        sim,
        goal_pos1: np.ndarray,
        goal_pos2: np.ndarray,
        arm1_joint_ids: np.ndarray,
        arm2_joint_ids: np.ndarray,
        base_joint_id: int = 0,
    ) -> np.ndarray:
        """
        计算双臂Prior动作（12维关节速度指令）

        对每个臂分别用GJM求解逆运动学，同时考虑双臂协调约束。

        Args:
            sim: MjSim 仿真对象
            goal_pos1: 臂1末端目标位置 (3,)
            goal_pos2: 臂2末端目标位置 (3,)
            arm1_joint_ids: 臂1关节在qvel中的索引 (6,)
            arm2_joint_ids: 臂2关节在qvel中的索引 (6,)
            base_joint_id: base自由关节在qpos中的起始索引

        Returns: (12,) 关节速度指令
        """
        # 当前末端位置
        pos1 = sim.data.get_body_xpos("tip_frame").copy()
        pos2 = sim.data.get_body_xpos("tip_frame1").copy()

        # 末端位置误差
        err1 = goal_pos1 - pos1  # (3,)
        err2 = goal_pos2 - pos2  # (3,)

        # ---- 臂1 GJM逆运动学 ----
        J_G1 = self.compute_gjm(sim, "tip_frame")  # (6, nv)
        # 只取线速度部分（前3行），因为我们只关心位置
        J_G1_pos = J_G1[:3, :]  # (3, nv)

        # 阻尼伪逆求解全关节速度
        v_des1 = self.gain * err1  # 期望末端速度
        qvel_full1 = self._damped_pinv(J_G1_pos) @ v_des1  # (nv,)

        # 提取臂1的6个关节速度
        u_arm1 = qvel_full1[arm1_joint_ids]  # (6,)

        # ---- 臂2 GJM逆运动学 ----
        J_G2 = self.compute_gjm(sim, "tip_frame1")  # (6, nv)
        J_G2_pos = J_G2[:3, :]  # (3, nv)

        # 双臂协调约束：臂2额外考虑与臂1的相对位置
        offset_current = pos2 - pos1  # 当前双臂间距
        offset_desired = goal_pos2 - goal_pos1  # 期望双臂间距
        v_sync = 0.3 * (offset_desired - offset_current)  # 协调速度

        v_des2 = self.gain * err2 + v_sync
        qvel_full2 = self._damped_pinv(J_G2_pos) @ v_des2  # (nv,)

        u_arm2 = qvel_full2[arm2_joint_ids]  # (6,)

        # ---- 合并双臂动作 ----
        action = np.concatenate([u_arm1, u_arm2])  # (12,)

        return action

    def compute_prior_from_obs(
        self,
        obs: np.ndarray,
        sim,
        arm1_joint_ids: Optional[np.ndarray] = None,
        arm2_joint_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        从环境观测直接计算Prior动作

        obs结构（37维）：
          [0:19]  - qpos (base_qpos[7] + arm1_qpos[6] + arm2_qpos[6])
          [19:37] - qvel (base_qvel[6] + arm1_qvel[6] + arm2_qvel[6])
          [37:40] - tip_frame pos
          [40:43] - tip_frame1 pos
          [43:46] - tip_frame vel
          [46:49] - tip_frame1 vel
          [49:52] - goal1
          [52:55] - goal2

        注意：实际obs是拼接后的，需要从sim获取精确信息

        Args:
            obs: 环境观测向量
            sim: MjSim 仿真对象
            arm1_joint_ids: 臂1关节在sim.model.nv中的索引
            arm2_joint_ids: 臂2关节在sim.model.nv中的索引

        Returns: (12,) 关节速度指令
        """
        if arm1_joint_ids is None:
            arm1_joint_ids = self._get_arm_joint_ids(sim, "arm:")
        if arm2_joint_ids is None:
            arm2_joint_ids = self._get_arm_joint_ids(sim, "arm:", suffix="1")

        # 从obs中提取目标位置
        goal1 = obs[49:52]  # tip_frame 目标
        goal2 = obs[52:55]  # tip_frame1 目标

        return self.compute_prior_action(
            sim, goal1, goal2, arm1_joint_ids, arm2_joint_ids
        )

    def _get_arm_joint_ids(
        self, sim, prefix: str = "arm:", suffix: str = ""
    ) -> np.ndarray:
        """
        获取指定臂的关节在sim.data.qvel中的索引

        Args:
            sim: MjSim
            prefix: 关节名前缀（"arm:" for arm1, "arm:" for arm2）
            suffix: 关节名后缀（"" for arm1, "1" for arm2）

        Returns: (6,) 关节索引数组
        """
        joint_names = [
            f"{prefix}shoulder_pan_joint{suffix}",
            f"{prefix}shoulder_lift_joint{suffix}",
            f"{prefix}elbow_joint{suffix}",
            f"{prefix}wrist_1_joint{suffix}",
            f"{prefix}wrist_2_joint{suffix}",
            f"{prefix}wrist_3_joint{suffix}",
        ]
        joint_ids = []
        for name in joint_names:
            jnt_id = sim.model.joint_name2id(name)
            dof_adr = sim.model.jnt_dofadr[jnt_id]
            joint_ids.append(dof_adr)
        return np.array(joint_ids, dtype=np.int32)


def test_prior():
    """
    测试GJM先验策略：在SpaceRobotDualArm环境中运行，验证末端收敛
    """
    import sys
    sys.path.insert(0, '/home/wangxu/school/SpaceRobotEnv')
    import gym
    import SpaceRobotEnv

    env = gym.make('SpaceRobotDualArm-v0')
    prior = DualArmGJMPrior(gain=0.3, damping=1e-4)

    # 获取关节索引
    sim = env.sim
    arm1_ids = prior._get_arm_joint_ids(sim, "arm:", suffix="")
    arm2_ids = prior._get_arm_joint_ids(sim, "arm:", suffix="1")

    print(f"Arm1 joint qvel indices: {arm1_ids}")
    print(f"Arm2 joint qvel indices: {arm2_ids}")
    print(f"nv = {sim.model.nv}")

    # 运行100步测试
    obs_dict = env.reset()
    obs = obs_dict['observation']

    initial_pos1 = sim.data.get_body_xpos("tip_frame").copy()
    initial_pos2 = sim.data.get_body_xpos("tip_frame1").copy()
    goal1 = obs_dict['desired_goal']
    goal2 = obs_dict['desired_goal1']

    print(f"\nInitial tip1 pos: {initial_pos1}")
    print(f"Initial tip2 pos: {initial_pos2}")
    print(f"Goal1: {goal1}")
    print(f"Goal2: {goal2}")
    print(f"Initial dist1: {np.linalg.norm(initial_pos1 - goal1):.4f}")
    print(f"Initial dist2: {np.linalg.norm(initial_pos2 - goal2):.4f}")

    max_steps = 500
    for t in range(max_steps):
        action = prior.compute_prior_from_obs(obs, sim, arm1_ids, arm2_ids)

        # 裁剪到动作空间范围
        action = np.clip(action, env.action_space.low, env.action_space.high)

        obs_dict, reward, done, info = env.step(action)
        obs = obs_dict['observation']

        if (t + 1) % 50 == 0:
            pos1 = sim.data.get_body_xpos("tip_frame").copy()
            pos2 = sim.data.get_body_xpos("tip_frame1").copy()
            d1 = np.linalg.norm(pos1 - goal1)
            d2 = np.linalg.norm(pos2 - goal2)
            base_att = sim.data.get_body_xquat("chasersat").copy()
            print(f"Step {t+1}: d1={d1:.4f}, d2={d2:.4f}, "
                  f"base_att={base_att}, success={info.get('is_success', False)}")

    final_pos1 = sim.data.get_body_xpos("tip_frame").copy()
    final_pos2 = sim.data.get_body_xpos("tip_frame1").copy()
    print(f"\nFinal tip1 pos: {final_pos1}")
    print(f"Final tip2 pos: {final_pos2}")
    print(f"Final dist1: {np.linalg.norm(final_pos1 - goal1):.4f}")
    print(f"Final dist2: {np.linalg.norm(final_pos2 - goal2):.4f}")
    print(f"Success: {info.get('is_success', False)}")

    env.close()


if __name__ == "__main__":
    test_prior()
