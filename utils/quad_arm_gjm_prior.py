"""
Quad-Arm GJM Prior Policy for Free-Floating Space Robot
四臂广义雅可比矩阵逆运动学先验策略

扩展 DualArmGJMPrior 到4臂：
  - 支持 tip_frame, tip_frame1, tip_frame2, tip_frame3
  - 每条臂独立计算GJM伪逆
  - compute_prior_from_obs() 从97D观测提取目标并计算24D prior action
  - compute_prior_from_assignment() 根据分配矩阵计算prior
"""

import numpy as np
from typing import Optional


class QuadArmGJMPrior:
    """
    四臂GJM先验策略

    Usage:
        prior = QuadArmGJMPrior(gain=0.3, damping=1e-4)
        arm_ids = prior.get_all_arm_joint_ids(sim)
        action_24d = prior.compute_prior_from_obs(obs, sim, arm_ids)
    """

    TIP_NAMES = ["tip_frame", "tip_frame1", "tip_frame2", "tip_frame3"]
    ARM_SUFFIXES = ["", "1", "2", "3"]  # joint name suffix for each arm

    def __init__(self, gain: float = 0.3, damping: float = 1e-4):
        self.gain = gain
        self.damping = damping

    # ---- Jacobian & GJM helpers (same as DualArmGJMPrior) ----

    def _get_jacobian(self, sim, body_name: str) -> np.ndarray:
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
        JJT = J @ J.T
        n = JJT.shape[0]
        return J.T @ np.linalg.inv(JJT + self.damping * np.eye(n))

    def compute_gjm(self, sim, tip_body: str, base_body: str = "chasersat") -> np.ndarray:
        """GJM = J_t @ (I - J_b^+ @ J_b), 返回 (6, nv)"""
        J_t = self._get_jacobian(sim, tip_body)
        J_b = self._get_jacobian(sim, base_body)
        J_b_pinv = self._damped_pinv(J_b)
        I_nv = np.eye(sim.model.nv)
        P = I_nv - J_b_pinv @ J_b
        J_G = J_t @ P
        return J_G

    # ---- Joint ID helpers ----

    def get_arm_joint_ids(self, sim, suffix: str = "") -> np.ndarray:
        """获取指定臂的6个关节在qvel中的索引"""
        joint_names = [
            f"arm:shoulder_pan_joint{suffix}",
            f"arm:shoulder_lift_joint{suffix}",
            f"arm:elbow_joint{suffix}",
            f"arm:wrist_1_joint{suffix}",
            f"arm:wrist_2_joint{suffix}",
            f"arm:wrist_3_joint{suffix}",
        ]
        joint_ids = []
        for name in joint_names:
            jnt_id = sim.model.joint_name2id(name)
            dof_adr = sim.model.jnt_dofadr[jnt_id]
            joint_ids.append(dof_adr)
        return np.array(joint_ids, dtype=np.int32)

    def get_all_arm_joint_ids(self, sim) -> dict:
        """返回 {0: ids, 1: ids, 2: ids, 3: ids}"""
        return {
            i: self.get_arm_joint_ids(sim, suffix)
            for i, suffix in enumerate(self.ARM_SUFFIXES)
        }

    # ---- Prior computation ----

    # 目标卫星名称（用于计算朝向）
    TARGETSAT_BODY = "targetsat"
    WRIST_BODIES = ["wrist_3_link", "wrist_3_link1", "wrist_3_link2", "wrist_3_link3"]
    TOOL_AXIS_INDICES = [1, 1, 2, 2]  # 侧臂=y轴, 顶臂=z轴

    def compute_single_arm_prior(
        self, sim, arm_idx: int, goal_pos: np.ndarray,
        goal_ori: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        计算单条臂的GJM先验动作（6D关节速度）

        Args:
            sim: MjSim
            arm_idx: 臂索引 0~3
            goal_pos: 目标末端位置 (3,)
            goal_ori: 目标末端朝向（旋转矩阵 3x3 或 None）
                      如果为 None，只做位置 IK（朝向部分置零）
        Returns: (6,) 关节速度
        """
        tip_name = self.TIP_NAMES[arm_idx]
        suffix = self.ARM_SUFFIXES[arm_idx]

        # 当前末端位置
        pos = sim.data.get_body_xpos(tip_name).copy()

        # GJM (6 × nv)
        J_G = self.compute_gjm(sim, tip_name)

        if goal_ori is not None:
            # ---- 完整 6D IK: 位置 + 朝向 ----
            # 当前末端旋转矩阵
            cur_mat = sim.data.get_body_xmat(tip_name).reshape(3, 3).copy()

            # 位置误差 (3D)
            pos_err = goal_pos - pos
            v_pos = self.gain * pos_err

            # 朝向误差 (3D): 旋转矩阵误差向量
            # R_err = goal_ori @ cur_mat^T
            # omega = 0.5 * [R_err - R_err^T] 的反对称向量
            R_err = goal_ori @ cur_mat.T
            ori_err = 0.5 * np.array([
                R_err[2, 1] - R_err[1, 2],
                R_err[0, 2] - R_err[2, 0],
                R_err[1, 0] - R_err[0, 1],
            ])
            v_ori = self.gain * ori_err

            # 6D 期望速度
            v_des = np.concatenate([v_pos, v_ori])  # (6,)

            # GJM 伪逆求解（用完整 6D GJM）
            qvel_full = self._damped_pinv(J_G) @ v_des
        else:
            # ---- 只做位置 IK ----
            J_G_pos = J_G[:3, :]
            v_des = self.gain * (goal_pos - pos)
            qvel_full = self._damped_pinv(J_G_pos) @ v_des

        # 提取该臂6个关节速度
        joint_ids = self.get_arm_joint_ids(sim, suffix)
        u_arm = qvel_full[joint_ids]

        return u_arm

    def compute_prior_action(
        self,
        sim,
        goal_positions: np.ndarray,
        grasp_state=None,
    ) -> np.ndarray:
        """
        计算四臂先验动作（24D关节速度）

        Args:
            sim: MjSim
            goal_positions: (4, 3) 每条臂的目标位置
            grasp_state: list of 2 bool (arm1, arm2), True表示该臂已抓取（输出零动作）
                        如果为None或长度<4，则所有臂都计算prior
        Returns: (24,) 四臂关节速度
        """
        actions = []
        for i in range(4):
            # 只有前两个臂（侧臂）可能被抓取
            if grasp_state is not None and i < len(grasp_state) and grasp_state[i]:
                # 已抓取的臂：零动作（保持位置）
                actions.append(np.zeros(6))
            else:
                u_i = self.compute_single_arm_prior(sim, i, goal_positions[i])
                actions.append(u_i)
        return np.concatenate(actions)

    def compute_prior_action_per_agent(
        self,
        sim,
        goal_positions: np.ndarray,
        grasp_state=None,
    ) -> np.ndarray:
        """
        计算四臂先验动作（24D），按 agent 顺序排列：
        [pos0(3D), ori0(3D), pos1(3D), ori1(3D), pos2(3D), ori2(3D), pos3(3D), ori3(3D)]

        使用完整 6D IK（位置+朝向）计算关节速度，
        朝向目标：末端工具轴指向 targetsat 中心。

        Args:
            sim: MjSim
            goal_positions: (4, 3) 每条臂的目标位置
            grasp_state: list of bool, True表示该臂已抓取（输出零动作）
        Returns: (24,) 8个 agent 的先验动作
        """
        # 计算每条臂的期望朝向（旋转矩阵）
        target_center = sim.data.get_body_xpos(self.TARGETSAT_BODY).copy()
        goal_oris = []
        for i in range(4):
            tip_pos = sim.data.get_body_xpos(self.TIP_NAMES[i]).copy()
            # 期望方向：末端 → targetsat 中心
            direction = target_center - tip_pos
            dist = np.linalg.norm(direction)
            if dist < 1e-6:
                goal_oris.append(None)
                continue
            direction = direction / dist

            # 构造期望旋转矩阵：工具轴对准 direction
            tool_axis_idx = self.TOOL_AXIS_INDICES[i]
            # 当前旋转矩阵（用作基础）
            cur_mat = sim.data.get_body_xmat(self.TIP_NAMES[i]).reshape(3, 3).copy()

            # 用 Rodrigues 旋转构造：把当前工具轴旋转到 direction
            cur_tool_axis = cur_mat[:, tool_axis_idx]
            cross = np.cross(cur_tool_axis, direction)
            cross_norm = np.linalg.norm(cross)

            if cross_norm < 1e-6:
                # 已经对准或反向
                if np.dot(cur_tool_axis, direction) > 0:
                    goal_oris.append(cur_mat.copy())
                else:
                    # 180度旋转
                    R_flip = cur_mat.copy()
                    R_flip[:, tool_axis_idx] = -R_flip[:, tool_axis_idx]
                    goal_oris.append(R_flip)
            else:
                # Rodrigues 公式: R = I + [v]x + [v]x² * (1-cosθ)/sin²θ
                v = cross / cross_norm
                cos_a = np.clip(np.dot(cur_tool_axis, direction), -1, 1)
                K = np.array([
                    [0, -v[2], v[1]],
                    [v[2], 0, -v[0]],
                    [-v[1], v[0], 0]
                ])
                R_delta = np.eye(3) + K * np.sqrt(1 - cos_a**2) + K @ K * (1 - cos_a)
                goal_mat = R_delta @ cur_mat
                goal_oris.append(goal_mat)

        actions_per_agent = []
        for i in range(4):
            if grasp_state is not None and i < len(grasp_state) and grasp_state[i]:
                pos_prior = np.zeros(3)
                ori_prior = np.zeros(3)
            else:
                u_arm = self.compute_single_arm_prior(sim, i, goal_positions[i],
                                                      goal_ori=goal_oris[i])
                pos_prior = u_arm[:3]    # joints 1-3
                ori_prior = u_arm[3:6]  # joints 4-6
            actions_per_agent.append(pos_prior)
            actions_per_agent.append(ori_prior)
        return np.concatenate(actions_per_agent)

    def compute_prior_from_obs(
        self,
        obs: np.ndarray,
        sim,
        arm_joint_ids: Optional[dict] = None,
    ) -> np.ndarray:
        """
        从97D观测直接计算24D prior action

        obs结构（97D）：
          [0:31]   qpos (base[7] + 4arm[24])
          [31:61]  qvel (base[6] + 4arm[24])
          [61:64]  tip_frame pos
          [64:67]  tip_frame1 pos
          [67:70]  tip_frame2 pos
          [70:73]  tip_frame3 pos
          [73:76]  tip_frame vel
          [76:79]  tip_frame1 vel
          [79:82]  tip_frame2 vel
          [82:85]  tip_frame3 vel
          [85:88]  goal0 (for tip_frame)
          [88:91]  goal1 (for tip_frame1)
          [91:94]  goal2 (for tip_frame2)
          [94:97]  goal3 (for tip_frame3)
        """
        goals = np.array([
            obs[85:88],  # goal for arm1 (tip_frame)
            obs[88:91],  # goal for arm2 (tip_frame1)
            obs[91:94],  # goal for arm3 (tip_frame2)
            obs[94:97],  # goal for arm4 (tip_frame3)
        ])

        return self.compute_prior_action(sim, goals)

    def compute_prior_from_assignment(
        self,
        obs: np.ndarray,
        sim,
        assignment: np.ndarray,
        goals: np.ndarray,
    ) -> np.ndarray:
        """
        根据分配矩阵计算24D prior action

        Args:
            obs: 97D观测
            sim: MjSim
            assignment: (4, 4) 硬分配矩阵，A[i,j]=1 表示臂i→目标j
            goals: (4, 3) 四个目标位置
        Returns: (24,) 四臂关节速度
        """
        # assignment @ goals → 每条臂被分配的目标位置
        assigned_goals = assignment @ goals  # (4, 3)

        actions = []
        for i in range(4):
            u_i = self.compute_single_arm_prior(sim, i, assigned_goals[i])
            actions.append(u_i)
        return np.concatenate(actions)
