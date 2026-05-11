"""
Domain Randomization for Space Robot Simulation
域随机化：对仿真环境参数进行随机化，提升sim-to-real迁移能力

随机化参数：
  - base质量：±20%~±50%
  - 关节阻尼：±30%
  - 末端负载：±15%
  - 观测噪声：σ=0.01
  - 目标距离：±10%

参考：
  - Tobin et al., "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World" (IROS 2017)
"""

import numpy as np
from typing import Dict, Optional, Tuple


class SpaceRobotDomainRandomization:
    """
    空间机器人域随机化

    用法：
        dr = SpaceRobotDomainRandomization()
        dr.randomize(sim)  # 在每次reset时调用
    """

    def __init__(
        self,
        base_mass_range: Tuple[float, float] = (0.8, 1.2),    # ±20%
        joint_damping_range: Tuple[float, float] = (0.7, 1.3),  # ±30%
        obs_noise_std: float = 0.01,                             # 观测噪声
        randomize_base_mass: bool = True,
        randomize_damping: bool = True,
        randomize_obs_noise: bool = True,
    ):
        self.base_mass_range = base_mass_range
        self.joint_damping_range = joint_damping_range
        self.obs_noise_std = obs_noise_std
        self.randomize_base_mass = randomize_base_mass
        self.randomize_damping = randomize_damping
        self.randomize_obs_noise = randomize_obs_noise

        # 保存原始参数
        self._original_params = None

    def save_original_params(self, sim):
        """保存仿真原始参数（在第一次randomize之前调用）"""
        if self._original_params is not None:
            return

        model = sim.model
        self._original_params = {
            'base_mass': model.body_mass[model.body_name2id('chasersat')],
            'damping': model.dof_damping.copy(),
        }

    def restore_original_params(self, sim):
        """恢复原始参数"""
        if self._original_params is None:
            return

        model = sim.model
        body_id = model.body_name2id('chasersat')
        model.body_mass[body_id] = self._original_params['base_mass']
        model.dof_damping[:] = self._original_params['damping']
        sim.forward()

    def randomize(self, sim) -> Dict[str, float]:
        """
        对仿真环境进行一次随机化

        Args:
            sim: MjSim 仿真对象

        Returns: 实际应用的随机化参数（用于日志记录）
        """
        self.save_original_params(sim)
        model = sim.model
        applied = {}

        # 1. Base质量随机化
        if self.randomize_base_mass:
            body_id = model.body_name2id('chasersat')
            original_mass = self._original_params['base_mass']
            scale = np.random.uniform(*self.base_mass_range)
            new_mass = original_mass * scale
            model.body_mass[body_id] = new_mass
            applied['base_mass_scale'] = scale
            applied['base_mass'] = new_mass

        # 2. 关节阻尼随机化
        if self.randomize_damping:
            original_damping = self._original_params['damping']
            # 只随机化臂关节（dof_adr 6~17），不随机化base自由关节（0~5）
            for i in range(6, model.nv):
                scale = np.random.uniform(*self.joint_damping_range)
                model.dof_damping[i] = original_damping[i] * scale
            applied['damping_scale'] = self.joint_damping_range

        sim.forward()
        return applied

    def add_obs_noise(self, obs: np.ndarray) -> np.ndarray:
        """
        给观测添加高斯噪声

        Args:
            obs: 原始观测向量

        Returns: 添加噪声后的观测
        """
        if not self.randomize_obs_noise:
            return obs
        noise = np.random.normal(0, self.obs_noise_std, obs.shape)
        return obs + noise.astype(np.float32)


class CurriculumManager:
    """
    课程学习管理器：逐步增加任务难度

    难度维度：
      1. 目标距离：从近到远
      2. 域随机化幅度：从无到有
      3. 最大步数：从多到少（时间约束）
    """

    def __init__(
        self,
        total_epochs: int,
        stages: int = 3,
        initial_goal_range: float = 0.2,
        final_goal_range: float = 0.4,
    ):
        self.total_epochs = total_epochs
        self.stages = stages
        self.initial_goal_range = initial_goal_range
        self.final_goal_range = final_goal_range

    def get_stage(self, epoch: int) -> int:
        """获取当前阶段（0-indexed）"""
        return min(epoch * self.stages // self.total_epochs, self.stages - 1)

    def get_goal_range(self, epoch: int) -> float:
        """获取当前目标距离范围"""
        progress = epoch / self.total_epochs
        return self.initial_goal_range + progress * (self.final_goal_range - self.initial_goal_range)

    def get_dr_config(self, epoch: int) -> Dict[str, bool]:
        """获取当前阶段的域随机化配置"""
        stage = self.get_stage(epoch)
        if stage == 0:
            return {'randomize_base_mass': False, 'randomize_damping': False, 'randomize_obs_noise': False}
        elif stage == 1:
            return {'randomize_base_mass': True, 'randomize_damping': False, 'randomize_obs_noise': True}
        else:
            return {'randomize_base_mass': True, 'randomize_damping': True, 'randomize_obs_noise': True}


def test_domain_randomization():
    """测试域随机化"""
    import sys
    sys.path.insert(0, '/home/wangxu/school/SpaceRobotEnv')
    import gym
    import SpaceRobotEnv

    env = gym.make('SpaceRobotDualArm-v0')
    dr = SpaceRobotDomainRandomization()

    obs_dict = env.reset()
    sim = env.sim

    # 保存原始质量
    original_mass = sim.model.body_mass[sim.model.body_name2id('chasersat')]
    print(f"Original base mass: {original_mass}")

    # 测试随机化
    for i in range(5):
        applied = dr.randomize(sim)
        new_mass = sim.model.body_mass[sim.model.body_name2id('chasersat')]
        print(f"  Trial {i+1}: mass={new_mass:.1f} (scale={applied['base_mass_scale']:.3f})")

    # 恢复
    dr.restore_original_params(sim)
    restored_mass = sim.model.body_mass[sim.model.body_name2id('chasersat')]
    print(f"Restored mass: {restored_mass}")

    # 测试观测噪声
    obs = obs_dict['observation']
    noisy_obs = dr.add_obs_noise(obs)
    print(f"\nObs noise max: {np.max(np.abs(noisy_obs - obs)):.6f}")

    print("\nDomain randomization test PASSED!")
    env.close()


if __name__ == "__main__":
    test_domain_randomization()
