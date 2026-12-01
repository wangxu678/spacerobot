import logging
import numpy as np

# --------------------------------------------------------------------------- #
# 依赖兼容层：必须在任何 env 模块被 import 之前执行
#   * mj_compat  —— 用官方 mujoco 实现 mujoco_py 的 API（并注册 sys.modules['mujoco_py']）
#   * gym_compat —— 重新注册 gym.envs.robotics（gym>=0.24 已移除）
# Windows / Linux / macOS 通用；见 docs/windows_port_log.md
# --------------------------------------------------------------------------- #
from . import mj_compat as _mj_compat  # noqa: F401
from . import gym_compat as _gym_compat

_gym_compat.install()

# Fix NumPy 2.x compatibility: np.bool8 was removed
# gym 0.26's passive_env_checker.py references np.bool8
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

from gym.envs.registration import register

logger = logging.getLogger(__name__)


register(
    id="SpaceRobotState-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotState",
    max_episode_steps=512,
)

register(
    id="SpaceRobotImage-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotImage",
    max_episode_steps=512,
)

register(
    id="SpaceRobotDualArm-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotDualArm",
    max_episode_steps=512,
)

register(
    id="SpaceRobotPointCloud-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotPointCloud",
    max_episode_steps=512,
)

register(
    id="SpaceRobotCost-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotCost",
    max_episode_steps=512,
)

register(
    id="SpaceRobotReorientation-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotReorientation",
    max_episode_steps=512,
)

register(
    id="SpaceRobotQuadArm-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotQuadArm",
    max_episode_steps=512,
)

register(
    id="SpaceRobotCaptureRepair-v0",
    entry_point="SpaceRobotEnv.envs:SpaceRobotCaptureRepair",
    max_episode_steps=1024,
)