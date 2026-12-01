"""把 gym 0.21 的 ``gym.envs.robotics`` 子包重新注册进 ``sys.modules``。

背景：仓库里 8 个 env 都在做 ``from gym.envs.robotics import utils / rotations``，
这个子包在 gym >= 0.24 被删除（robotics 环境迁移去了 robosuite / gymnasium）。
本项目实际只用到其中两个纯 Python 文件：

* ``rotations`` —— 四元数/欧拉角互转（无第三方依赖，原样 vendor）
* ``utils``     —— ``reset_mocap_welds`` / ``robot_get_obs`` 等（仅依赖 numpy + mujoco_py）

因此这里把 gym 0.21.0 的这两个文件原样 vendor 进 ``SpaceRobotEnv/``，再注册成
``gym.envs.robotics``，从而**不需要改任何 env 文件**。数值语义与 gym 0.21 完全一致。
"""

import sys
import types

import gym  # noqa: F401
import gym.envs  # noqa: F401


def install():
    """注册 gym.envs.robotics（幂等）。返回 True 表示本次做了注册。"""
    if "gym.envs.robotics" in sys.modules:
        return False

    # 如果当前 gym 版本自带该子包，直接用官方的
    import importlib

    try:
        importlib.import_module("gym.envs.robotics")
        return False
    except Exception:
        pass

    from . import gym_robotics_utils_v021 as utils
    from . import gym_rotations_v021 as rotations

    pkg = types.ModuleType("gym.envs.robotics")
    pkg.__path__ = []  # 标记为 package
    pkg.utils = utils
    pkg.rotations = rotations

    sys.modules["gym.envs.robotics"] = pkg
    sys.modules["gym.envs.robotics.utils"] = utils
    sys.modules["gym.envs.robotics.rotations"] = rotations
    gym.envs.robotics = pkg
    return True
