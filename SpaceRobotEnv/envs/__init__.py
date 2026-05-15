import importlib as imp

# ---- gym.GoalEnv shim for gym >= 0.26 compatibility ----
import gym
if not hasattr(gym, 'GoalEnv'):
    # gym 0.26+ removed GoalEnv; backport it from gym.envs.GoalEnv
    try:
        from gym.envs.GoalEnv import GoalEnv as GoalEnv
    except ImportError:
        # Fallback: build a minimal GoalEnv from gym.Env
        class _GoalEnv(gym.Env):
            """Minimal shim for environments that inherit from gym.GoalEnv."""
            def reset(self, **kwargs):
                return self._reset(**kwargs)

            def compute_reward(self, achieved_goal, desired_goal, info):
                return self._compute_reward(achieved_goal, desired_goal, info)
        GoalEnv = _GoalEnv
    gym.GoalEnv = GoalEnv

# ---- now import the environments ----
from .SpaceRobotQuadArm import SpaceRobotQuadArm
from .SpaceRobotQuadArm import SpaceRobotCaptureRepair

try:
    from .SpaceRobotDualArm import SpaceRobotDualArm
except ImportError:
    pass

try:
    from .SpaceRobotImage import SpaceRobotImage
except ImportError:
    pass

try:
    from .SpaceRobotState import SpaceRobotState
except ImportError:
    pass

try:
    from .SpaceRobotCost import SpaceRobotCost
except ImportError:
    pass

try:
    from .SpaceRobotReorientation import SpaceRobotReorientation
except ImportError:
    pass
