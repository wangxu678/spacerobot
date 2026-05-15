"""
gym 0.26+ compatibility wrappers for SpaceRobot environments.

gym >= 0.26 changed the step API from:
    obs, reward, done, info
to:
    obs, reward, terminated, truncated, info   (5 values, done split into two bools)

SpaceRobotEnv.step() still returns the old 4-tuple format, so these wrappers
bridge the gap.
"""
import gym
import numpy as np


class StepAPIWrapper(gym.Wrapper):
    """
    Converts the 4-tuple (obs, reward, done, info) returned by older-style
    environments into the gym 0.26+ 5-tuple format:
        (obs, reward, terminated, truncated, info)

    The original done signal is treated as `terminated`; `truncated` is always False.
    """

    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        result = self.env.step(action)

        # Handle both old 4-tuple and new 5-tuple formats
        if len(result) == 4:
            obs, reward, done, info = result
            # Ensure done is plain Python bool (gym 0.26+ checks isinstance(done, bool))
            if isinstance(done, (np.bool_, np.bool8)):
                done = bool(done)
            elif not isinstance(done, bool):
                done = bool(done)
            terminated = done
            truncated = False
        elif len(result) == 5:
            obs, reward, terminated, truncated, info = result
        else:
            raise ValueError(f"Unexpected step return length: {len(result)}")

        # Normalise reward to a scalar float
        if isinstance(reward, dict):
            reward = float(reward.get("dense", reward.get("sparse", 0.0)))
        elif not isinstance(reward, (int, float, np.integer, np.floating)):
            reward = float(reward)

        return obs, reward, terminated, truncated, info


class AutoResetWrapper(gym.Wrapper):
    """
    Automatically resets the environment when a terminal state is reached,
    matching the gym 0.26+ AutoResetWrapper behaviour.
    """

    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated:
            infos_for_reset = info.get("_infos", [{}])
            new_obs, _ = self.env.reset()
            # Store the final observation so that the user can see it
            info["final_observation"] = new_obs

        return obs, reward, terminated, truncated, info