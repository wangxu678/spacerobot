import numpy as np
import torch


def combined_shape(length, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


class ReplayBuffer:
    """
    A simple FIFO experience replay buffer for SAC agents.
    """

    def __init__(self, obs_dim, act_dim, size, dynamics_feature_dim=0):
        self.obs_buf = np.zeros(combined_shape(size, obs_dim), dtype=np.float32)
        self.obs2_buf = np.zeros(combined_shape(size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros(combined_shape(size, act_dim), dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.done_buf = np.zeros(size, dtype=np.float32)
        self.basin_distance_buf = np.zeros(size, dtype=np.float32)
        self.prior_buf = np.zeros(combined_shape(size, act_dim), dtype=np.float32)
        self.dynamics_feature_dim = int(dynamics_feature_dim)
        self.dyn_feat_buf = np.zeros(combined_shape(size, self.dynamics_feature_dim), dtype=np.float32)
        self.dyn_feat2_buf = np.zeros(combined_shape(size, self.dynamics_feature_dim), dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def store(self, obs, act, rew, next_obs, done, basin_distance=0.0, prior_action=None,
              dynamics_feature=None, dynamics_feature2=None):
        self.obs_buf[self.ptr] = obs
        self.obs2_buf[self.ptr] = next_obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.basin_distance_buf[self.ptr] = float(basin_distance)
        if prior_action is not None:
            self.prior_buf[self.ptr] = prior_action
        else:
            self.prior_buf[self.ptr] = 0.0
        if self.dynamics_feature_dim > 0:
            if dynamics_feature is not None:
                self.dyn_feat_buf[self.ptr] = dynamics_feature
            else:
                self.dyn_feat_buf[self.ptr] = 0.0
            if dynamics_feature2 is not None:
                self.dyn_feat2_buf[self.ptr] = dynamics_feature2
            else:
                self.dyn_feat2_buf[self.ptr] = 0.0
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, batch_size=32):
        idxs = np.random.randint(0, self.size, size=batch_size)
        batch = dict(
            obs=self.obs_buf[idxs],
            obs2=self.obs2_buf[idxs],
            act=self.act_buf[idxs],
            rew=self.rew_buf[idxs],
            done=self.done_buf[idxs],
            basin_distance=self.basin_distance_buf[idxs],
            prior_action=self.prior_buf[idxs],
            dynamics_feature=self.dyn_feat_buf[idxs],
            dynamics_feature2=self.dyn_feat2_buf[idxs],
        )
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}
