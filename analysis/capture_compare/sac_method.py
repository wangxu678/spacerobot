"""
SACCtrl: off-policy SAC residual controller for the tumbling capture comparison.

Mirrors methods._RLCtrl EXACTLY (same GJM prior, same two-stage gate, same
RL_SCALE) but drives a SAC squashed-Gaussian per-arm actor instead of the PPO
ArmActor. The applied env action is prior + RL_SCALE * delta, with delta=0
outside the two-stage gate and delta only on arms 0,1.

A SINGLE shared per-arm actor is used for both side arms (see
train_sac_tumbling.py for the design rationale). Interface matches the other
controllers: .reset(env) and .act(env, obs) -> action (24,).
"""

import os
import numpy as np
import torch

from env_setup import RL_SCALE, TWO_STAGE
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import split_obs, extract_goals, normalized_prior_action, max_tip_distance
from train_sac_tumbling import SquashedGaussianActor

DEFAULT_CKPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'runs', 'sac_tumbling', 'sac_tumbling_final.pt')


class SACCtrl:
    def __init__(self, ckpt=DEFAULT_CKPT):
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
        ck = torch.load(ckpt, map_location='cpu')
        obs_dim = int(ck.get('obs_dim', 31))
        act_dim = int(ck.get('act_dim', 6))
        hidden = tuple(ck.get('hidden', (256, 256)))
        res_scale = float(ck.get('residual_scale', 2.0))
        self.actor = SquashedGaussianActor(obs_dim, act_dim, hidden, res_scale)
        self.actor.load_state_dict(ck['actor_state_dict'])
        self.actor.eval()

    def reset(self, env):
        pass

    def act(self, env, obs):
        cur = extract_goals(obs)
        pa = normalized_prior_action(self.pr, env.u.sim, cur)
        delta = np.zeros(24)
        if max_tip_distance(obs) <= TWO_STAGE:
            ol = split_obs(obs)
            for i in (0, 1):
                with torch.no_grad():
                    a, _ = self.actor(
                        torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                delta[i * 6:i * 6 + 6] = a.numpy()
        return pa + RL_SCALE * delta
