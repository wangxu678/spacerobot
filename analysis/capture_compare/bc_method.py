import os, sys, numpy as np, torch
# residual_policy.py lives at the repo root (not in the worktree); make it importable
# WITHOUT shadowing the worktree's `utils` package -- append (not insert) so the
# worktree paths set up by env_setup keep priority.
_REPO_ROOT = '/workspace/backup/spacerobot'
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action, max_tip_distance
from residual_policy import (ResidualPolicy, ACTIVE_ACTION_DIM,
                             combine_prior_residual)
from env_setup import TWO_STAGE

BC_CKPT = '/workspace/backup/spacerobot/runs/tumbling_bc.pt'


class BCCtrl:
    """Pure behavior-cloning baseline (tumbling_bc): residual-on-GJM-prior policy.

    Mirrors train_tumbling_bc.py exactly:
      - ResidualPolicy(obs_dim=109, action_dim=ACTIVE_ACTION_DIM), load ck['policy']
      - per step: pa = prior(cur_goals); res = tanh-policy(FULL 109-D obs)
                  action = combine_prior_residual(pa, res, residual_scale, low, high)
      - residual applied only inside the two-stage window (max_tip_distance <= TWO_STAGE)
    """

    def __init__(self, ckpt=BC_CKPT):
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
        ck = torch.load(ckpt, map_location='cpu')
        self.residual_scale = float(ck.get('residual_scale', 0.3))
        self.policy = ResidualPolicy(obs_dim=109, action_dim=ACTIVE_ACTION_DIM)
        self.policy.load_state_dict(ck['policy'])
        self.policy.eval()

    def reset(self, env):
        pass

    def act(self, env, obs):
        cur = extract_goals(obs)
        pa = normalized_prior_action(self.pr, env.u.sim, cur)
        if max_tip_distance(obs) <= TWO_STAGE:
            with torch.no_grad():
                res = self.policy(
                    torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                ).squeeze(0).numpy()
            return combine_prior_residual(pa, res, self.residual_scale,
                                          env.action_space.low, env.action_space.high)
        return pa
