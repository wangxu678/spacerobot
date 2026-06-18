import os, numpy as np, torch
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import (ArmActor, split_obs, extract_goals,
                      normalized_prior_action, max_tip_distance)
from tumbling_capture_wrapper import SIDE_SITES
from env_setup import LEAD, RL_SCALE, TWO_STAGE

_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
PPO_CKPTS = {'rl_clean': 'runs/ppo_quad/ppo_final_epoch30.pt',
             'rl_dr':    'runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt'}
# NOTE: despite the name, this is the full set make_controller() handles (analytic + PPO-RL); sac/bc are added separately via their own controllers.
ANALYTIC_METHODS = ['prior', 'ff', 'ff_lpf', 'rl_clean', 'rl_dr']

def _site_vels(env):
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    sites = [env.u.sim.data.get_site_xpos(s).copy() for s in SIDE_SITES]
    return sites, [np.cross(env._w, s - tc) for s in sites]

class _PriorCtrl:
    def __init__(self, mode, lpf_alpha=0.8):
        self.mode = mode; self.lpf_alpha = lpf_alpha
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    def reset(self, env):
        self._wfilt = env._w.copy()
    def act(self, env, obs):
        if self.mode == 'ff_lpf':
            self._wfilt = self.lpf_alpha*self._wfilt + (1-self.lpf_alpha)*env._w
            env._w = self._wfilt.copy()
        cur = extract_goals(obs)
        if self.mode == 'prior':
            return normalized_prior_action(self.pr, env.u.sim, cur)
        sites, vs = _site_vels(env)
        lg = cur.copy(); lg[0] = sites[0] + LEAD*vs[0]; lg[1] = sites[1] + LEAD*vs[1]
        return normalized_prior_action(self.pr, env.u.sim, lg)

class _RLCtrl:
    def __init__(self, ckpt):
        self.pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
        ck = torch.load(os.path.join(_WT, ckpt), map_location='cpu')
        self.actors = [ArmActor(31, 6) for _ in range(4)]
        for i in range(4): self.actors[i].load_state_dict(ck['actors'][i])
    def reset(self, env): pass
    def act(self, env, obs):
        cur = extract_goals(obs); pa = normalized_prior_action(self.pr, env.u.sim, cur)
        delta = np.zeros(24)
        if max_tip_distance(obs) <= TWO_STAGE:
            ol = split_obs(obs)
            for i in (0, 1):
                with torch.no_grad():
                    a, _, _ = self.actors[i].get_action(
                        torch.as_tensor(ol[i], dtype=torch.float32), deterministic=True)
                delta[i*6:i*6+6] = a.numpy()
        return pa + RL_SCALE*delta

def make_controller(name):
    if name in ('prior', 'ff', 'ff_lpf'): return _PriorCtrl(name)
    if name in PPO_CKPTS: return _RLCtrl(PPO_CKPTS[name])
    if name == 'bc':
        from bc_method import BCCtrl; return BCCtrl()
    if name == 'sac':
        from sac_method import SACCtrl; return SACCtrl()
    raise KeyError(name)
