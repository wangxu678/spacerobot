#!/usr/bin/env python3
"""Supplementary experiments (eval-only) to match Cao/Wei:
  A) base-disturbance comparison: prior vs RL during capture (Wei's signature claim)
  B) multi-axis tumbling generalization: RL policy (trained z-axis) at tilted axes
Reports capture rate + base attitude disturbance(deg) + base drift(mm)."""
import os, sys, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'), os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), _WT]:
    sys.path.insert(0,p)
import gym, torch, SpaceRobotEnv
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action
from tumbling_capture_wrapper import TumblingCaptureWrapper
RL_SCALE=0.4; MAXLEN=150; EPS=8
env=TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True), omega_range=(0.1,0.1), w_manip=0.0)
pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
CK=os.path.join(_WT,'runs/ppo_quad/ppo_final_epoch30.pt'); ck=torch.load(CK,map_location='cpu')
actors=[ArmActor(31,6) for _ in range(4)]
for i in range(4): actors[i].load_state_dict(ck['actors'][i])
def rollout(mode, om, axis=(0,0,1.)):
    cap=0; atts=[]; drifts=[]
    for k in range(EPS):
        np.random.seed(9000+k); env.u.seed(9000+k); env.omega_range=(om,om); env.axis=np.array(axis,float)/np.linalg.norm(axis)
        od=env.reset(omega=om); obs=od['observation']; ep=False; ma=0; md=0
        for _ in range(MAXLEN):
            pa=normalized_prior_action(pr, env.u.sim, extract_goals(obs))
            if mode=='prior': action=pa
            else:
                ol=split_obs(obs); delta=np.zeros(24)
                for i in (0,1):
                    with torch.no_grad(): a,_,_=actors[i].get_action(torch.as_tensor(ol[i],dtype=torch.float32),deterministic=True); delta[i*6:i*6+6]=a.numpy()
                action=pa+RL_SCALE*delta
            action=np.clip(action, env.action_space.low, env.action_space.high)
            od2,r,done,info=env.step(action); obs=od2['observation'] if isinstance(od2,dict) else od2
            ma=max(ma,info['base_att_deg']); md=max(md,info['base_drift_m'])
            if info['clean']: ep=True
        cap+=int(ep); atts.append(ma); drifts.append(md)
    return cap, np.mean(atts), np.mean(drifts)*1000
print("="*70); print("A) 降基座扰动对比 (prior vs RL), z轴翻滚, 峰值基座姿态/漂移"); print("="*70)
print(f"{'omega':>7s}{'deg/s':>7s}{'mode':>8s}{'capture':>10s}{'base_att°':>11s}{'drift_mm':>10s}")
for om in [0.14,0.16]:
    for mode in ['prior','rl']:
        c,a,d=rollout(mode,om); print(f"{om:>7.2f}{np.degrees(om):>7.1f}{mode:>8s}{c:>7d}/{EPS:<2d}{a:>11.2f}{d:>10.1f}")
print("\n"+"="*70); print("B) 多轴翻滚泛化 (RL 在 z 轴训练, 测斜轴), omega=0.16(9.2°/s)"); print("="*70)
print(f"{'axis':>14s}{'capture':>10s}")
for name,ax in [('z [0,0,1]',(0,0,1.)),('tilt [1,0,1]',(1,0,1.)),('tilt [0,1,1]',(0,1,1.)),('diag [1,1,1]',(1,1,1.))]:
    c,a,d=rollout('rl',0.16,ax); print(f"{name:>14s}{c:>7d}/{EPS:<2d}")
