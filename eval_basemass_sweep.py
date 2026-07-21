#!/usr/bin/env python3
"""Base-mass sweep: as the base gets lighter (arm/system mass ratio rises),
does the TRUE GJM start to beat the PROJECTION prior, and how big does the base
disturbance get? Dual-arm static reach (omega=0) to the dock points, prior-only
(no RL), per base mass. Reports capture + peak base attitude disturbance."""
import os, sys, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'), os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), _WT]:
    sys.path.insert(0,p)
import gym, SpaceRobotEnv
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action
from tumbling_capture_wrapper import TumblingCaptureWrapper
env=TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True), omega_range=(0,0), w_manip=0.0)
m=env.u.sim.model; bid=m.body_name2id('chasersat')
NOM_MASS=float(m.body_mass[bid]); NOM_INERTIA=m.body_inertia[bid].copy()
arms_mass=sum(m.body_mass)-NOM_MASS-m.body_mass[m.body_name2id('targetsat')]  # rough arm+struct mass
def rollout(mode, base_mass):
    m.body_mass[bid]=base_mass; m.body_inertia[bid]=NOM_INERTIA*(base_mass/NOM_MASS)
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode=mode); cap=0; atts=[]
    for k in range(6):
        np.random.seed(5000+k); env.u.seed(5000+k); od=env.reset(omega=0.0); obs=od['observation']; ep=False; ma=0
        for _ in range(200):
            a=normalized_prior_action(pr, env.u.sim, extract_goals(obs))
            od2,r,done,info=env.step(a); obs=od2['observation'] if isinstance(od2,dict) else od2
            ma=max(ma,info['base_att_deg'])
            if info['clean']: ep=True
        cap+=int(ep); atts.append(ma)
    return cap, np.mean(atts)
print(f"臂+结构总质量≈{arms_mass:.0f}kg")
print(f"{'base质量':>9s}{'臂/系统比':>10s}{'真GJM 抓':>11s}{'真GJM 基座°':>13s}{'投影 抓':>10s}{'投影 基座°':>12s}")
for bm in [400,200,100,50,25,12]:
    ratio=arms_mass/(arms_mass+bm)
    cT,aT=rollout('momentum',bm); cP,aP=rollout('projection',bm)
    print(f"{bm:>7d}kg{ratio*100:>9.0f}%{cT:>8d}/6{aT:>13.2f}{cP:>7d}/6{aP:>12.2f}")
