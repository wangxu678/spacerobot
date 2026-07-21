#!/usr/bin/env python3
"""diag_lead_reach.py — does the lead-feedforward bring the EE to the OFFSET grasp point?
Reports, at zero noise, spin=8deg/s, the per-arm tip-to-grasp distance distribution for
mode=ff(lead) vs mode=prior(no lead). Answers: is the deadlock because lead can't reach
the 0.15 gate, or because it reaches but can't hit 2cm?"""
import os, sys, argparse
import numpy as np
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'), os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), _WT]:
    sys.path.insert(0, p)
import gym
import SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_TIPS

def site_vels(env):
    tc = env.u.sim.data.get_body_xpos("targetsat").copy()
    from tumbling_capture_wrapper import SIDE_SITES
    sites = [env._grasp_point(env.u.sim.data.get_site_xpos(s).copy(), tc) for s in SIDE_SITES]
    return sites, [np.cross(env._w, s - tc) for s in sites]

def run(mode, lead=2.0, eps=20, mel=150, speed=8.0, standoff=None):
    try:
        base = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
    except TypeError:
        base = gym.make('SpaceRobotQuadArm-v0')
    env = TumblingCaptureWrapper(base, omega_range=(0.1,0.1), w_manip=0.0)
    if standoff is not None: env.grasp_standoff = float(standoff)
    m = env.u.sim.model; bid = m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
    m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    omega=np.radians(speed); mind=[]
    for k in range(eps):
        rng=np.random.RandomState(7000+k); np.random.seed(7000+k); env.u.seed(7000+k)
        env.omega_range=(omega,omega); env.reset()
        obs=env.u._get_obs()['observation']; ep_min=np.array([9.9,9.9])
        for _ in range(mel):
            env._w=env._w_true.copy(); cur=extract_goals(obs)
            if mode=='prior':
                action=normalized_prior_action(pr,env.u.sim,cur)
            else:
                sites,vs=site_vels(env); lg=cur.copy()
                lg[0]=sites[0]+lead*vs[0]; lg[1]=sites[1]+lead*vs[1]
                action=normalized_prior_action(pr,env.u.sim,lg)
            action=np.clip(action,env.action_space.low,env.action_space.high)
            od2,_,_,info=env.step(action)
            obs=od2['observation'] if isinstance(od2,dict) else od2
            d=np.asarray(info['d']); ep_min=np.minimum(ep_min,d)
        mind.append(ep_min)
    mind=np.array(mind)  # (eps,2): per-episode closest approach per arm
    print(f"  mode={mode} standoff={env.grasp_standoff:.2f}: per-arm CLOSEST tip-to-grasp dist (m) over {eps} eps")
    for a in (0,1):
        x=mind[:,a]
        print(f"    arm{a}: min={x.min():.3f} P50={np.percentile(x,50):.3f} P95={np.percentile(x,95):.3f} "
              f"| reach<=0.15gate: {int((x<=0.15).sum())}/{eps}  reach<=0.02: {int((x<=0.02).sum())}/{eps}")

def run_hold(mode, lead=2.0, eps=20, mel=150, speed=8.0, standoff=None, hold_k=5):
    """Report SUSTAINED capture: per-episode max consecutive clean streak + hold_k success.
    Answers: does lead only fly THROUGH the point, or can it HOLD for K steps?"""
    try:
        base = gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True)
    except TypeError:
        base = gym.make('SpaceRobotQuadArm-v0')
    env = TumblingCaptureWrapper(base, omega_range=(0.1,0.1), w_manip=0.0)
    if standoff is not None: env.grasp_standoff = float(standoff)
    m = env.u.sim.model; bid = m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
    m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
    pr = QuadArmGJMPrior(gain=2.0, damping=1e-3, gjm_mode='momentum')
    omega=np.radians(speed); streaks=[]; caps=0
    for k in range(eps):
        rng=np.random.RandomState(7000+k); np.random.seed(7000+k); env.u.seed(7000+k)
        env.omega_range=(omega,omega); env.reset()
        obs=env.u._get_obs()['observation']; run_len=0; best=0; ok=False
        for _ in range(mel):
            env._w=env._w_true.copy(); cur=extract_goals(obs)
            if mode=='prior':
                action=normalized_prior_action(pr,env.u.sim,cur)
            else:
                sites,vs=site_vels(env); lg=cur.copy()
                lg[0]=sites[0]+lead*vs[0]; lg[1]=sites[1]+lead*vs[1]
                action=normalized_prior_action(pr,env.u.sim,lg)
            action=np.clip(action,env.action_space.low,env.action_space.high)
            od2,_,_,info=env.step(action)
            obs=od2['observation'] if isinstance(od2,dict) else od2
            run_len = run_len+1 if info['clean'] else 0
            best=max(best,run_len)
            if run_len>=hold_k: ok=True
        streaks.append(best); caps+=int(ok)
    streaks=np.array(streaks)
    print(f"  mode={mode} standoff={env.grasp_standoff:.2f} hold_k={hold_k}: "
          f"sustained success {caps}/{eps} = {100*caps/eps:.0f}%")
    print(f"    max consecutive clean-streak per ep: min={streaks.min()} P50={int(np.percentile(streaks,50))} "
          f"P95={int(np.percentile(streaks,95))} max={streaks.max()}  (need >={hold_k})")


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--eps',type=int,default=20)
    ap.add_argument('--standoff',type=float,default=None); ap.add_argument('--lead',type=float,default=2.0)
    ap.add_argument('--mode',default='reach',choices=['reach','hold'])
    a=ap.parse_args()
    if a.mode=='hold':
        print("=== lead-HOLD diagnostic (zero noise, 8deg/s, base250, hold_k=5) ===")
        run_hold('ff', lead=a.lead, eps=a.eps, standoff=a.standoff)
        run_hold('prior', eps=a.eps, standoff=a.standoff)
    else:
        print("=== lead-reach diagnostic (zero noise, 8deg/s, base250) ===")
        run('ff', lead=a.lead, eps=a.eps, standoff=a.standoff)
        run('prior', eps=a.eps, standoff=a.standoff)
