#!/usr/bin/env python3
"""diag_standoff_sweep.py — find the feasible standoff: how far can the grasp point be
pushed out before the two arms can no longer synchronize? For each standoff, run PURE
feedforward (lead) and report the two-arm SYNCHRONIZED floor min_t max(d0,d1) and the
instantaneous both-arm capture rate at 3cm / 5cm. No training. ~20 min total."""
import os, sys, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_SITES

def site_vels(env):
    tc=env.u.sim.data.get_body_xpos("targetsat").copy()
    sites=[env._grasp_point(env.u.sim.data.get_site_xpos(s).copy(),tc) for s in SIDE_SITES]
    return sites,[np.cross(env._w,s-tc) for s in sites]

try: base=gym.make('SpaceRobotQuadArm-v0',disable_env_checker=True)
except TypeError: base=gym.make('SpaceRobotQuadArm-v0')
env=TumblingCaptureWrapper(base,omega_range=(0.1,0.1),w_manip=0.0)
m=env.u.sim.model; bid=m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
omega=np.radians(8.0); lead=2.5; eps=15; mel=150
STANDOFFS=[0.0,0.02,0.03,0.05,0.08]
print("=== standoff sweep: pure ff+lead, 8deg/s, base250, eps15 ===")
print("standoff | surface_gap | sync_floor max(d0,d1) P50 | cap@5cm | cap@3cm | cap@2cm")
for so in STANDOFFS:
    env.grasp_standoff=so
    # dock at 0.31 from centroid, box face at 0.30 => grasp at 0.31+so, gap to surface:
    gap = (0.31+so) - 0.30
    floors=[]; c5=c3=c2=0
    for k in range(eps):
        np.random.seed(7000+k); env.u.seed(7000+k)
        env.omega_range=(omega,omega); env.reset()
        obs=env.u._get_obs()['observation']; sb=9.9; hit5=hit3=hit2=False
        for _ in range(mel):
            env._w=env._w_true.copy(); cur=extract_goals(obs)
            sites,vs=site_vels(env); lg=cur.copy()
            lg[0]=sites[0]+lead*vs[0]; lg[1]=sites[1]+lead*vs[1]
            action=np.clip(normalized_prior_action(pr,env.u.sim,lg),env.action_space.low,env.action_space.high)
            od2,_,_,info=env.step(action); obs=od2['observation'] if isinstance(od2,dict) else od2
            d=np.asarray(info['d']); vm=np.asarray(info['vmis']); sync=float(max(d[0],d[1]))
            sb=min(sb,sync); vok=(vm<0.05).all()
            if sync<0.05 and vok: hit5=True
            if sync<0.03 and vok: hit3=True
            if sync<0.02 and vok: hit2=True
        floors.append(sb); c5+=hit5; c3+=hit3; c2+=hit2
    fl=np.percentile(np.array(floors),50)
    print(f"  {so:.2f}   |   {gap*100:4.1f}cm   |      {fl*100:5.1f}cm            | {c5:2d}/{eps} | {c3:2d}/{eps} | {c2:2d}/{eps}", flush=True)
