#!/usr/bin/env python3
"""
RL-necessity probe #2: mass/inertia uncertainty (dual-model).
The TRUE GJM uses the system mass matrix H. If the assumed inertia is wrong, the
base-reaction compensation is wrong. We perturb the PLANT body mass+inertia, and
run the GJM two ways:
  matched  -> GJM reads the (perturbed) true mass  [oracle: you know the mass]
  nominal  -> GJM reads UNPERTURBED nominal mass    [you don't know the mass]
The gap = cost of not knowing inertia = the adaptive/RL opportunity.
(Projection mode is mass-blind by construction; included for reference.)
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [_WT, os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), os.path.join(_WT,'utils')]:
    if p not in sys.path: sys.path.insert(0,p)
import gym, SpaceRobotEnv, mujoco_py
from quad_arm_gjm_prior import QuadArmGJMPrior
import ppo_quad as P
POS,ORI=2.0942,3.14; PT,OT,HW=0.10,0.20,5
TIP=["tip_frame","tip_frame1","tip_frame2","tip_frame3"]
XML=os.path.join(_WT,'SpaceRobotEnv','assets','spacerobot','spacerobot_quadarm.xml')

def prior_action(pr,sim,goals):
    raw=pr.compute_prior_action_per_agent(sim,goals,grasp_state=None); out=np.zeros(24); th=np.sqrt(POS**2+ORI**2)
    for a in range(4):
        pp=raw[a*6:a*6+3]; op=raw[a*6+3:a*6+6]; c=np.concatenate([pp,op]); n=np.linalg.norm(c)+1e-6
        s=(th/n) if n>th else 1.0; out[a*6:a*6+3]=pp*s; out[a*6+3:a*6+6]=op*s
    return out

def episode(env, nom_sim, seed, level, mode, use_nominal):
    """level: mass/inertia perturbation fraction. mode: gjm mode.
       use_nominal: if True, GJM computed on nom_sim (unperturbed); else on plant."""
    np.random.seed(seed); env.seed(seed); env.reset()
    # perturb PLANT mass+inertia (per-body uniform within +-level)
    rng=np.random.RandomState(seed+13)
    fm=1.0+rng.uniform(-level,level,size=env.sim.model.body_mass.shape)
    fi=1.0+rng.uniform(-level,level,size=(env.sim.model.body_inertia.shape[0],))
    env.sim.model.body_mass[:]=env._nom_mass*fm
    env.sim.model.body_inertia[:]=env._nom_inertia*fi[:,None]
    env.sim.forward()
    o=env._get_obs()['observation']; pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode=mode)
    consec=0;mx=0; last={}
    for step in range(300):
        g=P.extract_goals(o)
        if use_nominal:  # GJM sees nominal mass: sync qpos/qvel into nominal sim
            nom_sim.data.qpos[:]=env.sim.data.qpos; nom_sim.data.qvel[:]=env.sim.data.qvel; nom_sim.forward()
            act=prior_action(pr,nom_sim,g)
        else:            # GJM sees true (perturbed) plant mass
            act=prior_action(pr,env.sim,g)
        a=np.clip(act,env.action_space.low,env.action_space.high)
        o2,_,done,info=P.parse_step_result(env.step(a)); o=o2['observation'] if isinstance(o2,dict) else o2
        rd=info.get('reward_dict',{})
        if rd: last=rd
        d=[float(last.get(f'd{i}',9)) for i in range(4)]; e=[float(env._compute_orientation_error(i)) for i in range(4)]
        ok=all(d[i]<PT for i in range(4)) and all(e[i]<OT for i in range(4))
        consec=consec+1 if ok else 0; mx=max(mx,consec)
    return mx>=HW

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=6); a=ap.parse_args()
    env=gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True).unwrapped
    env.reset(); env._nom_mass=env.sim.model.body_mass.copy(); env._nom_inertia=env.sim.model.body_inertia.copy()
    nom_sim=mujoco_py.MjSim(mujoco_py.load_model_from_path(XML))  # always nominal mass
    print("== True-GJM under mass/inertia uncertainty (4-arm docking-hold) ==")
    print(f"{'pert±%':>8s}{'GJM matched':>14s}{'GJM nominal':>14s}{'projection':>13s}")
    for lvl in [0.0,0.10,0.20,0.30,0.50]:
        gm=sum(episode(env,nom_sim,3000+s,lvl,'momentum',False) for s in range(a.seeds))   # knows true mass
        gn=sum(episode(env,nom_sim,3000+s,lvl,'momentum',True ) for s in range(a.seeds))    # wrong (nominal) mass
        pj=sum(episode(env,nom_sim,3000+s,lvl,'projection',False) for s in range(a.seeds))  # mass-blind
        print(f"{lvl*100:>7.0f}%{gm:>10d}/{a.seeds:<3d}{gn:>10d}/{a.seeds:<3d}{pj:>9d}/{a.seeds:<3d}")
    env.close()
if __name__=='__main__': main()
