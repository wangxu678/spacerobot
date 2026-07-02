#!/usr/bin/env python3
"""
True-GJM effectiveness on the established 4-arm docking-hold task, plus an
RL-opportunity probe: initial base motion (non-zero system momentum) breaks the
GJM's zero-momentum assumption, exposing where a learned policy could help.

Reports, for gjm_mode in {momentum(true GJM), projection(legacy)}:
  - nominal: hold success, steps-to-first-all-OK, terminal d/e, base attitude
    disturbance (deg) and base drift (mm).
  - base-velocity sweep: hold success vs increasing initial base linear speed.
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [_WT, os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), os.path.join(_WT,'utils')]:
    if p not in sys.path: sys.path.insert(0,p)
import gym, SpaceRobotEnv
from quad_arm_gjm_prior import QuadArmGJMPrior
import ppo_quad as P
POS,ORI=2.0942,3.14
PT,OT,HW=0.10,0.20,5

def prior_action(pr,sim,goals):
    raw=pr.compute_prior_action_per_agent(sim,goals,grasp_state=None); out=np.zeros(24); th=np.sqrt(POS**2+ORI**2)
    for a in range(4):
        pp=raw[a*6:a*6+3]; op=raw[a*6+3:a*6+6]; c=np.concatenate([pp,op]); n=np.linalg.norm(c)+1e-6
        s=(th/n) if n>th else 1.0; out[a*6:a*6+3]=pp*s; out[a*6+3:a*6+6]=op*s
    return out

def quat_angle(q1,q2):
    d=abs(float(np.clip(np.dot(q1/np.linalg.norm(q1), q2/np.linalg.norm(q2)),-1,1)))
    return np.degrees(2*np.arccos(d))

def episode(env,mode,seed,base_vel=0.0):
    np.random.seed(seed); env.seed(seed); env.reset()
    if base_vel>0:  # break zero-momentum assumption: random initial base linear velocity
        rng=np.random.RandomState(seed+777); v=rng.normal(0,base_vel,3)
        env.sim.data.qvel[0:3]=v; env.sim.forward()
    b_att0=env.initial_base_att.copy(); b_pos0=env.initial_base_pos.copy()
    o=env._get_obs()['observation']; pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode=mode); last={}
    consec=0; mx=0; first_ok=-1
    for step in range(300):
        g=P.extract_goals(o); a=np.clip(prior_action(pr,env.sim,g),env.action_space.low,env.action_space.high)
        o2,_,done,info=P.parse_step_result(env.step(a)); o=o2['observation'] if isinstance(o2,dict) else o2
        rd=info.get('reward_dict',{})
        if rd: last=rd
        d=[float(last.get(f'd{i}',9)) for i in range(4)]; e=[float(env._compute_orientation_error(i)) for i in range(4)]
        ok=all(d[i]<PT for i in range(4)) and all(e[i]<OT for i in range(4))
        if ok and first_ok<0: first_ok=step
        consec=consec+1 if ok else 0; mx=max(mx,consec)
        if done: break
    d=[float(last.get(f'd{i}',9)) for i in range(4)]; e=[float(env._compute_orientation_error(i)) for i in range(4)]
    b_att=env.sim.data.get_body_xquat("chasersat").copy(); b_pos=env.sim.data.get_body_xpos("chasersat").copy()
    return dict(hold=mx>=HW, first_ok=first_ok, dmean=np.mean(d), emean=np.mean(e),
               base_att_deg=quat_angle(b_att,b_att0), base_drift_mm=np.linalg.norm(b_pos-b_pos0)*1000)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--nom-seeds',type=int,default=12); ap.add_argument('--pert-seeds',type=int,default=6)
    args=ap.parse_args()
    env=gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True).unwrapped
    print("="*70); print("PART A — NOMINAL effectiveness (true GJM vs legacy projection)"); print("="*70)
    print(f"{'mode':12s}{'hold':>8s}{'steps2ok':>10s}{'d_mean':>9s}{'e_mean':>9s}{'base_att°':>11s}{'drift_mm':>10s}")
    for mode in ['momentum','projection']:
        R=[episode(env,mode,3000+s) for s in range(args.nom_seeds)]
        h=sum(r['hold'] for r in R); fo=[r['first_ok'] for r in R if r['first_ok']>=0]
        print(f"{mode:12s}{h:>4d}/{args.nom_seeds:<3d}{np.mean(fo) if fo else -1:>10.1f}"
              f"{np.mean([r['dmean'] for r in R]):>9.3f}{np.mean([r['emean'] for r in R]):>9.3f}"
              f"{np.mean([r['base_att_deg'] for r in R]):>11.2f}{np.mean([r['base_drift_mm'] for r in R]):>10.1f}")
    print("\n"+"="*70); print("PART B — RL-opportunity probe: initial base velocity (non-zero momentum)"); print("="*70)
    print(f"{'base_vel(m/s)':>14s}{'momentum hold':>16s}{'projection hold':>18s}")
    for bv in [0.0, 0.01, 0.02, 0.05, 0.10]:
        line=f"{bv:>14.2f}"
        for mode in ['momentum','projection']:
            h=sum(episode(env,mode,4000+s,base_vel=bv)['hold'] for s in range(args.pert_seeds))
            line+=f"{h:>10d}/{args.pert_seeds:<6d}"
        print(line)
    env.close()

if __name__=='__main__':
    main()
