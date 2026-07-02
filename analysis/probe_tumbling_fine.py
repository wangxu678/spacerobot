#!/usr/bin/env python3
"""Fine target-tumbling sweep with graded metrics (true GJM).
Reports per omega: hold success, mean fraction-of-steps all-4-in-tolerance,
and mean closest approach (best d over episode). Shows graceful degradation."""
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
POS,ORI=2.0942,3.14; PT,OT,HW=0.10,0.20,5
TIP=["tip_frame","tip_frame1","tip_frame2","tip_frame3"]
WRIST=["wrist_3_link","wrist_3_link1","wrist_3_link2","wrist_3_link3"]; TOOLAX=[1,1,2,2]
def prior_action(pr,sim,goals):
    raw=pr.compute_prior_action_per_agent(sim,goals,grasp_state=None); out=np.zeros(24); th=np.sqrt(POS**2+ORI**2)
    for a in range(4):
        pp=raw[a*6:a*6+3]; op=raw[a*6+3:a*6+6]; c=np.concatenate([pp,op]); n=np.linalg.norm(c)+1e-6
        s=(th/n) if n>th else 1.0; out[a*6:a*6+3]=pp*s; out[a*6+3:a*6+6]=op*s
    return out
def ori_err(sim,a,goal):
    tip=sim.data.get_body_xpos(TIP[a]); wm=sim.data.get_body_xmat(WRIST[a]).reshape(3,3)
    ta=wm[:,TOOLAX[a]]; dvec=goal-tip; n=np.linalg.norm(dvec)
    return 0.0 if n<1e-6 else 1.0-abs(float(np.clip(np.dot(ta,dvec/n),-1,1)))
def episode(env,seed,omega,axis=np.array([0,0,1.])):
    np.random.seed(seed); env.seed(seed); env.reset(); sim=env.sim
    o=env._get_obs()['observation']; g0=P.extract_goals(o)
    pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
    gl=[Rt.T@(g0[a]-pt) for a in range(4)]
    tj=sim.model.joint_name2id("targetsat:joint"); adr=sim.model.jnt_dofadr[tj]
    sim.data.qvel[adr+3:adr+6]=omega*axis; sim.forward()
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum'); consec=0;mx=0;intol=0;bestd=9.9
    for step in range(300):
        pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
        goals=np.array([pt+Rt@gl[a] for a in range(4)])
        a=np.clip(prior_action(pr,sim,goals),env.action_space.low,env.action_space.high)
        P.parse_step_result(env.step(a))
        d=[np.linalg.norm(sim.data.get_body_xpos(TIP[i])-goals[i]) for i in range(4)]
        e=[ori_err(sim,i,goals[i]) for i in range(4)]
        ok=all(d[i]<PT for i in range(4)) and all(e[i]<OT for i in range(4))
        intol+=int(ok); bestd=min(bestd,float(np.mean(d)))
        consec=consec+1 if ok else 0; mx=max(mx,consec)
    return mx>=HW, intol/300.0, bestd
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=6); a=ap.parse_args()
    env=gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True).unwrapped
    print("== True-GJM degradation vs target tumbling rate (z-axis) ==")
    print(f"{'omega(rad/s)':>13s}{'deg/s':>8s}{'hold':>8s}{'%in-tol':>9s}{'closest_d(m)':>14s}")
    for om in [0.0,0.02,0.05,0.08,0.10,0.15,0.20,0.30]:
        R=[episode(env,3000+s,om) for s in range(a.seeds)]
        h=sum(r[0] for r in R); ft=np.mean([r[1] for r in R]); bd=np.mean([r[2] for r in R])
        print(f"{om:>13.2f}{np.degrees(om):>8.1f}{h:>5d}/{a.seeds:<2d}{ft*100:>8.1f}%{bd:>14.3f}")
    env.close()
if __name__=='__main__': main()
