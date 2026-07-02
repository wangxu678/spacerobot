#!/usr/bin/env python3
"""
RL-necessity probe #1: target tumbling.
Give targetsat an initial angular velocity; anchor each arm's grasp goal in the
TARGET body frame so it co-rotates. At omega=0 this reduces to the established
docking-hold task (true GJM 12/12). As omega grows, the grasp points sweep and
the static-IK GJM must chase a moving target. Reports hold success vs omega.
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
POS,ORI=2.0942,3.14; PT,OT,HW=0.10,0.20,5
TIP=["tip_frame","tip_frame1","tip_frame2","tip_frame3"]
WRIST=["wrist_3_link","wrist_3_link1","wrist_3_link2","wrist_3_link3"]; TOOLAX=[1,1,2,2]

def prior_action(pr,sim,goals):
    raw=pr.compute_prior_action_per_agent(sim,goals,grasp_state=None); out=np.zeros(24); th=np.sqrt(POS**2+ORI**2)
    for a in range(4):
        pp=raw[a*6:a*6+3]; op=raw[a*6+3:a*6+6]; c=np.concatenate([pp,op]); n=np.linalg.norm(c)+1e-6
        s=(th/n) if n>th else 1.0; out[a*6:a*6+3]=pp*s; out[a*6+3:a*6+6]=op*s
    return out
def ori_err(sim,a,goal):  # env-style: wrist tool axis vs dir-to-goal
    tip=sim.data.get_body_xpos(TIP[a]); wm=sim.data.get_body_xmat(WRIST[a]).reshape(3,3)
    ta=wm[:,TOOLAX[a]]; dvec=goal-tip; n=np.linalg.norm(dvec)
    return 0.0 if n<1e-6 else 1.0-abs(float(np.clip(np.dot(ta,dvec/n),-1,1)))

def episode(env, mode, seed, omega, axis=np.array([0,0,1.])):
    np.random.seed(seed); env.seed(seed); env.reset()
    sim=env.sim
    # anchor goals (established tip0+offset) in TARGET frame
    o=env._get_obs()['observation']; g0=P.extract_goals(o)  # (4,3) world
    pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
    goals_local=[Rt.T@(g0[a]-pt) for a in range(4)]
    # set target tumbling: angular velocity (qvel dofs 33:36)
    tj=sim.model.joint_name2id("targetsat:joint"); adr=sim.model.jnt_dofadr[tj]
    sim.data.qvel[adr+3:adr+6]=omega*axis; sim.forward()
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode=mode); consec=0;mx=0
    for step in range(300):
        pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
        goals=np.array([pt+Rt@goals_local[a] for a in range(4)])  # co-rotating grasp points
        a=np.clip(prior_action(pr,sim,goals),env.action_space.low,env.action_space.high)
        P.parse_step_result(env.step(a))
        d=[np.linalg.norm(sim.data.get_body_xpos(TIP[i])-goals[i]) for i in range(4)]
        e=[ori_err(sim,i,goals[i]) for i in range(4)]
        ok=all(d[i]<PT for i in range(4)) and all(e[i]<OT for i in range(4))
        consec=consec+1 if ok else 0; mx=max(mx,consec)
    return mx>=HW

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=6); a=ap.parse_args()
    env=gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True).unwrapped
    print("== Target tumbling: hold success vs initial angular velocity (z-axis) ==")
    print(f"{'omega(rad/s)':>13s}{'true-GJM':>12s}{'projection':>13s}")
    for om in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
        line=f"{om:>13.2f}"
        for mode in ['momentum','projection']:
            h=sum(episode(env,mode,3000+s,om) for s in range(a.seeds)); line+=f"{h:>8d}/{a.seeds:<4d}"
        print(line)
    env.close()
if __name__=='__main__': main()
