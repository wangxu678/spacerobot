#!/usr/bin/env python3
"""Feasibility demo: add target-velocity FEEDFORWARD (lead the tumbling grasp
point) to the GJM and see if a clean capture window opens. Prior aims at
goal + lead*v_point; success measured against the ACTUAL current grasp point
(d<0.05 AND |v_tip - v_point|<0.05, all 4 arms, held >=1 instant)."""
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
POS,ORI=2.0942,3.14; TIP=["tip_frame","tip_frame1","tip_frame2","tip_frame3"]
D_TOL,V_TOL=0.05,0.05
def prior_action(pr,sim,goals):
    raw=pr.compute_prior_action_per_agent(sim,goals,grasp_state=None); out=np.zeros(24); th=np.sqrt(POS**2+ORI**2)
    for a in range(4):
        pp=raw[a*6:a*6+3]; op=raw[a*6+3:a*6+6]; c=np.concatenate([pp,op]); n=np.linalg.norm(c)+1e-6
        s=(th/n) if n>th else 1.0; out[a*6:a*6+3]=pp*s; out[a*6+3:a*6+6]=op*s
    return out
def episode(env,seed,omega,lead,axis=np.array([0,0,1.])):
    np.random.seed(seed); env.seed(seed); env.reset(); sim=env.sim
    o=env._get_obs()['observation']; g0=P.extract_goals(o)
    pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
    gl=[Rt.T@(g0[a]-pt) for a in range(4)]
    tj=sim.model.joint_name2id("targetsat:joint"); adr=sim.model.jnt_dofadr[tj]
    sim.data.qvel[adr+3:adr+6]=omega*axis; sim.forward()
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum'); w=omega*axis
    clean=False; best_d=9.9
    for step in range(300):
        pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
        goals=np.array([pt+Rt@gl[a] for a in range(4)])             # actual grasp points
        vpoint=np.array([np.cross(w,goals[a]-pt) for a in range(4)]) # their velocities
        goals_ff=goals+lead*vpoint                                   # feedforward: lead the target
        a=np.clip(prior_action(pr,sim,goals_ff),env.action_space.low,env.action_space.high)
        P.parse_step_result(env.step(a))
        d=np.array([np.linalg.norm(sim.data.get_body_xpos(TIP[i])-goals[i]) for i in range(4)])
        vmis=np.array([np.linalg.norm(sim.data.get_body_xvelp(TIP[i])-vpoint[i]) for i in range(4)])
        best_d=min(best_d,d.mean())
        if (d<D_TOL).all() and (vmis<V_TOL).all(): clean=True
    return clean, best_d
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=5); a=ap.parse_args()
    env=gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True).unwrapped
    print("== Feedforward feasibility: clean capture window with target-velocity lead ==")
    print(f"{'omega':>7s}{'deg/s':>7s}{'lead=0':>16s}{'lead=2.5':>16s}{'lead=4.0':>16s}")
    for om in [0.05,0.10,0.20]:
        row=f"{om:>7.2f}{np.degrees(om):>7.1f}"
        for lead in [0.0,2.5,4.0]:
            R=[episode(env,3000+s,om,lead) for s in range(a.seeds)]
            cw=sum(r[0] for r in R); bd=np.mean([r[1] for r in R])
            row+=f"   {cw}/{a.seeds} (d̄{bd:.3f})"
        print(row)
    env.close()
if __name__=='__main__': main()
