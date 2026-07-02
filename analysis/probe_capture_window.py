#!/usr/bin/env python3
"""
Capture-window probe: on a tumbling target, quantify the gap between what the
GJM achieves (position) and what a clean grasp needs (position AND velocity match).
For each tumbling rate, at the instant of closest position approach, report the
end-effector vs grasp-point velocity mismatch. A clean grasp window requires
BOTH d < d_tol AND |v_tip - v_point| < v_tol simultaneously.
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
TIP=["tip_frame","tip_frame1","tip_frame2","tip_frame3"]
D_TOL, V_TOL = 0.05, 0.05   # clean grasp: within 5cm AND 5cm/s relative speed

def prior_action(pr,sim,goals):
    raw=pr.compute_prior_action_per_agent(sim,goals,grasp_state=None); out=np.zeros(24); th=np.sqrt(POS**2+ORI**2)
    for a in range(4):
        pp=raw[a*6:a*6+3]; op=raw[a*6+3:a*6+6]; c=np.concatenate([pp,op]); n=np.linalg.norm(c)+1e-6
        s=(th/n) if n>th else 1.0; out[a*6:a*6+3]=pp*s; out[a*6+3:a*6+6]=op*s
    return out

def episode(env, seed, omega, axis=np.array([0,0,1.])):
    np.random.seed(seed); env.seed(seed); env.reset(); sim=env.sim
    o=env._get_obs()['observation']; g0=P.extract_goals(o)
    pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
    gl=[Rt.T@(g0[a]-pt) for a in range(4)]
    tj=sim.model.joint_name2id("targetsat:joint"); adr=sim.model.jnt_dofadr[tj]
    sim.data.qvel[adr+3:adr+6]=omega*axis; sim.forward()
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
    w=omega*axis
    best_cost=1e9; best=None; clean_any=False; vpoint_ref=0.0
    for step in range(300):
        pt=sim.data.get_body_xpos("targetsat").copy(); Rt=sim.data.get_body_xmat("targetsat").reshape(3,3).copy()
        goals=np.array([pt+Rt@gl[a] for a in range(4)])
        a=np.clip(prior_action(pr,sim,goals),env.action_space.low,env.action_space.high)
        P.parse_step_result(env.step(a))
        d=np.array([np.linalg.norm(sim.data.get_body_xpos(TIP[i])-goals[i]) for i in range(4)])
        # velocities: tip body vel vs grasp-point vel (= w x r)
        vmis=[]
        for i in range(4):
            vtip=sim.data.get_body_xvelp(TIP[i]).copy()
            r=goals[i]-pt; vpoint=np.cross(w,r)
            vmis.append(np.linalg.norm(vtip-vpoint))
        vmis=np.array(vmis); vpoint_ref=max(vpoint_ref, np.mean([np.linalg.norm(np.cross(w,goals[i]-pt)) for i in range(4)]))
        cost=d.mean()+vmis.mean()
        if cost<best_cost:
            best_cost=cost; best=(d.mean(), vmis.mean(), d.max(), vmis.max())
        if (d<D_TOL).all() and (vmis<V_TOL).all():
            clean_any=True
    return best, clean_any, vpoint_ref

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=5); a=ap.parse_args()
    env=gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True).unwrapped
    print(f"== Capture-window probe (clean grasp needs d<{D_TOL}m AND |dv|<{V_TOL}m/s, ALL 4 arms) ==")
    print(f"{'omega':>7s}{'deg/s':>7s}{'pt_speed':>10s}{'best d̄(m)':>11s}{'dv̄ @best(m/s)':>15s}{'clean window':>14s}")
    for om in [0.0, 0.05, 0.10, 0.20]:
        R=[episode(env,3000+s,om) for s in range(a.seeds)]
        bd=np.mean([r[0][0] for r in R]); bv=np.mean([r[0][1] for r in R])
        cw=sum(r[1] for r in R); vp=np.mean([r[2] for r in R])
        print(f"{om:>7.2f}{np.degrees(om):>7.1f}{vp:>10.3f}{bd:>11.3f}{bv:>15.3f}{cw:>9d}/{a.seeds:<3d}")
    env.close()
if __name__=='__main__': main()
