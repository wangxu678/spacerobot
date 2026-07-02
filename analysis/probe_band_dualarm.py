#!/usr/bin/env python3
"""Phase 0b: find the prior-failure band for dual-arm tumbling capture.
Target rotates; dock_left/right co-rotate (MuJoCo sites on target body). Dual-arm
true GJM (and +feedforward) track. Report clean-capture-window (instant where both
arms d<0.05 AND relative speed<0.05) and closest approach, vs tumble rate."""
import os, sys, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [_WT, os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), os.path.join(_WT,'utils')]:
    if p not in sys.path: sys.path.insert(0,p)
import gym, SpaceRobotEnv
from quad_arm_gjm_prior import QuadArmGJMPrior
import ppo_quad as P
POS,ORI=2.0942,3.14; DT,VT=0.05,0.05
TIP=["tip_frame","tip_frame1"]
def act(pr,sim,goals):
    raw=pr.compute_prior_action_per_agent(sim,goals,grasp_state=None); out=np.zeros(24); th=np.sqrt(POS**2+ORI**2)
    for a in (0,1):
        pp=raw[a*6:a*6+3]; op=raw[a*6+3:a*6+6]; c=np.concatenate([pp,op]); n=np.linalg.norm(c)+1e-6
        s=(th/n) if n>th else 1.0; out[a*6:a*6+3]=pp*s; out[a*6+3:a*6+6]=op*s
    return out
def episode(env,seed,omega,lead):
    np.random.seed(seed); env.seed(seed); env.reset(); sim=env.sim
    tj=sim.model.joint_name2id("targetsat:joint"); adr=sim.model.jnt_dofadr[tj]
    sim.data.qvel[adr+3:adr+6]=omega*np.array([0,0,1.]); sim.forward()
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum'); w=omega*np.array([0,0,1.]); clean=False; bestd=9.9
    for step in range(300):
        tc=sim.data.get_body_xpos("targetsat").copy()
        sites=[sim.data.get_site_xpos("dock_left").copy(), sim.data.get_site_xpos("dock_right").copy()]
        vsite=[np.cross(w,s-tc) for s in sites]
        goals=np.array([sites[0]+lead*vsite[0], sites[1]+lead*vsite[1], sites[0], sites[1]])
        a=np.clip(act(pr,sim,goals),env.action_space.low,env.action_space.high)
        P.parse_step_result(env.step(a))
        d=[np.linalg.norm(sim.data.get_body_xpos(TIP[i])-sites[i]) for i in (0,1)]
        vmis=[np.linalg.norm(sim.data.get_body_xvelp(TIP[i])-vsite[i]) for i in (0,1)]
        bestd=min(bestd,float(np.mean(d)))
        if all(d[i]<DT for i in (0,1)) and all(vmis[i]<VT for i in (0,1)): clean=True
    return clean,bestd
env=gym.make('SpaceRobotQuadArm-v0', success_mode='docking_hold', disable_env_checker=True).unwrapped
print("== Dual-arm tumbling capture: clean-window & closest-d vs tumble rate ==")
print(f"{'omega':>7s}{'deg/s':>7s}{'GJM clean':>11s}{'GJM cl-d':>10s}{'+FF clean':>11s}{'+FF cl-d':>10s}")
for om in [0.0, 0.03, 0.05, 0.10, 0.20]:
    line=f"{om:>7.2f}{np.degrees(om):>7.1f}"
    for lead in (0.0, 2.5):
        R=[episode(env,3000+s,om,lead) for s in range(4)]
        cw=sum(r[0] for r in R); bd=np.mean([r[1] for r in R]); line+=f"{cw:>7d}/4{bd:>10.3f}"
    print(line)
env.close()
