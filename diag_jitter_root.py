#!/usr/bin/env python3
"""diag_jitter_root.py — is approach-phase dAction~5.5 a genuine high-freq oscillation
(sign-flipping joint velocity cmd => ill-conditioned pseudo-inverse) or just a large-but-
smooth command (gain too high)? Logs for seed7000 approach steps: action norm, dAction,
GJM condition number, and raw arm0 6-joint action over 8 consecutive steps to SEE it."""
import os, sys, numpy as np
os.environ.setdefault('MUJOCO_GL','egl')
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, torch, SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action, max_tip_distance
from tumbling_capture_wrapper import TumblingCaptureWrapper

def main():
    try: base=gym.make('SpaceRobotQuadArm-v0',disable_env_checker=True)
    except TypeError: base=gym.make('SpaceRobotQuadArm-v0')
    env=TumblingCaptureWrapper(base,omega_range=(0.1,0.1),w_manip=0.0)
    sim=env.u.sim; m=sim.model; bid=m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
    m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
    ck=torch.load(os.path.join(_WT,'runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt'),map_location='cpu')
    actors=[ArmActor(31,6) for _ in range(4)]
    for i in range(4): actors[i].load_state_dict(ck['actors'][i])
    print("action_space:", env.action_space.low[:3], "..", env.action_space.high[:3])
    np.random.seed(7000); env.u.seed(7000)
    env.omega_range=(np.radians(8.0),np.radians(8.0)); env.reset()
    obs=env.u._get_obs()['observation']; prev=None
    print("\n t | ||a[:12]|| dAction | GJMcond0 GJMcond1 | arm0 raw action (6 joints)")
    for t in range(150):
        env._w=env._w_true.copy(); cur=extract_goals(obs)
        pa=normalized_prior_action(pr,sim,cur)
        action=np.clip(pa,env.action_space.low,env.action_space.high)  # pure prior (approach)
        gate=max_tip_distance(obs)<=0.15
        an=float(np.linalg.norm(action[:12])); da=0.0 if prev is None else float(np.linalg.norm(action[:12]-prev[:12]))
        try:
            c0=pr.compute_gjm_condition(sim,0); c1=pr.compute_gjm_condition(sim,1)
        except Exception: c0=c1=-1
        if 20<=t<28:  # print 8 consecutive approach steps to SEE oscillation
            print(f"{t:3d}| {an:7.2f} {da:7.2f} | {c0:7.0f} {c1:7.0f} | "
                  + " ".join(f"{x:+5.2f}" for x in action[0:6]))
        # step with full policy (gate applies RL in fine phase) to keep trajectory realistic
        delta=np.zeros(24)
        if gate:
            ol=split_obs(obs)
            for i in (0,1):
                with torch.no_grad():
                    a,_,_=actors[i].get_action(torch.as_tensor(ol[i],dtype=torch.float32),deterministic=True)
                delta[i*6:i*6+6]=a.numpy()
        act=np.clip(pa+0.4*delta,env.action_space.low,env.action_space.high)
        prev=act.copy()
        od2,_,_,info=env.step(act); obs=od2['observation'] if isinstance(od2,dict) else od2
    # summary: is arm0 joint action sign-flipping between consecutive approach steps?
    print("\n(look above: if the 6 numbers FLIP SIGN every row => high-freq jitter/ill-cond;")
    print(" if they stay same sign but large => just large smooth command)")

if __name__=='__main__': main()
