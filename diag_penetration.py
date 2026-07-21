#!/usr/bin/env python3
"""diag_penetration.py — precise penetration check. For the DR ckpt at standoff=0.02,
on CLEAN success steps only, report each arm tip's signed distance to the target box
surface along the true target-local axes (not an infinity-norm proxy over the whole
trajectory). Positive = tip outside the box (safe). Target box half-size = 0.30 m.
Grasp points sit on +-Y faces, so the relevant clearance is along the local Y axis, but
we also report the full 3-axis worst penetration to be safe."""
import os, sys, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, torch, SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action, max_tip_distance
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_TIPS

HALF=0.30  # target box half-size (m)

def signed_surface_dist(tip, tc, R):
    """signed distance of tip from the box surface, in target-local frame.
    local coord q = R^T (tip - tc). Outside distance = max_i(|q_i|) - HALF for the
    dominant axis; for a box the true exterior clearance along the penetrated face is
    HALF - max|q_i| when inside. We report min over axes of (|q_i|-HALF)-style:
    >0 means outside the slab on that axis. Point is OUTSIDE box iff any axis |q_i|>HALF."""
    q = R.T @ (tip - tc)
    per_axis = np.abs(q) - HALF          # >0 on an axis => outside that slab
    outside = np.any(per_axis > 0)
    # signed clearance: if outside, distance to nearest face along most-exceeded axis (+);
    # if inside, negative penetration depth = -(HALF - max|q|) = max|q|-HALF (<0)
    return (per_axis.max()), outside, q

def main():
    try: base=gym.make('SpaceRobotQuadArm-v0',disable_env_checker=True)
    except TypeError: base=gym.make('SpaceRobotQuadArm-v0')
    env=TumblingCaptureWrapper(base,omega_range=(0.1,0.1),w_manip=0.0)
    m=env.u.sim.model; bid=m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
    m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
    ck=torch.load(os.path.join(_WT,'runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt'),map_location='cpu')
    actors=[ArmActor(31,6) for _ in range(4)]
    for i in range(4): actors[i].load_state_dict(ck['actors'][i])
    print(f"[standoff] {env.grasp_standoff:.3f}  [target half] {HALF}")
    omega=np.radians(8.0); eps=30; mel=150
    clean_clear=[]   # per-axis signed (max_axis(|q|)-HALF) at clean steps, per arm
    clean_steps=0
    for k in range(eps):
        np.random.seed(7000+k); env.u.seed(7000+k)
        env.omega_range=(omega,omega); env.reset()
        obs=env.u._get_obs()['observation']
        for _ in range(mel):
            env._w=env._w_true.copy(); cur=extract_goals(obs)
            pa=normalized_prior_action(pr,env.u.sim,cur); delta=np.zeros(24)
            if max_tip_distance(obs)<=0.15:
                ol=split_obs(obs)
                for i in (0,1):
                    with torch.no_grad():
                        a,_,_=actors[i].get_action(torch.as_tensor(ol[i],dtype=torch.float32),deterministic=True)
                    delta[i*6:i*6+6]=a.numpy()
            action=np.clip(pa+0.4*delta,env.action_space.low,env.action_space.high)
            od2,_,_,info=env.step(action); obs=od2['observation'] if isinstance(od2,dict) else od2
            if info['clean']:
                clean_steps+=1
                tc=env.u.sim.data.get_body_xpos("targetsat").copy()
                R=env.u.sim.data.get_body_xmat("targetsat").reshape(3,3)
                for a in (0,1):
                    tip=env.u.sim.data.get_body_xpos(SIDE_TIPS[a]).copy()
                    cl,outside,q=signed_surface_dist(tip,tc,R)
                    clean_clear.append(cl)
    clean_clear=np.array(clean_clear)
    print(f"clean success steps total: {clean_steps}")
    if len(clean_clear):
        print(f"signed surface clearance at CLEAN steps (>0 = tip OUTSIDE box, <0 = penetration depth):")
        print(f"  min={clean_clear.min()*100:.1f}cm  P5={np.percentile(clean_clear,5)*100:.1f}cm  "
              f"P50={np.percentile(clean_clear,50)*100:.1f}cm")
        print(f"  fraction OUTSIDE box (safe): {int((clean_clear>0).sum())}/{len(clean_clear)} "
              f"= {100*(clean_clear>0).mean():.0f}%")
    else:
        print("no clean steps captured")

if __name__=='__main__': main()
