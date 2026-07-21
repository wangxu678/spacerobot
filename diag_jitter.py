#!/usr/bin/env python3
"""diag_jitter.py — locate the arm jitter. For seed 7000 (the rendered clip), log per-step:
  - gate on/off (max_tip_distance <= 0.15)
  - action delta norm (||a_t - a_{t-1}||) : high => jittery command
  - residual delta norm ||rl_scale*delta|| : how much RL is fighting the prior
  - joint velocity RMS of active arms
  - d, vmis (both arms), clean flag
Prints a per-step table + summary of WHERE jitter concentrates (gate boundary? clean phase?)."""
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
    np.random.seed(7000); env.u.seed(7000)
    env.omega_range=(np.radians(8.0),np.radians(8.0)); env.reset()
    obs=env.u._get_obs()['observation']
    # active-arm joint velocity dof indices: base 0-5, arms 6-29 (arm0=6-11, arm1=12-17)
    a0dof=list(range(6,12)); a1dof=list(range(12,18))
    prev_a=None; gate_flips=0; prev_gate=None
    rows=[]
    for t in range(150):
        env._w=env._w_true.copy(); cur=extract_goals(obs)
        pa=normalized_prior_action(pr,sim,cur); delta=np.zeros(24)
        gate = max_tip_distance(obs)<=0.15
        if gate:
            ol=split_obs(obs)
            for i in (0,1):
                with torch.no_grad():
                    a,_,_=actors[i].get_action(torch.as_tensor(ol[i],dtype=torch.float32),deterministic=True)
                delta[i*6:i*6+6]=a.numpy()
        resid=0.4*delta
        action=np.clip(pa+resid,env.action_space.low,env.action_space.high)
        da = 0.0 if prev_a is None else float(np.linalg.norm(action[:12]-prev_a[:12]))
        rnorm=float(np.linalg.norm(resid[:12]))
        if prev_gate is not None and gate!=prev_gate: gate_flips+=1
        prev_gate=gate; prev_a=action.copy()
        od2,_,_,info=env.step(action); obs=od2['observation'] if isinstance(od2,dict) else od2
        qv=sim.data.qvel
        jvel_rms=float(np.sqrt(np.mean(np.concatenate([qv[a0dof],qv[a1dof]])**2)))
        d=np.asarray(info['d']); vm=np.asarray(info['vmis'])
        rows.append((t,int(gate),da,rnorm,jvel_rms,float(d.max()),float(vm.max()),int(info['clean'])))
    rows=np.array(rows)
    print("=== jitter diagnostic seed7000, standoff0.02 ===")
    print(f"gate flips (on/off transitions): {gate_flips}")
    # phases
    approach=rows[rows[:,1]==0]; fine=rows[rows[:,1]==1]
    print(f"steps: approach(gate off)={len(approach)}, fine(gate on)={len(fine)}")
    for name,seg in [('APPROACH(gate off)',approach),('FINE(gate on)',fine)]:
        if len(seg):
            print(f"  {name}: dAction P50={np.percentile(seg[:,2],50):.3f} P95={np.percentile(seg[:,2],95):.3f} max={seg[:,2].max():.3f}"
                  f" | residNorm P50={np.percentile(seg[:,3],50):.3f} max={seg[:,3].max():.3f}"
                  f" | jvelRMS P50={np.percentile(seg[:,4],50):.3f} max={seg[:,4].max():.3f}")
    # find the jitteriest 8 steps by dAction
    order=np.argsort(-rows[:,2])[:8]
    print("\ntop-8 jitter steps (by ||a_t-a_t-1||):")
    print(" t  gate  dAction residNorm jvelRMS  dmax  vmax clean")
    for i in sorted(order):
        r=rows[i]; print(f"{int(r[0]):3d}   {int(r[1])}   {r[2]:6.3f}   {r[3]:6.3f}  {r[4]:6.3f} {r[5]:5.3f} {r[6]:5.3f}   {int(r[7])}")
    # correlation: is jitter tied to gate boundary (d near 0.15)?
    near=rows[(rows[:,5]>0.13)&(rows[:,5]<0.17)]
    print(f"\nsteps with dmax in gate-boundary band [0.13,0.17]: {len(near)}, their dAction P50={np.percentile(near[:,2],50):.3f}" if len(near) else "\nno steps near gate boundary")

if __name__=='__main__': main()
