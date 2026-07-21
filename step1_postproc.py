#!/usr/bin/env python3
"""step1_postproc.py — Step 1 acceptance via POST-PROCESSING (no in-sim collision geom,
zero physics perturbation). Runs the shipped DR policy on the new geometry (standoff 0.02,
5cm window) and reports:
  - three-tier metric: instant_any / instant_all / sustained_all(K=5)
  - max_streak, first_closure_step
  - penetration_events: clean steps whose tip is INSIDE the target box (signed tip-to-
    surface distance < 0 in the target-local frame), plus the depth distribution.
The signed-distance method was validated in diag_penetration.py.
"""
import os, sys, argparse, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, torch, SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action, max_tip_distance
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_TIPS
HALF=0.30

def tip_inside_depth(tip, tc, R):
    """signed distance to box surface in target-local frame. <0 => tip inside box, value =
    penetration depth (negative). >0 => outside. Returns max_axis(|q|)-HALF."""
    q=R.T@(tip-tc)
    return float(np.abs(q).max()-HALF)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--eps',type=int,default=30)
    ap.add_argument('--ckpt',default='runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt')
    ap.add_argument('--hold-k',type=int,default=5)
    args=ap.parse_args()
    try: base=gym.make('SpaceRobotQuadArm-v0',disable_env_checker=True)
    except TypeError: base=gym.make('SpaceRobotQuadArm-v0')
    env=TumblingCaptureWrapper(base,omega_range=(0.1,0.1),w_manip=0.0)
    sim=env.u.sim; m=sim.model; bid=m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
    m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
    ck=torch.load(os.path.join(_WT,args.ckpt),map_location='cpu')
    actors=[ArmActor(31,6) for _ in range(4)]
    for i in range(4): actors[i].load_state_dict(ck['actors'][i])
    print(f"[standoff]{env.grasp_standoff:.3f} [window]5cm [ckpt]{args.ckpt}\n")
    ia=iall=sust=0; streaks=[]; fcs=[]
    clean_steps=0; clean_pen_steps=0; pen_depths=[]
    for k in range(args.eps):
        np.random.seed(7000+k); env.u.seed(7000+k)
        env.omega_range=(np.radians(8.0),np.radians(8.0)); env.reset()
        obs=env.u._get_obs()['observation']; run=0; best=0
        ep_ia=ep_iall=ep_s=False; firstc=-1
        for t in range(150):
            env._w=env._w_true.copy(); cur=extract_goals(obs)
            pa=normalized_prior_action(pr,sim,cur); delta=np.zeros(24)
            if max_tip_distance(obs)<=0.15:
                ol=split_obs(obs)
                for i in (0,1):
                    with torch.no_grad():
                        a,_,_=actors[i].get_action(torch.as_tensor(ol[i],dtype=torch.float32),deterministic=True)
                    delta[i*6:i*6+6]=a.numpy()
            action=np.clip(pa+0.4*delta,env.action_space.low,env.action_space.high)
            od2,_,_,info=env.step(action); obs=od2['observation'] if isinstance(od2,dict) else od2
            d=np.asarray(info['d']); vm=np.asarray(info['vmis'])
            closed=[(d[i]<0.05 and vm[i]<0.05) for i in (0,1)]
            if any(closed): ep_ia=True
            if all(closed):
                ep_iall=True; run+=1; best=max(best,run); clean_steps+=1
                if firstc<0: firstc=t
                tc=sim.data.get_body_xpos("targetsat").copy(); R=sim.data.get_body_xmat("targetsat").reshape(3,3)
                inside=False
                for a in (0,1):
                    dep=tip_inside_depth(sim.data.get_body_xpos(SIDE_TIPS[a]).copy(),tc,R)
                    if dep<0: inside=True; pen_depths.append(dep)
                if inside: clean_pen_steps+=1
            else: run=0
            if run>=args.hold_k: ep_s=True
        ia+=int(ep_ia); iall+=int(ep_iall); sust+=int(ep_s)
        streaks.append(best); fcs.append(firstc if firstc>=0 else 150)
    e=args.eps
    print("================ STEP 1 ACCEPTANCE (post-processing) ================")
    print(f"episodes={e}, spin=8deg/s, hold_k={args.hold_k}, standoff=0.02, 5cm window")
    print(f"  instant_any  (>=1 arm closed):  {ia}/{e} = {100*ia/e:.0f}%")
    print(f"  instant_all  (both closed):     {iall}/{e} = {100*iall/e:.0f}%")
    print(f"  sustained_all (both, K={args.hold_k}):    {sust}/{e} = {100*sust/e:.0f}%")
    print(f"  max_streak: P50={int(np.percentile(streaks,50))} P95={int(np.percentile(streaks,95))} max={max(streaks)}")
    fc=[f for f in fcs if f<150]
    print(f"  first_closure_step: P50={int(np.percentile(fc,50)) if fc else 'NA'}")
    print(f"\n  penetration_events (clean steps with tip INSIDE target box):")
    print(f"    {clean_pen_steps}/{clean_steps} clean steps"
          + (f" = {100*clean_pen_steps/clean_steps:.1f}%" if clean_steps else ""))
    if pen_depths:
        pd=np.array(pen_depths)
        print(f"    penetration depth: max={-pd.min()*100:.1f}cm  P50={-np.percentile(pd,50)*100:.1f}cm  (of penetrating tips)")
    print("====================================================================")

if __name__=='__main__': main()
