#!/usr/bin/env python3
"""step1_validate.py — Step 1 acceptance. Runs the shipped DR policy on the new geometry
(standoff 0.02, 5cm window) with the target COLLISION-DETECTION geom (gap=1.0, no force),
and reports:
  - three-tier metric: instant_any / instant_all / sustained_all(K=5)
  - penetration_events: steps with a real arm<->target contact pair in data.ncon
  - confirms physics unchanged: success rate should still match the no-collision-geom run
  - per-CLEAN-step: were there any arm-target contacts during actual capture?
"""
import os, sys, argparse, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, torch, SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action, max_tip_distance
from tumbling_capture_wrapper import TumblingCaptureWrapper

def arm_target_contacts(sim, collide_gid, arm_gids):
    """count contact pairs in data.ncon that involve the target collide geom AND an arm geom."""
    n=0
    for c in range(sim.data.ncon):
        con=sim.data.contact[c]
        g1,g2=con.geom1,con.geom2
        if (g1==collide_gid and g2 in arm_gids) or (g2==collide_gid and g1 in arm_gids):
            n+=1
    return n

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--eps',type=int,default=30)
    ap.add_argument('--ckpt',default='runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt')
    ap.add_argument('--hold-k',type=int,default=5)
    args=ap.parse_args()
    try: base=gym.make('SpaceRobotQuadArm-v0',disable_env_checker=True)
    except TypeError: base=gym.make('SpaceRobotQuadArm-v0')
    env=TumblingCaptureWrapper(base,omega_range=(0.1,0.1),w_manip=0.0)
    sim=env.u.sim; m=sim.model
    bid=m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
    m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
    collide_gid=m.geom_name2id('targetsat_collide')
    # arm geoms = all geoms belonging to bodies under the 4 arms; identify by geom name prefix v_
    arm_gids=set(g for g in range(m.ngeom) if m.geom_id2name(g) and m.geom_id2name(g).startswith('v_'))
    print(f"[geom] collide id={collide_gid}, #arm geoms={len(arm_gids)}, standoff={env.grasp_standoff:.3f}, D_TOL(5cm window)")
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
    ck=torch.load(os.path.join(_WT,args.ckpt),map_location='cpu')
    actors=[ArmActor(31,6) for _ in range(4)]
    for i in range(4): actors[i].load_state_dict(ck['actors'][i])
    print(f"[loaded] {args.ckpt}\n")

    inst_any=inst_all=sust=0
    total_steps=0; contact_steps=0; clean_steps=0; clean_contact_steps=0
    streaks=[]; first_closures=[]
    for k in range(args.eps):
        np.random.seed(7000+k); env.u.seed(7000+k)
        env.omega_range=(np.radians(8.0),np.radians(8.0)); env.reset()
        obs=env.u._get_obs()['observation']
        run=0; best=0; ep_ia=ep_iall=ep_sust=False; firstc=-1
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
            nc=arm_target_contacts(sim,collide_gid,arm_gids)
            total_steps+=1
            if nc>0: contact_steps+=1
            if any(closed): ep_ia=True
            if all(closed):
                ep_iall=True; run+=1; best=max(best,run)
                if firstc<0: firstc=t
                clean_steps+=1
                if nc>0: clean_contact_steps+=1
            else: run=0
            if run>=args.hold_k: ep_sust=True
        inst_any+=int(ep_ia); inst_all+=int(ep_iall); sust+=int(ep_sust)
        streaks.append(best); first_closures.append(firstc if firstc>=0 else 150)
    e=args.eps
    print("================ STEP 1 ACCEPTANCE ================")
    print(f"episodes={e}, spin=8deg/s, hold_k={args.hold_k}, collision-detect geom ON (gap=1.0 no force)")
    print(f"  instant_any  (>=1 arm closed):  {inst_any}/{e} = {100*inst_any/e:.0f}%")
    print(f"  instant_all  (both arms closed): {inst_all}/{e} = {100*inst_all/e:.0f}%")
    print(f"  sustained_all (both, K={args.hold_k}):    {sust}/{e} = {100*sust/e:.0f}%  <-- compare to 100% w/o geom")
    print(f"  max_streak: P50={int(np.percentile(streaks,50))} max={max(streaks)}")
    fc=[f for f in first_closures if f<150]
    print(f"  first_closure_step: P50={int(np.percentile(fc,50)) if fc else 'NA'}")
    print(f"\n  penetration_events (real arm<->target contact pairs):")
    print(f"    steps with any arm-target contact: {contact_steps}/{total_steps} = {100*contact_steps/total_steps:.1f}%")
    print(f"    contacts DURING clean capture:     {clean_contact_steps}/{clean_steps} clean steps"
          + (f" = {100*clean_contact_steps/clean_steps:.1f}%" if clean_steps else ""))
    print("===================================================")

if __name__=='__main__': main()
