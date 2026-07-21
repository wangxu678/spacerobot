#!/usr/bin/env python3
"""diag_sync.py — for ff+lead at offset 0.10, is the 0/20 hold because (a) 2cm is too
strict, or (b) the two arms never synchronize / can't hold? Reports per tolerance the
max consecutive streak where BOTH arms are within tol simultaneously, plus the closest
SYNCHRONIZED approach = min over steps of max(d0,d1)."""
import os, sys, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import extract_goals, normalized_prior_action
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_SITES

def site_vels(env):
    tc=env.u.sim.data.get_body_xpos("targetsat").copy()
    sites=[env._grasp_point(env.u.sim.data.get_site_xpos(s).copy(),tc) for s in SIDE_SITES]
    return sites,[np.cross(env._w,s-tc) for s in sites]

try: base=gym.make('SpaceRobotQuadArm-v0',disable_env_checker=True)
except TypeError: base=gym.make('SpaceRobotQuadArm-v0')
env=TumblingCaptureWrapper(base,omega_range=(0.1,0.1),w_manip=0.0)  # standoff default 0.10
m=env.u.sim.model; bid=m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
omega=np.radians(8.0); lead=2.0; eps=20; mel=150
TOLS=[0.05,0.03,0.02]
sync_best=[]  # per-ep min of max(d0,d1)  (closest SYNCHRONIZED approach)
streaks={t:[] for t in TOLS}
for k in range(eps):
    np.random.seed(7000+k); env.u.seed(7000+k)
    env.omega_range=(omega,omega); env.reset()
    obs=env.u._get_obs()['observation']
    run={t:0 for t in TOLS}; best={t:0 for t in TOLS}; sb=9.9
    for _ in range(mel):
        env._w=env._w_true.copy(); cur=extract_goals(obs)
        sites,vs=site_vels(env); lg=cur.copy()
        lg[0]=sites[0]+lead*vs[0]; lg[1]=sites[1]+lead*vs[1]
        action=np.clip(normalized_prior_action(pr,env.u.sim,lg),env.action_space.low,env.action_space.high)
        od2,_,_,info=env.step(action)
        obs=od2['observation'] if isinstance(od2,dict) else od2
        d=np.asarray(info['d']); vm=np.asarray(info['vmis'])
        sb=min(sb,float(max(d[0],d[1])))
        for t in TOLS:
            ok=(d<t).all() and (vm<0.05).all()
            run[t]=run[t]+1 if ok else 0; best[t]=max(best[t],run[t])
    sync_best.append(sb)
    for t in TOLS: streaks[t].append(best[t])
sync_best=np.array(sync_best)
print("=== ff+lead sync/hold diagnostic (offset0.10, 8deg/s, base250, eps20) ===")
print(f"closest SYNCHRONIZED approach max(d0,d1) per ep: min={sync_best.min():.3f} "
      f"P50={np.percentile(sync_best,50):.3f} P95={np.percentile(sync_best,95):.3f}")
print("(this is the smallest ball that BOTH arms are inside at the SAME step)")
for t in TOLS:
    s=np.array(streaks[t])
    print(f"  tol={t:.2f} (both arms, vmis<0.05): max-streak P50={int(np.percentile(s,50))} "
          f"P95={int(np.percentile(s,95))} max={s.max()}  | hold>=5: {int((s>=5).sum())}/{eps}")
