#!/usr/bin/env python3
"""diag_jitter_lead.py — does adding lead feedforward on the APPROACH-phase prior remove
the chase-jitter? Compares lead=0 (current) vs lead=2.0 on seed 7000. Reports approach-phase
dAction (jitter proxy) + still-captures check. lead only changes the prior AIM point; RL
residual (fine phase) unchanged."""
import os, sys, numpy as np
os.environ.setdefault('MUJOCO_GL','egl')
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, torch, SpaceRobotEnv  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import (ArmActor, split_obs, extract_goals, extract_vpoints,
                      normalized_prior_action, max_tip_distance)
from tumbling_capture_wrapper import TumblingCaptureWrapper

def run(lead, seed=7000):
    try: base=gym.make('SpaceRobotQuadArm-v0',disable_env_checker=True)
    except TypeError: base=gym.make('SpaceRobotQuadArm-v0')
    env=TumblingCaptureWrapper(base,omega_range=(0.1,0.1),w_manip=0.0)
    sim=env.u.sim; m=sim.model; bid=m.body_name2id('chasersat'); nom=float(m.body_mass[bid])
    m.body_mass[bid]=250.0; m.body_inertia[bid]=m.body_inertia[bid]*(250.0/nom)
    pr=QuadArmGJMPrior(gain=2.0,damping=1e-3,gjm_mode='momentum')
    ck=torch.load(os.path.join(_WT,'runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt'),map_location='cpu')
    actors=[ArmActor(31,6) for _ in range(4)]
    for i in range(4): actors[i].load_state_dict(ck['actors'][i])
    np.random.seed(seed); env.u.seed(seed)
    env.omega_range=(np.radians(8.0),np.radians(8.0)); env.reset()
    obs=env.u._get_obs()['observation']; prev_a=None; best=0; run_len=0
    appr_d=[]; fine_d=[]
    for t in range(150):
        env._w=env._w_true.copy()
        cur=extract_goals(obs)
        aim = cur + lead*extract_vpoints(obs) if lead>0 else cur   # lead ff on prior aim
        pa=normalized_prior_action(pr,sim,aim); delta=np.zeros(24)
        gate=max_tip_distance(obs)<=0.15
        if gate:
            ol=split_obs(obs)
            for i in (0,1):
                with torch.no_grad():
                    a,_,_=actors[i].get_action(torch.as_tensor(ol[i],dtype=torch.float32),deterministic=True)
                delta[i*6:i*6+6]=a.numpy()
        action=np.clip(pa+0.4*delta,env.action_space.low,env.action_space.high)
        da=0.0 if prev_a is None else float(np.linalg.norm(action[:12]-prev_a[:12]))
        prev_a=action.copy()
        (fine_d if gate else appr_d).append(da)
        od2,_,_,info=env.step(action); obs=od2['observation'] if isinstance(od2,dict) else od2
        run_len=run_len+1 if info['clean'] else 0; best=max(best,run_len)
    appr_d=np.array(appr_d[1:]); fine_d=np.array(fine_d) if fine_d else np.array([0.0])
    return dict(appr_p50=np.percentile(appr_d,50),appr_p95=np.percentile(appr_d,95),
                appr_max=appr_d.max(),fine_p50=np.percentile(fine_d,50),
                best=best,n_appr=len(appr_d),n_fine=len(fine_d))

if __name__=='__main__':
    print("=== jitter vs lead (seed7000, approach-phase prior aim) ===")
    print(f"{'lead':>5} | {'appr dAction P50':>16} {'P95':>6} {'max':>6} | {'fine P50':>8} | {'max_streak':>10} (>=5 captured)")
    for lead in [0.0, 1.0, 2.0, 2.5]:
        r=run(lead)
        print(f"{lead:>5.1f} | {r['appr_p50']:>16.3f} {r['appr_p95']:>6.3f} {r['appr_max']:>6.3f} | "
              f"{r['fine_p50']:>8.3f} | {r['best']:>10d}", flush=True)
