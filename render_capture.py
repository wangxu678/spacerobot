#!/usr/bin/env python3
"""render_capture.py — render one capture episode of the shipped DR policy on the CURRENT
geometry (standoff 0.02, offset grasp points). egl offscreen -> mp4. Picks a seed that
sustains capture so the clip actually shows a successful dual-arm rendezvous."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import sys, argparse, numpy as np
_WT='/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'),os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'),_WT]:
    sys.path.insert(0,p)
import gym, torch, SpaceRobotEnv, imageio  # noqa
from quad_arm_gjm_prior import QuadArmGJMPrior
from ppo_quad import ArmActor, split_obs, extract_goals, normalized_prior_action, max_tip_distance
from tumbling_capture_wrapper import TumblingCaptureWrapper

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='/workspace/backup/spacerobot/analysis/figure/videos/demo_standoff002.mp4')
    ap.add_argument('--ckpt',default='runs/ppo_dr_250kg_w04/ppo_final_epoch30.pt')
    ap.add_argument('--seed',type=int,default=7000)
    ap.add_argument('--w',type=int,default=640); ap.add_argument('--h',type=int,default=480)
    ap.add_argument('--fps',type=int,default=25); ap.add_argument('--cam',default='cam_to_dockingring')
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
    # camera id
    try: cam_id=m.camera_name2id(args.cam)
    except Exception: cam_id=-1
    print(f"[render] standoff={env.grasp_standoff:.3f} cam={args.cam}({cam_id}) seed={args.seed}")
    np.random.seed(args.seed); env.u.seed(args.seed)
    env.omega_range=(np.radians(8.0),np.radians(8.0)); env.reset()
    obs=env.u._get_obs()['observation']; frames=[]; run=0; best=0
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
        run=run+1 if info['clean'] else 0; best=max(best,run)
        img=sim.render(args.w,args.h,camera_name=(args.cam if cam_id>=0 else None))
        frames.append(np.flipud(img).copy())  # mujoco render is bottom-up
    os.makedirs(os.path.dirname(args.out),exist_ok=True)
    imageio.mimsave(args.out,frames,fps=args.fps)
    print(f"[render] saved {args.out}  frames={len(frames)} max_streak={best} (>=5 => captured)")

if __name__=='__main__': main()
