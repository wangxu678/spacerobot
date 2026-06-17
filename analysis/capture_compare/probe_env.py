# analysis/capture_compare/probe_env.py
import os, sys
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'), os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), _WT]:
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, gym
import SpaceRobotEnv  # noqa
from tumbling_capture_wrapper import TumblingCaptureWrapper, SIDE_TIPS, SIDE_SITES

env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                             omega_range=(0.14,0.14), w_manip=0.0)
od = env.reset(); obs = od['observation']
m = env.u.sim.model
print('nq=', env.u.sim.data.qpos.shape, 'nv=', env.u.sim.data.qvel.shape, 'obs=', obs.shape)
print('njoint=', m.njnt)


def jname(model, j):
    # mujoco-py exposes joint_id2name; fall back to other accessors if missing
    for getter in ('joint_id2name',):
        fn = getattr(model, getter, None)
        if fn is not None:
            try:
                return fn(j)
            except Exception:
                pass
    names = getattr(model, 'joint_names', None)
    if names is not None:
        try:
            return names[j]
        except Exception:
            pass
    return '<jnt%d>' % j


for j in range(m.njnt):
    nm = jname(m, j)
    try:
        rng = m.jnt_range[j]
    except Exception as e:
        rng = ('ERR', e)
    print(' jnt', j, nm, 'qposadr=', m.jnt_qposadr[j], 'dofadr=', m.jnt_dofadr[j], 'range=', rng)
a = np.zeros(env.action_space.shape); _,_,_,info = env.step(a)
print('info keys:', sorted(info.keys()))
print('d', info['d'], 'vmis', info['vmis'], 'base_att_deg', info['base_att_deg'])
print('xvelr chasersat', env.u.sim.data.get_body_xvelr('chasersat'))
for t in SIDE_TIPS+SIDE_SITES:
    try:
        print(t, 'xpos ok')
    except Exception as e:
        print(t, 'ERR', e)
