import os, sys
_WT = '/workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach'
os.chdir(_WT)
for p in [os.path.join(_WT,'utils'), os.path.join(_WT,'RL_algorithms','Torch','MARL_SAC'), _WT]:
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, gym
import SpaceRobotEnv  # noqa
from tumbling_capture_wrapper import TumblingCaptureWrapper

BASE_MASS = 250.0; SPIN_DEG = 8.0; LEAD = 2.0; RL_SCALE = 0.4
TWO_STAGE = 0.2; MAX_EP_LEN = 150; NOISE_MODE = 'bias'
COND_CLEAN = ('clean', 0.0); COND_NOISE = ('noise', 0.4)
OUT = '/workspace/backup/spacerobot/analysis/capture_compare'

def build_env(base_mass=BASE_MASS, omega_deg=SPIN_DEG):
    om = np.radians(omega_deg)
    env = TumblingCaptureWrapper(gym.make('SpaceRobotQuadArm-v0', disable_env_checker=True),
                                 omega_range=(om, om), w_manip=0.0)
    if base_mass is not None:
        m = env.u.sim.model; bid = m.body_name2id('chasersat')
        nom = float(m.body_mass[bid])
        m.body_mass[bid] = base_mass
        m.body_inertia[bid] = m.body_inertia[bid] * (base_mass / nom)
    return env
