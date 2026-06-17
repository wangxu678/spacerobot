import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from env_setup import build_env, BASE_MASS, SPIN_DEG

def test_build_env_sets_base_mass_and_spin():
    env = build_env(base_mass=BASE_MASS, omega_deg=SPIN_DEG)
    m = env.u.sim.model
    bid = m.body_name2id('chasersat')
    assert abs(float(m.body_mass[bid]) - BASE_MASS) < 1e-6
    env.reset()
    import numpy as np
    assert abs(np.linalg.norm(env._w) - np.radians(SPIN_DEG)) < 1e-6
