import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from env_setup import build_env
from methods import make_controller, ANALYTIC_METHODS

def test_each_analytic_method_returns_24d_action():
    env = build_env(); od = env.reset(); obs = od['observation']
    for name in ANALYTIC_METHODS:   # prior, ff, ff_lpf, rl_clean, rl_dr
        ctrl = make_controller(name)
        ctrl.reset(env)
        a = ctrl.act(env, obs)
        assert a.shape == (24,), f'{name} -> {a.shape}'
        assert np.isfinite(a).all(), f'{name} non-finite'
