import os, numpy as np
from env_setup import build_env, MAX_EP_LEN, NOISE_MODE, OUT
from methods import make_controller
from tumbling_capture_wrapper import SIDE_TIPS, SIDE_SITES

def _tag(method, cond, seed):
    return f"{method}__{cond[0]}__seed{seed}"

def run_episode(method, cond, seed, max_ep_len=MAX_EP_LEN, out_dir=None, ctrl=None,
                omega_deg=None):
    out_dir = out_dir or os.path.join(OUT, 'data', 'timeseries')
    os.makedirs(out_dir, exist_ok=True)
    cond_name, frac = cond
    env = build_env(omega_deg=omega_deg) if omega_deg is not None else build_env()
    ctrl = ctrl or make_controller(method)
    rng = np.random.RandomState(seed)
    np.random.seed(seed); env.u.seed(seed)
    od = env.reset(); obs = od['observation']
    w_true = env._w.copy(); wn = float(np.linalg.norm(w_true))
    bias = frac*wn*rng.randn(3) if frac > 0 else np.zeros(3)
    ctrl.reset(env)
    log = {k: [] for k in
           ['t','ee0_pos','ee1_pos','ee0_vel','ee1_vel','site0_pos','site1_pos',
            'dist','vmis','e_ori','base_pos','base_quat','base_omega',
            'base_att_deg','base_drift_m','action','reward','clean','qpos','qvel']}
    cap_step = -1
    for t in range(max_ep_len):
        env._w = (w_true + bias) if frac > 0 else w_true.copy()   # bias noise model
        action = ctrl.act(env, obs)
        action = np.clip(action, env.action_space.low, env.action_space.high)
        sd = env.u.sim.data
        ee0 = sd.get_body_xpos(SIDE_TIPS[0]).copy(); ee1 = sd.get_body_xpos(SIDE_TIPS[1]).copy()
        v0 = sd.get_body_xvelp(SIDE_TIPS[0]).copy();  v1 = sd.get_body_xvelp(SIDE_TIPS[1]).copy()
        s0 = sd.get_site_xpos(SIDE_SITES[0]).copy();  s1 = sd.get_site_xpos(SIDE_SITES[1]).copy()
        bp = sd.get_body_xpos("chasersat").copy(); bq = sd.get_body_xquat("chasersat").copy()
        bw = sd.get_body_xvelr("chasersat").copy()
        qpos = sd.qpos.copy(); qvel = sd.qvel.copy()
        obs2, r, done, info = env.step(action)
        for key, val in [('t',t),('ee0_pos',ee0),('ee1_pos',ee1),('ee0_vel',v0),('ee1_vel',v1),
                         ('site0_pos',s0),('site1_pos',s1),('dist',info['d'].copy()),
                         ('vmis',info['vmis'].copy()),('e_ori',info['e_ori'].copy()),
                         ('base_pos',bp),('base_quat',bq),('base_omega',bw),
                         ('base_att_deg',info['base_att_deg']),('base_drift_m',info['base_drift_m']),
                         ('action',action.copy()),('reward',float(r)),('clean',bool(info['clean'])),
                         ('qpos',qpos),('qvel',qvel)]:
            log[key].append(val)
        if info['clean'] and cap_step < 0: cap_step = t
        obs = obs2['observation'] if isinstance(obs2, dict) else obs2
        if done: break
    arrs = {k: np.array(v) for k, v in log.items()}
    arrs['cap_step'] = np.array(cap_step)
    arrs['method'] = method; arrs['cond'] = cond_name; arrs['seed'] = seed
    npz_path = os.path.join(out_dir, _tag(method, cond, seed) + '.npz')
    np.savez_compressed(npz_path, **arrs)
    return {'npz_path': npz_path, 'cap_step': cap_step, 'T': len(arrs['t'])}
