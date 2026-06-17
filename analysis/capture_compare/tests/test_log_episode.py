import os, sys, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from log_episode import run_episode

def test_run_episode_writes_npz_with_expected_keys(tmp_path):
    rec = run_episode('prior', cond=('clean', 0.0), seed=7000,
                      max_ep_len=20, out_dir=str(tmp_path))
    f = rec['npz_path']; d = np.load(f)
    for k in ['t','ee0_pos','ee1_pos','site0_pos','dist','vmis',
              'base_pos','base_quat','base_omega','base_att_deg','action','clean']:
        assert k in d.files, f'missing {k}'
    T = d['t'].shape[0]
    assert d['ee0_pos'].shape == (T, 3)
    assert d['dist'].shape == (T, 2)
    assert d['action'].shape == (T, 24)
    assert 0 < T <= 20
