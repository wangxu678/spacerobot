import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from log_episode import run_episode
from metrics import episode_metrics

def test_metrics_keys_and_ranges(tmp_path):
    rec = run_episode('prior', ('clean',0.0), 7000, max_ep_len=30, out_dir=str(tmp_path))
    d = np.load(rec['npz_path'])
    mrow = episode_metrics(d)
    for k in ['method','cond','seed','captured','time_to_capture','contact_speed',
              'base_att_peak','base_att_rms','base_drift_peak','energy','jerk_rms','final_dist']:
        assert k in mrow, f'missing {k}'
    assert mrow['base_att_peak'] >= 0
    assert mrow['energy'] >= 0
