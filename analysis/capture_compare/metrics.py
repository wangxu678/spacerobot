import numpy as np

def episode_metrics(d):
    cap = int(d['cap_step']); T = len(d['t'])
    captured = cap >= 0
    dist = d['dist']; vmis = d['vmis']; att = d['base_att_deg']
    act = d['action']
    contact_speed = float(np.mean(vmis[cap])) if captured else float('nan')
    jerk = np.diff(act, axis=0) if T > 1 else np.zeros((1, act.shape[1]))
    return {
        'method': str(d['method']), 'cond': str(d['cond']), 'seed': int(d['seed']),
        'captured': int(captured),
        'time_to_capture': int(cap) if captured else -1,
        'contact_speed': contact_speed,
        'base_att_peak': float(np.max(att)),
        'base_att_rms': float(np.sqrt(np.mean(att**2))),
        'base_drift_peak': float(np.max(d['base_drift_m'])) * 1000.0,  # mm
        'energy': float(np.sum(act**2)),
        'jerk_rms': float(np.sqrt(np.mean(jerk**2))),
        'final_dist': float(np.mean(dist[-1])) * 100.0,  # cm
    }
