"""
Verification gate for the SAC tumbling residual controller.

Runs one clean-condition episode with SACCtrl and reports cap_step + final mean
tip distance + a VERDICT. The smoke model is barely trained, so FLAILS is the
EXPECTED smoke result -- this gate only confirms the loader + run_episode
pipeline runs end-to-end with the SAC checkpoint.
"""

import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from env_setup import COND_CLEAN  # noqa: E402  (also does chdir + sys.path)
from log_episode import run_episode  # noqa: E402
from sac_method import SACCtrl, DEFAULT_CKPT  # noqa: E402

SEED = 7000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=DEFAULT_CKPT)
    args = ap.parse_args()

    print(f"[gate_sac] ckpt = {args.ckpt}")
    ctrl = SACCtrl(ckpt=args.ckpt)
    res = run_episode('sac', COND_CLEAN, SEED, ctrl=ctrl)

    npz = np.load(res['npz_path'])
    cap_step = int(res['cap_step'])
    dist = npz['dist']  # (T, 2) tip distances for arms 0,1
    final_mean = float(dist[-1].mean())

    meaningful = (cap_step >= 0) or (final_mean < 0.30)
    verdict = "MEANINGFUL" if meaningful else "FLAILS"

    print(f"[gate_sac] cap_step      = {cap_step}")
    print(f"[gate_sac] final_dist    = {final_mean:.4f} m (mean over arms 0,1)")
    print(f"[gate_sac] T             = {res['T']}")
    print(f"[gate_sac] VERDICT       = {verdict}")


if __name__ == '__main__':
    main()
