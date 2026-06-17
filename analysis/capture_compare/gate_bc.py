"""
Verification gate for the BC (tumbling_bc) tumbling residual controller.

Runs one clean-condition episode with BCCtrl and reports cap_step + final mean
tip distance + a VERDICT. Unlike the SAC smoke gate, tumbling_bc.pt is a REAL
trained model, so this gate result is the actual scientific verdict for BC at
the headline spin rate (env_setup.SPIN_DEG = 8 deg/s). tumbling_bc was trained
at omega 0.10-0.12 rad/s (~5.7-6.9 deg/s), LOWER than 8 deg/s, so transfer is
not guaranteed -- either outcome is a legitimate finding.
"""

import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from env_setup import COND_CLEAN  # noqa: E402  (also does chdir + sys.path)
from log_episode import run_episode  # noqa: E402
from bc_method import BCCtrl, BC_CKPT  # noqa: E402

SEED = 7000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=BC_CKPT)
    args = ap.parse_args()

    print(f"[gate_bc] ckpt = {args.ckpt}")
    ctrl = BCCtrl(ckpt=args.ckpt)
    res = run_episode('bc', COND_CLEAN, SEED, ctrl=ctrl)

    npz = np.load(res['npz_path'])
    cap_step = int(res['cap_step'])
    dist = npz['dist']  # (T, 2) tip distances for arms 0,1
    final_mean = float(dist[-1].mean())

    meaningful = (cap_step >= 0) or (final_mean < 0.30)
    verdict = "MEANINGFUL" if meaningful else "FLAILS"

    print(f"[gate_bc] cap_step      = {cap_step}")
    print(f"[gate_bc] final_dist    = {final_mean*100:.2f} cm (mean over arms 0,1)")
    print(f"[gate_bc] T             = {res['T']}")
    print(f"[gate_bc] VERDICT       = {verdict}")


if __name__ == '__main__':
    main()
