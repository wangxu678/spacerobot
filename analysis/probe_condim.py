#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""查清 condim 到底谁说话：几何体自身 condim、接触实际 dim、以及接触摩擦五元组。"""
import numpy as np
import mujoco
import contact_bench as cb

for cd in (3, 4, 6):
    m, d, info = cb.build(flag=False, arm_collide=False, probe_len=0.0, condim=cd)
    tg = info["tgt_geom"]
    pads = info["pad_ids"]
    print("=" * 74)
    print("build(condim=%d)  目标geom condim=%d friction=%s"
          % (cd, int(m.geom_condim[tg]), np.round(m.geom_friction[tg], 5)))
    for pn, pid in pads.items():
        print("    %s condim=%d friction=%s" % (pn, int(m.geom_condim[pid]),
                                                np.round(m.geom_friction[pid], 5)))
    cb.reset_state(m, d)
    rng = np.random.RandomState(0)
    p_des = np.array([0.95, 0.345 - 0.002, 4.0])      # 压进面 2 mm
    q, err = cb.ik_arm(m, d, 0, p_des, rng.uniform(-np.pi, np.pi, 6), use_pad=True)
    print("    IK err=%.4f m" % err)
    if err < 0.01:
        d.qpos[7:13] = q
        mujoco.mj_forward(m, d)
        print("    ncon=%d" % d.ncon)
        for i in range(d.ncon):
            c = d.contact[i]
            print("    contact[%d] dim=%d  geom1=%d geom2=%d  dist=%+.4f  friction=%s"
                  % (i, c.dim, c.geom1, c.geom2, c.dist, np.round(c.friction, 5)))
