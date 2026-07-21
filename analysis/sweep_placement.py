#!/usr/bin/env python3
"""
Gate A follow-up: widen the docking window (task 1) + add real joint limits (task 2).

Sweeps target placement (x, z) x joint-limit mode, and for each reports the number of
feasible phases and the widest CONTIGUOUS phase window (with wraparound). Reuses the
kinematic/collision core from gate_a_reachability.py.
"""
import os, sys, json
import numpy as np
import mujoco
import gate_a_reachability as G   # reuse load/IK/collision/evaluate helpers

N_PHASE   = 36                    # 10 deg steps (coarser for the sweep)
TARGET_X  = [0.75, 0.85, 0.95, 1.05]
TARGET_Z  = [4.40, 4.55, 4.70]
LIMIT_MODES = {"none": None, "UR5_2pi": 2*np.pi, "strict_pi": np.pi}

def apply_limits(model, arm_infos, lim):
    """Set symmetric joint limits (rad) on the arm joints, or clear them if lim is None."""
    for arm_info in arm_infos:
        for j in arm_info:
            jid = j["jid"]
            if lim is None:
                model.jnt_limited[jid] = 0
                model.jnt_range[jid] = [0.0, 0.0]
                j["limited"] = False; j["lo"], j["hi"] = 0.0, 0.0
            else:
                model.jnt_limited[jid] = 1
                model.jnt_range[jid] = [-lim, lim]
                j["limited"] = True; j["lo"], j["hi"] = -lim, lim

def max_contiguous_window(feasible_idx, n):
    """Widest run of consecutive feasible phase indices, with wraparound. Returns deg width."""
    if not feasible_idx:
        return 0.0
    s = set(feasible_idx)
    if len(s) == n:
        return 360.0
    best = 0
    for start in s:
        if (start - 1) % n in s:      # not a run start
            continue
        length = 0
        k = start
        while k % n in s:
            length += 1; k += 1
        best = max(best, length)
    return best * (360.0 / n)

def eval_config(tx, tz, lim):
    model, data = G.load()
    arm3 = G.arm_joint_info(model, "arm3")
    arm4 = G.arm_joint_info(model, "arm4")
    apply_limits(model, [arm3, arm4], lim)
    center = np.array([tx, 0.0, tz])
    feas = []
    for i in range(N_PHASE):
        theta = 2*np.pi*i/N_PHASE
        mujoco.mj_resetData(model, data)
        apply_limits(model, [arm3, arm4], lim)
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
        model.geom_contype[gid] = 1; model.geom_conaffinity[gid] = 1
        G.set_target_pose(model, data, center, G.quat_about_axis(G.SPIN_AXIS, theta))
        mujoco.mj_forward(model, data)
        r = G.evaluate_pose(model, data, arm3, arm4,
                            G.site_world_pos(model, data, G.DOCK_SITES[0]),
                            G.site_world_pos(model, data, G.DOCK_SITES[1]))
        if r["feasible"]:
            feas.append(i)
    return len(feas), max_contiguous_window(feas, N_PHASE)

def main():
    rows = []
    print(f"{'tx':>5} {'tz':>5} {'limit':>10} {'n_feas':>7} {'maxwin_deg':>11}")
    for lim_name, lim in LIMIT_MODES.items():
        for tz in TARGET_Z:
            for tx in TARGET_X:
                nf, win = eval_config(tx, tz, lim)
                rows.append(dict(tx=tx, tz=tz, limit=lim_name, n_feas=nf, maxwin_deg=win))
                print(f"{tx:5.2f} {tz:5.2f} {lim_name:>10} {nf:7d} {win:11.1f}")
    # best per limit mode
    print("\n=== best placement per limit mode (by max window) ===")
    for lim_name in LIMIT_MODES:
        sub = [r for r in rows if r["limit"] == lim_name]
        b = max(sub, key=lambda r: (r["maxwin_deg"], r["n_feas"]))
        print(f"  {lim_name:>10}: tx={b['tx']} tz={b['tz']}  window={b['maxwin_deg']:.1f} deg, n_feas={b['n_feas']}")
    with open(os.path.join(os.path.dirname(__file__), "gate_a_sweep.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\n[done] wrote gate_a_sweep.json")

if __name__ == "__main__":
    main()
