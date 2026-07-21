#!/usr/bin/env python3
"""
Cheap Gate-B2 geometry sweep: widen the docking window WITHOUT touching the arm layout.
Sweeps target_x, dock radius r_y, and probe forward-tilt (rotating the dock offset from
pure +y toward +x). Arm mounts / chaser XML untouched -- only target_center (runtime) and
dock site_pos (runtime) change. Reports Gate A window + dominant blocker per combo.
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G

TARGET_X = [0.95, 1.05, 1.15, 1.25, 1.35]
R_Y      = [0.40, 0.45, 0.50, 0.55]
TILT_DEG = [0.0, 15.0, 30.0]     # probe forward tilt: dock offset rotated from +y toward +x
N_PHASE  = 72
TZ       = 4.55

def set_dock_sites(model, r_y, tilt_deg):
    """dock offset in target frame: rotate (0, r_y, 0) about z by tilt toward +x, keep pad rest -0.04 x."""
    th = np.radians(tilt_deg)
    # base radial dir tilted from +y toward +x by 'tilt': (sin th, cos th)
    ox, oy = r_y*np.sin(th), r_y*np.cos(th)
    sidL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "dock_left")
    sidR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "dock_right")
    model.site_pos[sidL] = [ox-0.04,  oy, 0.0]
    model.site_pos[sidR] = [-ox-0.04, -oy, 0.0]  # diametrically opposite
    return r_y

def max_window(feas, n=N_PHASE):
    s=set(feas); best=0
    for st in s:
        if (st-1)%n in s: continue
        L=0;k=st
        while k%n in s: L+=1;k+=1
        best=max(best,L)
    return best*(360.0/n)

def eval_combo(model, data, arm3, arm4, tx, r_y, tilt):
    set_dock_sites(model, r_y, tilt)
    ctr=np.array([tx,0.,TZ]); feas=[]; aT=aa=ur=0
    for i in range(N_PHASE):
        th=2*np.pi*i/N_PHASE; mujoco.mj_resetData(model,data)
        G.set_target_pose(model,data,ctr,G.quat_about_axis(G.SPIN_AXIS,th)); mujoco.mj_forward(model,data)
        r=G.evaluate_pose(model,data,arm3,arm4,G.site_world_pos(model,data,"dock_left"),
                          G.site_world_pos(model,data,"dock_right"))
        if not r["reach"]: ur+=1
        tags=' '.join(g1+'|'+g2 for g1,g2,_ in r["native_contacts"])
        if 'targetsat' in tags: aT+=1
        if r["proxy_collision"]: aa+=1
        if r["feasible"]: feas.append(i)
    blk = max([("unreach",ur),("arm-target",aT),("arm-arm",aa)], key=lambda x:x[1])
    return len(feas), max_window(feas), blk[0]

def main():
    model,data=G.load()
    arm3=G.arm_joint_info(model,"arm3"); arm4=G.arm_joint_info(model,"arm4")
    rows=[]
    print(f"{'tx':>5} {'r_y':>5} {'tilt':>5} {'nfeas':>6} {'win':>6} {'blocker':>11}")
    for tx in TARGET_X:
        for r_y in R_Y:
            for tilt in TILT_DEG:
                nf,win,blk = eval_combo(model,data,arm3,arm4,tx,r_y,tilt)
                rows.append(dict(tx=tx,r_y=r_y,tilt=tilt,nfeas=nf,win=win,blocker=blk))
                print(f"{tx:5.2f} {r_y:5.2f} {tilt:5.0f} {nf:6d} {win:6.1f} {blk:>11}")
    rows.sort(key=lambda r:(-r["win"],-r["nfeas"]))
    print("\n=== TOP 5 by window ===")
    for r in rows[:5]:
        print(f"  tx={r['tx']} r_y={r['r_y']} tilt={r['tilt']:.0f}  window={r['win']:.1f} deg  nfeas={r['nfeas']} (blocker:{r['blocker']})")
    best=rows[0]
    print(f"\n[verdict] best window = {best['win']:.1f} deg "
          f"({'>=40 PASS -> adopt' if best['win']>=40 else '<40' if best['win']>=30 else '<30 -> expensive B2 needed'})")
    json.dump(rows, open("b2_sweep.json","w"), indent=2)

if __name__=="__main__":
    main()
