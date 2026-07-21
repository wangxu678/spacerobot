#!/usr/bin/env python3
"""
Single-arm geometry sanity check (30-min job, geometry only, no controller).
Part 1: arm3 -> dock_left only (arm4 at home). Window + blockers over 72 phases.
Part 2: arm4 -> dock_right join window (target treated as ~static; no phase-timing pressure).
Decides whether sequential capture is geometrically viable before writing any controller.
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G

N_PHASE=72
TARGET_CENTER=np.array([0.95,0.0,4.55])

def arm_vs_target(model,data,link_tag):
    """True if any arm geom (name contains link_tag) contacts targetsat_body."""
    mujoco.mj_forward(model,data)
    for i in range(data.ncon):
        c=data.contact[i]
        g1=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,c.geom1) or ""
        g2=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,c.geom2) or ""
        tag=g1+"|"+g2
        if link_tag in tag and "targetsat" in tag and c.dist<0:
            return True
    return False

def single_arm_window(model,data,arm,arm_name,ee,dock_name,link_tag):
    feas=[]; blk={"arm-target":0,"unreach":0}
    for i in range(N_PHASE):
        th=2*np.pi*i/N_PHASE
        mujoco.mj_resetData(model,data)
        G.set_target_pose(model,data,TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,th)); mujoco.mj_forward(model,data)
        err=G.ik_position(model,data,arm,G.EE_BODIES[ee],G.site_world_pos(model,data,dock_name))
        reach = err<G.IK_POS_TOL
        coll = arm_vs_target(model,data,link_tag)
        if not reach: blk["unreach"]+=1
        elif coll: blk["arm-target"]+=1
        else: feas.append(i)
    return feas,blk

def max_window(feas,n=N_PHASE):
    s=set(feas); best=0
    for st in s:
        if (st-1)%n in s: continue
        L=0;k=st
        while k%n in s: L+=1;k+=1
        best=max(best,L)
    return best*(360.0/n)

def main():
    model,data=G.load()
    arm3=G.arm_joint_info(model,"arm3"); arm4=G.arm_joint_info(model,"arm4")

    print("=== Part 1: arm3 -> dock_left (arm4 at home) ===")
    f3,b3=single_arm_window(model,data,arm3,"arm3","arm3","dock_left","link2")
    w3=max_window(f3)
    print(f"  single-arm3 window = {w3:.1f} deg  ({len(f3)}/72 feasible)")
    print(f"  blockers: {b3}")

    print("=== Part 2: arm4 -> dock_right (arm3 at home; target ~static join) ===")
    f4,b4=single_arm_window(model,data,arm4,"arm4","arm4","dock_right","link3")
    w4=max_window(f4)
    print(f"  single-arm4 window = {w4:.1f} deg  ({len(f4)}/72 feasible)")
    print(f"  blockers: {b4}")

    # verdict
    print(f"\n[verdict] single-arm window = {w3:.0f} deg  ->  ", end="")
    if w3>=60: print("SEQUENTIAL VIABLE (>=60) -> proceed to task retargeting")
    elif w3>=40: print("MARGINAL (40-60) -> proceed with caution")
    else: print("<40 -> even single arm hits target: TASK-CONSTRUCT problem (Path 3)")

    json.dump(dict(arm3_window=w3,arm3_feas=f3,arm3_blk=b3,
                   arm4_window=w4,arm4_feas=f4,arm4_blk=b4), open("single_arm.json","w"))

    # comparison plot: single vs dual window on phase wheel
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        dual=[3,4,5,6,7]  # dual-arm feasible phase indices (15-35 deg) from Gate A
        fig=plt.figure(figsize=(12,4))
        for k,(feas,title) in enumerate([(f3,f"single arm3: {w3:.0f} deg"),
                                          (f4,f"single arm4: {w4:.0f} deg"),
                                          (dual,"dual-arm: 25 deg")]):
            ax=fig.add_subplot(1,3,k+1,projection='polar')
            ang=np.array(feas)*2*np.pi/N_PHASE
            ax.scatter(ang,np.ones_like(ang),c='g',s=30)
            ax.set_yticklabels([]); ax.set_ylim(0,1.2); ax.set_title(title,fontsize=10)
        plt.tight_layout(); plt.savefig("single_arm_compare.png",dpi=90); print("wrote single_arm_compare.png")
    except Exception as ex:
        print("plot failed:",ex)

if __name__=="__main__":
    main()
