#!/usr/bin/env python3
"""
Item 1 -- approach + REAL contact (no teleport-to-dock).

Instead of snapping the EE onto the dock point and activating the weld, we:
  1. start each arm at a standoff (behind the dock point),
  2. run a Cartesian IMPEDANCE controller (compliant approach) tracking the moving dock point
     with real EE contact pads vs a solid target,
  3. detect contact (pad-target) and latch (activate weld) when close + low relative speed,
  4. measure the REAL pre-latch contact impact, then hand off to the couple detumble.

This exposes the contact sim-to-real risk that the teleport version hid.
"""
import os, json, numpy as np, mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

OMEGA0   = 0.1
LATCH_PH = BC.LATCH_PHASE       # aim for the feasible window leading edge
STANDOFF = 0.06                 # m behind dock along approach axis
KP_IMP   = 300.0                # N/m Cartesian stiffness (compliant approach)
KD_IMP   = 40.0                 # N*s/m Cartesian damping
CONTACT_D   = 0.035             # m; pad radius 0.03 -> contact ~ here
LATCH_RELV  = 0.05              # m/s max relative speed to allow latch
TC_WRIST = 0.08                 # compliant weld softness (from Gate B/C sweep)
SIM_S, HZ = 6.0, 500

def pad_contact_force(model, data, pad_name):
    """Sum normal contact force magnitude on the given pad geom this step."""
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pad_name)
    tot = 0.0
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 == pid or c.geom2 == pid:
            mujoco.mj_contactForce(model, data, i, f6)
            tot += abs(f6[0])   # normal component
    return tot

def main():
    model, data = G.load()                     # pads + target collision now in model
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
    model.geom_contype[gid] = 1; model.geom_conaffinity[gid] = 1   # solid target
    arm3 = G.arm_joint_info(model,"arm3"); arm4 = G.arm_joint_info(model,"arm4")
    dofs3=[j["dadr"] for j in arm3]; dofs4=[j["dadr"] for j in arm4]
    tgt_qadr,tgt_dadr,_ = G.joint_qadr(model,"targetsat:joint")
    _,base_dadr,_ = G.joint_qadr(model,"chasersat:joint")
    e3,e4 = BC.eq_id(model,"latch3"), BC.eq_id(model,"latch4")
    model.eq_solref[e3]=[TC_WRIST,1.0]; model.eq_solref[e4]=[TC_WRIST,1.0]

    # --- initial standoff: IK to (dock - STANDOFF * approach_dir) at latch phase ---
    mujoco.mj_resetData(model,data)
    G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(LATCH_PH)))
    mujoco.mj_forward(model,data)
    dockL = G.site_world_pos(model,data,"dock_left"); dockR = G.site_world_pos(model,data,"dock_right")
    # approach dir = from dock toward the arm base (roughly -radial in xy)
    aL = (np.array([0.3,0.35,4.55]) - dockL); aL/=np.linalg.norm(aL)
    aR = (np.array([0.3,-0.35,4.55]) - dockR); aR/=np.linalg.norm(aR)
    G.ik_position(model,data,arm3,G.EE_BODIES["arm3"], dockL + STANDOFF*aL)
    G.ik_position(model,data,arm4,G.EE_BODIES["arm4"], dockR + STANDOFF*aR)
    mujoco.mj_forward(model,data)
    data.qvel[tgt_dadr+3:tgt_dadr+6] = G.SPIN_AXIS*OMEGA0

    steps=int(SIM_S*HZ); sub=int(round(1.0/HZ/model.opt.timestep))
    latched=False; peak_contact=0.0; latch_time=None
    wz_hist=[]; cf_hist=[]
    for k in range(steps):
        t=k/HZ
        wz=data.qvel[tgt_dadr+5]
        data.qfrc_applied[:]=0.0
        if not latched:
            # compliant approach WITH velocity matching: track the moving dock point's
            # position AND its tangential velocity (v_dock = omega x r), so relative
            # speed -> 0 at contact (off-axis capture needs velocity match, not damping-to-zero).
            omega_vec = data.qvel[tgt_dadr+3:tgt_dadr+6].copy()
            near=[]; relspeed=[]
            for arm_dofs,ee,dock_name in [(dofs3,G.EE_BODIES["arm3"],"dock_left"),
                                          (dofs4,G.EE_BODIES["arm4"],"dock_right")]:
                J,eepos=BC.arm_ee_jacp(model,data,ee,arm_dofs)
                dock=G.site_world_pos(model,data,dock_name)
                v_dock = np.cross(omega_vec, dock-G.TARGET_CENTER)
                eevel = J @ data.qvel[arm_dofs]
                F = KP_IMP*(dock-eepos) + KD_IMP*(v_dock-eevel)
                tj=J.T@F
                for i,dof in enumerate(arm_dofs): data.qfrc_applied[dof]+=tj[i]
                near.append(np.linalg.norm(dock-eepos)); relspeed.append(np.linalg.norm(v_dock-eevel))
            # latch on REAL contact (pad touching target) + low relative speed
            contact_now = (pad_contact_force(model,data,"pad2")>0) or (pad_contact_force(model,data,"pad3")>0)
            if (contact_now or max(near)<CONTACT_D) and max(relspeed)<LATCH_RELV:
                BC.capture_weld_relpose(model,data,e3,"tip_frame2","targetsat")
                BC.capture_weld_relpose(model,data,e4,"tip_frame3","targetsat")
                data.eq_active[e3]=1; data.eq_active[e4]=1
                latched=True; latch_time=t
        else:
            # detumble couple
            tau=np.clip(-BC.KP_DECEL*wz,-BC.TAU_MAX,BC.TAU_MAX); Fmag=tau/(2*BC.R_Y)
            for arm_dofs,ee in [(dofs3,G.EE_BODIES["arm3"]),(dofs4,G.EE_BODIES["arm4"])]:
                J,eepos=BC.arm_ee_jacp(model,data,ee,arm_dofs)
                r=eepos-G.TARGET_CENTER; r[2]=0.; rn=np.linalg.norm(r)
                if rn<1e-6: continue
                tj=J.T@(Fmag*np.cross([0,0,1.],r/rn))
                for i,dof in enumerate(arm_dofs): data.qfrc_applied[dof]+=tj[i]
        mujoco.mj_step(model,data,nstep=sub)
        cf = pad_contact_force(model,data,"pad2") + pad_contact_force(model,data,"pad3")
        peak_contact=max(peak_contact,cf)
        wz_hist.append(float(data.qvel[tgt_dadr+5])); cf_hist.append(float(cf))

    print(f"omega0={OMEGA0}, wrist_tc={TC_WRIST}")
    print(f"  latched: {latched} at t={latch_time}")
    print(f"  peak REAL contact force (pre+at latch): {peak_contact:.1f} N")
    print(f"  final omega_z: {wz_hist[-1]:.4f} rad/s  (from {OMEGA0})")
    print(f"  detumbled: {abs(wz_hist[-1])<0.03}")
    json.dump(dict(omega0=OMEGA0,latched=latched,latch_time=latch_time,
                   peak_contact_N=peak_contact,final_wz=wz_hist[-1]),
              open(os.path.join(os.path.dirname(__file__),"approach_contact.json"),"w"),indent=2)

if __name__=="__main__":
    main()
