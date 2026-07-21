#!/usr/bin/env python3
"""Render the latch + compliant force-couple detumble to an mp4 for visual sanity check."""
import os, numpy as np, mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

OMEGA0, TC, LATCH = 0.3, 0.08, BC.LATCH_PHASE
FPS, SECONDS, W, H = 30, 8, 640, 480

def main():
    model, data = G.load()
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
    model.geom_contype[gid] = 0; model.geom_conaffinity[gid] = 0
    arm3 = G.arm_joint_info(model,"arm3"); arm4 = G.arm_joint_info(model,"arm4")
    dofs3=[j["dadr"] for j in arm3]; dofs4=[j["dadr"] for j in arm4]
    tgt_qadr, tgt_dadr, _ = G.joint_qadr(model,"targetsat:joint")
    e3,e4 = BC.eq_id(model,"latch3"), BC.eq_id(model,"latch4")
    model.eq_solref[e3]=[TC,1.0]; model.eq_solref[e4]=[TC,1.0]

    mujoco.mj_resetData(model,data)
    G.set_target_pose(model,data,G.TARGET_CENTER,G.quat_about_axis(G.SPIN_AXIS,np.radians(LATCH)))
    mujoco.mj_forward(model,data)
    G.ik_position(model,data,arm3,G.EE_BODIES["arm3"],G.site_world_pos(model,data,"dock_left"))
    G.ik_position(model,data,arm4,G.EE_BODIES["arm4"],G.site_world_pos(model,data,"dock_right"))
    mujoco.mj_forward(model,data)
    data.qvel[tgt_dadr+3:tgt_dadr+6]=G.SPIN_AXIS*OMEGA0
    BC.capture_weld_relpose(model,data,e3,"tip_frame2","targetsat")
    BC.capture_weld_relpose(model,data,e4,"tip_frame3","targetsat")
    data.eq_active[e3]=1; data.eq_active[e4]=1
    mujoco.mj_forward(model,data)

    ren = mujoco.Renderer(model, height=H, width=W)
    cam = "cam_top_view"
    frames=[]
    total=int(SECONDS*FPS); sub=int(round(1.0/FPS/model.opt.timestep))
    for f in range(total):
        wz=data.qvel[tgt_dadr+5]
        tau=np.clip(-BC.KP_DECEL*wz,-BC.TAU_MAX,BC.TAU_MAX); Fmag=tau/(2*BC.R_Y)
        data.qfrc_applied[:]=0.0
        for arm_dofs,ee in [(dofs3,G.EE_BODIES["arm3"]),(dofs4,G.EE_BODIES["arm4"])]:
            J,eepos=BC.arm_ee_jacp(model,data,ee,arm_dofs)
            r=eepos-G.TARGET_CENTER; r[2]=0.0; rn=np.linalg.norm(r)
            if rn<1e-6: continue
            that=np.cross([0,0,1.0],r/rn)
            tj=J.T@(Fmag*that)
            for i,dof in enumerate(arm_dofs): data.qfrc_applied[dof]+=tj[i]
        mujoco.mj_step(model,data,nstep=sub)
        ren.update_scene(data, camera=cam)
        frames.append(ren.render())
    out=os.path.join(os.path.dirname(__file__),"detumble.mp4")
    try:
        import imageio.v2 as imageio
        imageio.mimsave(out, frames, fps=FPS, macro_block_size=None)
        print(f"[done] wrote {out} ({len(frames)} frames)")
    except Exception as ex:
        import numpy as _np
        _np.save(out.replace(".mp4","_frames.npy"), _np.array(frames[::10]))
        print(f"[warn] imageio failed ({ex}); saved subsampled frames .npy")

if __name__=="__main__":
    main()
