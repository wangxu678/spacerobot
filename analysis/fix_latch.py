#!/usr/bin/env python3
"""Patch phase1_magnetic.py latch logic for intermittent magnetic contact."""
s=open("phase1_magnetic.py").read()

old="""        mag_on = False
        if not latched:
            plate_center = tcenter + Rt@dock_T                        # plate world position (from dock offset)
            pad_to_plate = plate_center - eepos
            dist = np.linalg.norm(pad_to_plate)
            if cf > 0.5:                                                # magnetic force ONLY after real contact
                direction = pad_to_plate / max(dist, 1e-6)
                F_mag = MAG_FORCE * direction                          # attractive toward plate
                tj_mag = J.T @ F_mag
                for i, dof in enumerate(dofs3):
                    data.qfrc_applied[dof] += tj_mag[i]
                data.qfrc_applied[tgt_dadr:tgt_dadr+3] -= F_mag
                mag_on = True
            # latch: sustained contact force above threshold
            run_c = run_c+1.0/HZ if cf>F_LATCH else 0.0
            if run_c >= MAG_SUSTAIN:
                dk=G.site_world_pos(model,data,"dock_left"); ee=G.body_world_pos(model,data,"tip_frame2")
                tang=np.cross([0,0,1.],dk-tcenter); tang/=np.linalg.norm(tang)
                slide=abs(np.dot(ee-dk,tang))
                vmis_latch=np.linalg.norm(np.cross(omega,dk-tcenter)-J@data.qvel[dofs3])
                latched=True; latch_t=t
        if not mag_on:
            run_c = 0.0"""

new="""        mag_on = False
        # --- MAGNETIC CAPTURE ---
        # Magnetic+friction contact is intermittent (stick-slip on spinning surface).
        # Declare capture on FIRST real contact spike, then keep magnetic pull active
        # to let friction detumble the target (no sustained-contact threshold needed).
        if not latched and cf > F_MAG_ON:
            dk=G.site_world_pos(model,data,"dock_left"); ee=G.body_world_pos(model,data,"tip_frame2")
            tang=np.cross([0,0,1.],dk-tcenter); tang/=np.linalg.norm(tang)
            slide=abs(np.dot(ee-dk,tang))
            vmis_latch=np.linalg.norm(np.cross(omega,dk-tcenter)-J@data.qvel[dofs3])
            latched=True; latch_t=t
        if latched:
            # keep magnetic attraction pulling pad toward plate, continuously
            plate_center = tcenter + Rt@dock_T
            pad_to_plate = plate_center - eepos
            dist = np.linalg.norm(pad_to_plate)
            direction = pad_to_plate / max(dist, 1e-6)
            F_mag = MAG_FORCE * direction
            tj_mag = J.T @ F_mag
            for i, dof in enumerate(dofs3):
                data.qfrc_applied[dof] += tj_mag[i]
            data.qfrc_applied[tgt_dadr:tgt_dadr+3] -= F_mag"""

assert old in s, "old string not found - file may have changed"
s=s.replace(old, new)
open("phase1_magnetic.py","w").write(s)
print("patched latch for intermittent magnetic contact")
