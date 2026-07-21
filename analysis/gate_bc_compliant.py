#!/usr/bin/env python3
"""
Gate B/C follow-up: compliant-wrist sweep.

The rigid weld (Gate B/C) showed latch impact force up to ~538 N at omega0=0.5.
A spring-damper wrist is meant to absorb that. Here we approximate wrist compliance
by SOFTENING the weld constraint (mjModel.eq_solref time-constant): larger time-const
= softer coupling = more impact absorbed, but potentially larger settle sweep.

Sweeps softness at the worst case omega0=0.5 and reports the trade-off:
  peak latch force  vs  detumble stop-sweep (must stay within ~40 deg follow budget).

NOTE ON FIDELITY: eq_solref softening is a proxy for a compliant wrist, not an explicit
K=900 N/m / C=6 Ns/m spring body. It answers the qualitative question ("does compliance
cut the impact, and how much") and bounds the softness needed. An explicit compliant DOF
in the arm XML is the follow-up for quantitative K/C.
"""
import os, json
import numpy as np
import mujoco
import gate_a_reachability as G
import gate_bc_dynamics as BC

OMEGA0 = 0.5
# weld solref time-constants: 0.01 = stiff (default), larger = softer/compliant
SOFTNESS = [0.01, 0.02, 0.04, 0.08, 0.15]

def main():
    model, data = G.load()
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "targetsat_body")
    model.geom_contype[gid] = 0; model.geom_conaffinity[gid] = 0
    arm3 = G.arm_joint_info(model, "arm3"); arm4 = G.arm_joint_info(model, "arm4")
    dofs3 = [j["dadr"] for j in arm3]; dofs4 = [j["dadr"] for j in arm4]
    tgt_qadr, tgt_dadr, _ = G.joint_qadr(model, "targetsat:joint")
    _, base_dadr, _ = G.joint_qadr(model, "chasersat:joint")
    e3, e4 = BC.eq_id(model,"latch3"), BC.eq_id(model,"latch4")

    print(f"omega0={OMEGA0}  (rigid weld peak was ~538 N / 303 Nm)")
    print(f"{'solref_tc':>10} {'peakF_N':>9} {'settleF_N':>10} {'peakT_Nm':>9} "
          f"{'stop_deg':>9} {'resid_w':>8} {'base_w':>8}")
    rows = []
    for tc in SOFTNESS:
        model.eq_solref[e3] = [tc, 1.0]
        model.eq_solref[e4] = [tc, 1.0]
        r = BC.run(model, data, arm3, arm4, dofs3, dofs4,
                   tgt_dadr, tgt_qadr, base_dadr, OMEGA0, BC.LATCH_PHASE)
        r["solref_tc"] = tc
        rows.append(r)
        print(f"{tc:10.3f} {r['peak_latch_force_N']:9.1f} {r['settle_latch_force_N']:10.2f} "
              f"{r['peak_latch_torque_Nm']:9.1f} {r['stop_sweep_deg']:9.1f} "
              f"{r['residual_omega']:8.4f} {r['peak_base_spin']:8.4f}")

    # find softest that still stops within budget
    good = [r for r in rows if r["stop_sweep_deg"] < 40 and r["residual_omega"] < 0.03]
    if good:
        best = min(good, key=lambda r: r["peak_latch_force_N"])
        f0 = rows[0]["peak_latch_force_N"]
        print(f"\n[best] solref_tc={best['solref_tc']}: peakF {f0:.0f} -> "
              f"{best['peak_latch_force_N']:.0f} N "
              f"({100*(1-best['peak_latch_force_N']/f0):.0f}% impact cut), "
              f"stop={best['stop_sweep_deg']:.1f} deg")
    with open(os.path.join(os.path.dirname(__file__),"gate_bc_compliant.json"),"w") as f:
        json.dump(rows, f, indent=2)
    print("[done] wrote gate_bc_compliant.json")

if __name__ == "__main__":
    main()
