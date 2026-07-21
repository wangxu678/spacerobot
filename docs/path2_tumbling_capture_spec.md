# Path 2 build spec — multi-arm synchronized capture of a tumbling target

> Goal: a task where the reactive GJM prior is genuinely insufficient and a learned
> residual adds value. Gate PASSED (2026-06-03): prior sustained-tracking drops
> 94%→12% as tumble 5→40°/s; sync relative-velocity ≥ point speed → real RL headroom.
> Build ATTENDED (smoke-test each step); do NOT fire-and-forget.

## Task definition
- Target satellite tumbles about an axis at ω (sample ω ∈ [10,30]°/s per episode).
- Grab points fixed on the target surface → ride circular arcs as it tumbles.
- Arm must SYNCHRONIZE with a grab point during its reachable window: minimize
  (a) position error d_i and (b) relative velocity ‖v_EE − v_point‖ at closest approach.
- NO 360° tracking (avoids unreachable far side); NO contact physics needed
  (score sync quality kinematically).

## Required code changes (in order, smoke-test each)
1. **Tumbling goals** (rollout + eval): each step rotate goals about target center by
   θ=ω·t. Either (a) actually spin the targetsat freejoint (set qvel angular) and read
   its surface points, or (b) rotate goal coords kinematically (proxy, simpler). Start (b).
2. **Obs augmentation (CRITICAL)**: append per-arm grab-point velocity v_point = ω×r
   (3 dims) → ArmActor input 28→31. Without this the residual cannot anticipate.
   - Touch points: ArmActor(28→31); rollout per-arm obs build; EVAL per-arm obs build;
     UPDATE per-arm obs build (currently rebuilt from global obs via split_obs — must
     store augmented per-arm obs, or store ω in global obs and recompute v_point).
3. **Sync reward**: add −‖v_EE − v_point‖² term (dense, error-space). Keep position term.
4. **Residual**: error-space (input includes d and v_point); PPO (debugged); reward_scale on.
5. **Metric/eval**: relative velocity + position error at closest approach, prior vs prior+RL,
   vs ω. Multi-seed.

## Robot complexity
- FIRST attempt: dual-arm (arms 0,1) for tractability (still "multi-arm" vs Zhang single).
- Extend to 4-arm once dual works.

## Success criterion for "Path 2 worked"
- prior+RL relative velocity at grasp clearly < prior-only, multi-seed, at ω where prior
  syncs poorly (≥20°/s). Then RL is a genuine positive contribution.

## Risk (honest)
- Feedback prior is robust; residual must learn true feedforward. May only partially help.
- Weeks of work; build attended, evaluate at each milestone.
