# Figure prompt — System / method flow diagram (method only, NO results)

> Purpose: let a reviewer understand **how the controller turns sensed state into joint commands**,
> and SEE the one structural fact the paper rests on: **ω̂ enters the analytic feed-forward's aim point,
> but reaches the learned residual only through the observation vector.**
> This is a METHOD schematic — it must contain **no success rates, no crossover curve, no numbers-as-results.**
> Recommended tool: a vector editor (draw.io / Inkscape / TikZ), NOT a photo-style AI image generator —
> boxes-and-arrows need crisp typography. Below is (A) a copy-paste prompt and (B) an exact box/arrow spec.

---

## (A) One-paragraph prompt (for an AI diagram tool or an illustrator)

> "Draw a clean left-to-right engineering block diagram of a control architecture for a free-floating
> dual-arm space robot capturing a tumbling satellite. On the far left, two input groups: (1) *Chaser &
> arm state* (base pose/velocity, joint angles & rates, end-effector poses) and (2) *Target state estimate*
> containing the grasp-point position p_site, the grasp radius r, and a **noisy spin-rate estimate ω̂**
> (mark ω̂ with a small 'estimated / noisy' badge). The signal flows into three stacked layers inside a
> 'Prior-guided residual controller' box:
> **Layer 1 — Momentum Generalized-Jacobian prior**: takes the *current* grasp-point position only, outputs
> a baseline joint-velocity command; label it 'ω-free' explicitly.
> **Layer 2 — Analytic velocity feed-forward**: shifts the prior's aim point forward to
> p_aim = p_site + T·(ω̂×r); draw ω̂ flowing DIRECTLY into this box (the fragile path — highlight in warm color).
> **Layer 3 — Per-arm PPO residual δ**: a small neural-net block per side arm; ω̂ reaches it ONLY through the
> observation vector (draw ω̂→observation→residual as a separate, cooler-colored path). Add a 'two-stage gate
> (active only when tip-to-target distance d ≤ 0.20 m)' switch on the residual branch.
> A summation node combines them: a = a_GJM(p_aim) + ρ·δ (ρ a small bounded weight). The combined 12-D joint
> velocity command goes to a 'Free-floating multibody dynamics (MuJoCo)' block, which closes the loop back to
> the state inputs and drives the two arms onto the rotating grasp points.
> Use two clearly distinct arrow colors for the two ω̂ paths and a legend naming them
> 'ω̂ in control law (feed-forward)' vs 'ω̂ in observation only (residual)'. Minimal, publication-grade,
> monochrome-friendly, no numbers, no performance results."

---

## (B) Exact node / edge spec (hand to draw.io or build in TikZ)

**Inputs (left column)**
- `N1` Chaser & arm state: base pose+twist, q, q̇, EE poses
- `N2` Target estimate: p_site, r, **ω̂ (noisy)**  ← badge "from vision/range estimator"

**Controller (center, 3 stacked layers in a dashed container "Prior-guided residual controller")**
- `L1` **Momentum-GJM prior** (label **ω-FREE**): in ← p_site (current), N1 → out a_GJM (joint vel)
  - small caption: `J_g = J_m − J_b H_b⁻¹ H_bm`
- `L2` **Analytic feed-forward**: in ← **ω̂**, p_site, r → out p_aim ; caption `p_aim = p_site + T·(ω̂×r)`
  - p_aim feeds INTO L1's aim point (arrow L2→L1)
- `L3` **Per-arm PPO residual δ(o)** ×2 side arms: in ← observation `o` (which CONTAINS ω̂ via v_point=ω̂×r)
  - gate symbol on output: "active iff d ≤ 0.20 m", else δ=0
- `SUM` ⊕ node: a_GJM(p_aim) ⊕ ρ·δ → **a** ; caption `a = a_GJM(p_aim) + ρ·δ,  ρ ≤ 0.4`

**Plant / loop (right)**
- `P` **Free-floating dynamics (MuJoCo)**: in ← a (12-D joint vel) → new state → back to N1 (feedback arrow)
- `OUT` two arms reaching rotating grasp points on the tumbling target (small icon, no metrics)

**The two ω̂ paths (the whole point — make visually distinct)**
- ⚠️ Path A (warm/red, solid): `N2.ω̂ → L2 → p_aim → L1` — "ω̂ baked into the control law (fragile)"
- ✅ Path B (cool/blue, dashed): `N2.ω̂ → observation o → L3.δ` — "ω̂ enters only via observation (robust)"
- Legend box names both paths. (No claim about which wins — that's the results section; here we only show *structure*.)

**Optional training inset (small, bottom strip) — still method, not results**
`BC warm-start (clone feed-forward)` → `Stabilized PPO (KL early-stop, low LR)` → `Domain randomization over ω-noise`
as three chained boxes with a single arrow; no curves, no scores.

---

### Caption draft (method-only)
> **Fig. 2.** Three-layer prior-guided residual control architecture for free-floating dual-arm tumbling
> capture. A momentum generalized-Jacobian prior (Layer 1) is ω-free and produces the baseline joint-velocity
> command; an analytic velocity feed-forward (Layer 2) advances the aim point using the estimated spin rate ω̂;
> a per-arm PPO residual (Layer 3), gated to the near field (d ≤ 0.20 m), refines timing and velocity matching.
> The estimated spin rate ω̂ enters the control law directly through the feed-forward aim point (red path) but
> reaches the residual only through the observation vector (blue path); this structural asymmetry is the
> subject of the robustness analysis in Section [Results]. Inputs close the loop through the free-floating
> multibody dynamics. (Architecture only; no performance data shown.)
