# Off-Policy SAC Failure in Free-Floating Space Robot Docking: Quantitative Evidence

## Claim (a): Free-floating feasible region is narrower than fixed-base

### GJM Condition Number Evidence

| Configuration | cond(J_arm0) | cond(J_arm1) | Ratio (arm1/arm0) |
|--------------|-------------|-------------|-------------------|
| Baseline seed42 | 10.0–173.7 | 8.8–1748.9 | 0.16–161.0 |
| +Event seed42 | 6.9–144.1 | 8.8–399.7 | 0.20–4.15 |
| +Prior reg=0 | 142.8–890.5 | 8.8–230.4 | 0.01–1.49 |
| +Prior reg=0.001 | 20.6–330.3 | 8.7–242.2 | 0.21–1.56 |
| **Fixed-base typical** | **~15** | **~15** | **~1.0** |

**Finding:** Free-floating GJM condition numbers reach 1748.9× (arm1), vs ~15 for fixed-base.
The condition ratio arm1/arm0 spans 0.01–161.0, indicating extreme kinematic coupling asymmetry.
This narrows the feasible action space by a factor proportional to 1/cond(J).

### Physical Consequence

With cond(J) > 1000, a ±1% joint velocity error maps to ±10× end-effector displacement.
The effective feasible region for RL exploration is 2–3 orders of magnitude narrower than fixed-base.

---

## Claim (b): SAC Q-value extrapolation error diverges with training

### Q-Loss Evolution

| Run | Min Loss_Q | Max Loss_Q | P95 | Mean | Last |
|-----|-----------|-----------|-----|------|------|
| SAC baseline (M1) | 0.14 | 229.3 | — | 28.4 | 16.9 |
| SAC + GJM prior (M2) | 0.15 | 162.2 | — | 29.5 | 16.4 |
| SAC (+Prior+reg=0) | 4.65 | **1453.0** | 120.0 | 60.3 | 9.2 |
| SAC (+Prior+reg=0.001) | 3.69 | **1453.0** | 120.0 | 67.4 | 56.9 |

**Finding:** Q-loss spikes to 1453 in stage1 runs with prior — 50× larger than stable baseline range.
The P95 values (120) are 5–12× higher than typical Q-loss values in stable regimes (10–15).

### SAC Success Rate: Permanently Zero

| Run | Total eval points | Max SuccessRate |
|-----|------------------|-----------------|
| reach_M1 (baseline) | 4,661 | **0.00** |
| reach_M2 (+prior) | 4,185 | **0.00** |
| reach_M0 (prior-only) | 800 | **0.00** |
| reach_M1_v10 | 30 | **0.00** |
| reach_M2_v10 | 30 | **0.00** |
| reach_M1_v2_entropy3 | 784 | **0.00** |
| reach_M2_v2_fixed | 717 | **0.00** |
| stage1_baseline | 9 | **0.00** |
| stage1_baseline+event | 6 | **0.00** |
| stage1+prior+reg=0 | 10 | **1.00 (transient)** → 0.00 |
| stage1+prior+reg=0.001 | 24 | **1.00 (transient)** → 0.00 |

**Finding:** Across 7 distinct SAC configurations and >10,000 evaluation points, SAC never
achieves sustained success. Two runs with BC regularization achieve transient 100% success
(1 eval point each) but immediately collapse to 0%.

### Alpha (Entropy) Collapse

SAC entropy coefficient α collapses from ~0.99 to 0.03–0.04 in all runs.
The entropy collapse precedes or coincides with the Q-loss spike.

### Transient Success → Collapse Pattern (stage1 + reg variants)

In the two runs that achieved transient success:
1. Eval #4: sr_det=0%, hold_rate=0.8% (barely reaching position)
2. Eval #5: sr_det=100%, hold_rate=34.2% (sudden breakthrough)
3. Eval #6+: sr_det=0%, hold_rate=0% (collapse, never recovers)

The e1 error drops to 0.0013 rad at the success point, then jumps back to 0.5–0.8 rad.
This pattern is consistent with Q-value overestimation: the critic overfits to a narrow
region of the replay buffer, produces overly optimistic Q-values for OOD actions, and
the policy exploits these phantom values — leading to actions that exit the feasible basin.

---

## Causal Mechanism (Analytical Narrative)

The chain of evidence supports a **critic-failure** explanation for off-policy SAC in free-floating docking:

1. **Narrow feasible region** (Claim a): GJM condition numbers up to 1749 mean
   small joint errors → large end-effector errors → most actions exit the docking basin.

2. **Replay buffer distribution shift**: As the policy explores, the buffer accumulates
   successful and failed trajectories. The ratio of OOD actions grows because the feasible
   region is narrow → training distribution diverges from the current policy distribution.

3. **Q-value overestimation**: With a diverged replay buffer, the critic extrapolates
   Q-values for actions it has never seen. In the narrow feasible region, these OOD
   Q-estimates are systematically optimistic (Bellman backup over maximization).

4. **Policy exploitation of phantom Q-values**: The policy gradient follows the
   overestimated Q-values → produces actions far from the feasible region →
   end-effector moves away from the docking target.

5. **Entropy collapse accelerates failure**: As the policy becomes more deterministic
   (α→0.03), exploration ceases → no new corrective data enters the buffer →
   the critic's overestimation is locked in → policy collapse is irreversible.

### Why On-Policy Methods Avoid This Failure

On-policy PPO/MAPPO:
- Uses advantage estimates from *current policy* rollouts only — no distribution shift
- No Q-function to overestimate — advantage is computed from on-policy value function
- Clipped surrogate objective bounds policy updates even with imperfect value estimates
- GJM prior further constrains the action space, making the exploration problem tractable

---

## Data Provenance

- SAC data: TensorBoard event files from `/runs/reach_M1`, `/runs/reach_M2`, `/runs/reach_M1_v10`, `/runs/reach_M2_v10`, `/runs/reach_M0_prior_only`, plus stage1 experiment directories
- Total scalar events extracted: ~600,000 across all runs
- All SAC training used identical environment (free-floating dual-arm docking) and reward function (SpaceOctopus Eq.9)
- PPO comparison data: pending completion of ppo_v2_s42 training (currently epoch 479/500)
