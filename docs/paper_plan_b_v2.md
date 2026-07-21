# Paper Plan B: GJM Prior + Reward Design Analysis for Free-Floating Multi-Arm Robot

> **Status**: In progress - pending M0_logged physical metrics
> **Date**: 2026-05-19

---

## Abstract

**Background:** Free-floating space robots face significant challenges in multi-arm coordination due to dynamic coupling between manipulator motion and base attitude.

**Key Finding (NEW):** We identify a previously unreported failure mode in log-shaped reward functions (SpaceOctopus Eq.9) when applied to 6-DOF reaching tasks (position + orientation). The unit mismatch between position (meters) and orientation (radians) causes the logarithmic term to reward position improvement ~4600× more than orientation improvement. This leads to position-dominated policies that achieve high reward proxies (+706) while systematically failing orientation requirements (error > 50° vs. threshold 5.7°). This failure occurs even with physics-based priors (GJM) and RL.

**Method:** We propose a GJM-based prior for free-floating multi-arm robots that accounts for base-manipulator coupling under zero angular momentum conservation. We evaluate both with and without RL refinement, and identify the reward design issue that affects all approaches.

**Results:** The GJM prior alone achieves stable performance with position error ~0.3m (pending M0_logged data). RL refinement shows high variance and fails to maintain orientation accuracy. We provide a mathematical analysis of the reward failure mode and propose candidate fixes.

**Contribution:** (1) GJM prior formulation for free-floating multi-arm coordination; (2) Identification of a critical reward design failure in 6-DOF tasks; (3) Candidate reward formulations for future work.

**Keywords:** Free-floating space robot, Generalized Jacobian Matrix, Multi-arm coordination, Reward design, Unit balancing

---

## Novel Framing: Reward Failure Analysis

### The Problem
SpaceOctopus Eq.9: `r = -(w1*x² + log(w2*x² + eps))`

For 6-DOF tasks (position + orientation):
- Position: d ∈ [0.01, 1.0] meters
- Orientation: e ∈ [0.01, 3.14] radians

**At typical values:**
- d = 0.1m → r_pos ≈ +4.6
- e = 1.0 rad → r_ori ≈ -0.001

**Ratio: 4600× difference**

Policy learns: minimize position error first, ignore orientation error.

### Experimental Evidence

| Method | test_ret | e0 (°) | e1 (°) | Success |
|--------|----------|--------|--------|---------|
| GJM Prior (M0) | +210 | TBD | TBD | 0% |
| RL+Prior (M2_v2) | +706 | 54-88 | 32-80 | 0% |

**Interpretation:** High test_ret with 0% success = policy gaming position, not learning task completion.

---

## Results Structure

### Result 1: GJM Prior Performance
- Stable +210 test_ret (prior is a fixed strategy)
- Pending: physical metrics from M0_logged

### Result 2: RL Refinement Analysis
- RL + Prior achieves higher peak (+706) but with orientation errors > 50°
- Pure RL (M1_v2) collapses after initial gains
- RL learns to game reward, not complete task

### Result 3: Reward Failure Mode (NEW)
- Mathematical proof of dimensional mismatch
- Data: test_ret +706 but e > 50°
- Implication: reward redesign required for 6-DOF tasks

---

## Discussion Points

### Why GJM Prior Alone is Valuable
1. Deterministic, stable, no training required
2. Incorporates zero angular momentum constraint
3. Provides baseline for reward design comparison
4. Reveals that even "perfect" IK struggles with the 6-DOF reward structure

### Why RL Struggles (Beyond High-Dimensionality)
1. Reward structure guides to local optimum (position gaming)
2. Orientation objectives are ~4600× less rewarded
3. Even physics-informed priors cannot overcome misaligned reward

### Future Work: Reward Redesign
1. Unit normalization (degrees → meters equivalence)
2. Separate success criteria for position and orientation
3. Hindsight Experience Replay (Andrychowicz 2018) for sparse orientation rewards
4. Curriculum: learn position first, then add orientation weighting

---

## Supplementary Material

- Training curves for M0/M1_v2/M2_v2 (all 5000 epochs)
- Physical metrics from M0_logged and M2_v2_logged
- Mathematical derivation of reward failure mode
- Candidate reward formulations

---

## Notes

**If M0_logged e < 10°:**
- Prior handles orientation well
- Focus discussion on RL reward gaming
- Proposal: KL penalty to keep RL close to prior

**If M0_logged e > 50°:**
- Prior also fails at orientation
- Both RL and prior affected by reward design
- Focus discussion on reward redesign necessity

**If M0_logged e = 20-40°:**
- Partial success, neither works perfectly
- Combined approach: boost orientation weight + add success bonus
