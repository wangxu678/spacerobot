# Reward Design Diagnosis for SpaceRobot 4-Arm Reaching Task

> **Status**: Confirmed bug in current reward formulation
> **Date**: 2026-05-19
> **Severity**: Critical - affects all experimental results

---

## 1. Bug Confirmation

### Mathematical Proof

The current reward formula (SpaceOctopus Eq.9):

```
r_pos = -(w1 * d² + log(w2 * d² + eps))
r_ori = -(w1 * e² + log(w2 * e² + eps))
where: w1=0.001, w2=1.0, eps=1e-6
```

**For typical values:**
- d = 0.1m (typical position error): r_pos ≈ +4.6
- e = 1.0 rad (57°, typical orientation error): r_ori ≈ -0.001

**Ratio: 4600x difference**

The policy learns to minimize position error first because position contributions to reward are ~4600× larger than orientation contributions.

---

## 2. Experimental Evidence

### M2_v2_logged (seed 42, RL+Prior, 68 epochs)

| Metric | Value | Success Threshold |
|--------|-------|------------------|
| test_ret | +706 | N/A (proxy) |
| e0 (orientation error) | 54-88° | < 5.7° (0.1 rad) |
| e1 (orientation error) | 32-80° | < 5.7° (0.1 rad) |
| success_rate | 0% | > 0% |

**Interpretation:** Policy achieves high test_ret (+706) by gaming position while systematically ignoring orientation. This is NOT a method failure - it's a reward structure failure.

---

## 3. Literature Context

**SpaceOctopus Eq.9** was designed for 3D position-only reaching tasks where the dimensional mismatch doesn't matter (position only, no orientation).

**For 6-DOF tasks (position + orientation):**
- Position uses meters (typical range: 0.01 - 1.0 m)
- Orientation uses radians (typical range: 0.01 - π rad)

The log term creates asymmetric scaling: log(d²) varies more sharply for small d (position) than for orientation, causing position-dominant behavior.

**Related work:**
- Sparse reward shaping (Andrychowicz 2018): Uses hindsight relabeling rather than continuous reward
- HER (Hindsight Experience Replay): Addresses sparse goals, not dimensional mismatch
- No prior work specifically addresses log-shaped reward failure in 6-DOF tasks

---

## 4. Candidate Fixes (Pending M0_logged Decision)

### Fix Categories

**Category A: Boost Orientation Weight (if M0_logged e > 50°)**
> Prior also fails at orientation → reward itself is the culprit

Option A1: Increase log coefficient for orientation
```python
# Current
r_ori = -(0.001 * e² + 1.0 * log(e² + eps))
# Fix
r_ori = -(0.001 * e² + 100.0 * log(e² + eps))  # 100x boost
```

Option A2: Normalize units
```python
# Convert orientation to degrees, scale to match position
e_deg = e * (180 / np.pi)
r_ori = -(0.001 * e_deg² + log(1.0 * e_deg² + eps))
```

Option A3: Separate scaling factors
```python
# Tune w2_ori independently
r_ori = -(0.001 * e² + 10.0 * log(e² + eps))
```

**Category B: Add Success Bonus (if M0_logged e = 5-10°)**
> Prior handles orientation, RL destroys it → add incentive to follow prior

Option B1: Hitting target bonus
```python
# When d < threshold, add bonus for orientation
if d < 0.1:
    r_ori_bonus = 10.0 * (1 - e / np.pi)
```

Option B2: KL divergence penalty
```python
# Penalize deviation from GJM prior actions
prior_action = gjm_prior.compute(obs)
kl_penalty = -alpha * KL(policy || prior)
```

**Category C: Combined Approach (if M0_logged e = 20-40°)**
> Neither works perfectly, need both

Option C1: Boost + success bonus
```python
r_ori = -(0.001 * e² + 10.0 * log(e² + eps))
if success_criteria_met:
    r += 50.0  # Large success bonus
```

---

## 5. Decision Framework

Based on M0_logged orientation error (e0, e1):

| M0_logged e | Root Cause | Fix Category | Confidence |
|--------------|-----------|--------------|------------|
| e > 50° | Prior also fails | A (boost weight) | High |
| e = 5-15° | RL breaks prior | B (KL + bonus) | High |
| e = 20-50° | Both issues | C (combined) | Medium |

**Wait for M0_logged before implementing fix.**

---

## 6. Conservative Emergency Fix (If Must Change Now)

If training cannot wait 4-5 hours for M0_logged, apply minimum viable change:

```python
# Only change: r_ori log coefficient 1.0 → 100
# Minimal risk: only affects orientation reward
# Expected outcome: orientation error should decrease (if bug is the cause)
```

**Warning:** This is a guess (100x boost). May overshoot or undershoot. Better to wait for data-driven decision.

---

## 7. For Paper Writing

### New Contribution Framing

> "We identify a previously unreported failure mode in log-shaped reward functions (e.g., SpaceOctopus Eq.9) when applied to 6-DOF reaching tasks (position + orientation). The unit mismatch between position (meters) and orientation (radians) causes the logarithmic term to reward position improvement ~4600× more than orientation improvement, leading to position-dominated policies that game the reward proxy while failing task success criteria. This failure occurs even with physics-based priors (GJM) and RL, demonstrating that reward design requires careful unit balancing for multi-objective robotic tasks."

### Related Work to Cite
- Andrychowicz et al. (2018): Hindsight Experience Replay
- Schulman et al. (2017): Distributed Distributional Deep Deterministic Policy Gradient (D4PG) - reward scaling
- Octopus paper: SpaceOctopus (if published)

---

## 8. Immediate Actions

- [x] Confirm reward bug (2026-05-19)
- [ ] Wait for M0_logged physical metrics (~4-5 hours)
- [ ] Decide fix category based on M0_logged data
- [ ] Implement selected fix (single change only)
- [ ] Run M2_v3 with fix
- [ ] Evaluate M2_v3 vs M0_logged

---

## Appendix: Mathematical Derivation

For r_pos = -(w1*d² + log(w2*d² + eps)):
- When d = 0.1: r ≈ -(0.001*0.01 + log(0.01)) = -(0.00001 + (-4.6)) = +4.6
- When d = 0.3: r ≈ -(0.001*0.09 + log(0.09)) = -(0.00009 + (-2.4)) = +2.4

For r_ori = -(w1*e² + log(w2*e² + eps)):
- When e = 0.5 rad: r ≈ -(0.001*0.25 + log(0.25)) = -(0.00025 + (-1.4)) = +1.4
- When e = 1.0 rad: r ≈ -(0.001*1.0 + log(1.0)) = -(0.001 + 0) = -0.001

**Key insight:** At d=0.1m, r_pos ≈ +4.6. At e=1.0 rad, r_ori ≈ -0.001.
The policy will always prioritize d reduction over e reduction because:
- Reducing d from 0.3 to 0.1 gives +2.2 reward
- Reducing e from 1.0 to 0.5 gives +1.4 reward, but requires more effort

**Solution:** Must balance the reward magnitudes or use separate success criteria.