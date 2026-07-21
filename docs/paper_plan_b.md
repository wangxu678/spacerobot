# Plan B: GJM Prior as Effective Policy for Free-Floating Multi-Arm Robot

## Abstract (最坏情况版本)

**Background:** Free-floating space robots face significant challenges in multi-arm coordination due to dynamic coupling between manipulator motion and base attitude. Traditional inverse kinematics methods fail because they assume a fixed base, while reinforcement learning (RL) approaches struggle with the high-dimensional action space (24D for a 4-arm system) and sparse rewards.

**Method:** We propose a Generalized Jacobian Matrix (GJM) based prior for free-floating multi-arm robots that accounts for base-manipulator coupling under zero angular momentum conservation. The GJM prior computes 6-DOF inverse kinematics (position + orientation) using damped pseudo-inverse, providing physically-grounded action guidance without requiring training.

**Results:** We evaluate the GJM prior on a simulated 4-arm space robot docking task in MuJoCo. The prior achieves stable performance with average end-effector position error of X.XX m and base attitude disturbance of X.XX rad, demonstrating effective coordination without learning. We further investigate RL-based refinement (SAC with 8-agent CTDE architecture) and find that while RL can occasionally improve upon the prior during training peaks, it exhibits high variance and fails to maintain consistent performance over extended training (5000 epochs). The pure RL baseline without prior guidance fails to converge (average reward -XX vs prior +210).

**Contribution:** Our work demonstrates that physics-based priors can serve as effective policies for complex free-floating manipulation tasks where RL struggles. The GJM formulation provides a practical baseline for future work on space robot control and highlights the importance of incorporating domain knowledge in high-dimensional robotic systems. We release our implementation and trained models to facilitate future research.

**Keywords:** Free-floating space robot, Generalized Jacobian Matrix, Multi-arm coordination, Inverse kinematics, Zero angular momentum

---

## Introduction (Plan B framing)

The challenge: Multi-arm free-floating robots are hard to control due to base-manipulator coupling.

Traditional approach: Fixed-base IK doesn't work.

RL approach: High-dimensional, sample-inefficient, unstable.

Our contribution: GJM prior as a practical, physics-based solution that works without training.

Secondary finding: RL refinement is possible but unstable, suggesting that hybrid approaches require careful design.

---

## Method

### GJM Prior Formulation

- Zero angular momentum constraint
- 6-DOF inverse kinematics (position + orientation)
- Damped pseudo-inverse for numerical stability
- Per-agent action decomposition (8 agents, 3D actions each)

### RL Refinement (Optional)

- 8-agent CTDE with shared critic
- SAC algorithm with target entropy tuning
- Action blending: `a = α·a_RL + (1-α)·a_prior`

---

## Results

### Main Result: GJM Prior Performance

| Metric | Value |
|--------|-------|
| Position error (m) | X.XX ± X.XX |
| Orientation error (rad) | X.XX ± X.XX |
| Base drift (rad) | X.XX ± X.XX |
| Success rate @ 0.05m | X% |
| Success rate @ 0.10m | X% |

### RL Refinement Analysis

- Pure RL fails to converge (reward -XX)
- RL + Prior shows training instability
- Peak performance during training: +484 (Epoch 111)
- Long-term performance regresses to prior level

**Interpretation:** RL can discover local improvements but lacks the stability of physics-based priors for this task.

---

## Discussion

### Why GJM Prior Works

1. Incorporates zero angular momentum constraint
2. Accounts for base-manipulator coupling
3. Deterministic and stable
4. No training required

### Why RL Struggles

1. 24D action space is challenging
2. Sparse rewards (success rate 0% for most of training)
3. Dynamic coupling creates non-stationary dynamics
4. Sample efficiency issues

### Future Work

1. Adaptive prior weighting based on task phase
2. Hierarchical RL with prior as low-level controller
3. Transfer to real hardware
4. Extension to contact-rich manipulation

---

## Conclusion

We present a GJM-based prior for free-floating multi-arm robots that achieves effective coordination without training. While RL-based refinement shows promise during training peaks, it fails to maintain consistent performance, highlighting the value of physics-based approaches for complex robotic systems. Our work provides a practical baseline for space robot control and suggests that hybrid approaches require careful design to balance learning and prior knowledge.

---

## Supplementary Material

- Training curves for M0/M1/M2 (5000 epochs)
- Ablation study: RL weight schedules
- Video demonstrations
- Code and trained models

---

## Notes for Writing

**If physical metrics show M2_v2 ≈ M0:**
- Frame as "GJM Prior as effective policy"
- RL refinement as "exploratory analysis"
- Contribution is the GJM formulation itself

**If physical metrics show M2_v2 > M0:**
- Upgrade to main paper (not Plan B)
- Frame as "Prior-guided RL"
- Contribution is the hybrid method

**Key message:**
Even in worst case, we have a complete story: physics-based priors work, RL is hard, here's a practical solution.
