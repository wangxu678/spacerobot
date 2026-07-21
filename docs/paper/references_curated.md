# Curated references for the Acta paper (selected from Elicit library)

> Selection rule: only papers that fill a concrete citation slot in our outline, with a real DOI.
> `[NN]` = row index in `analysis/Elicit - ...xlsx` (Data sheet). Verify each DOI when building the .bib.
> Three anchor PDFs in the repo are NOT in the Elicit set — keep them too (marked ★REPO).

---

## §1 Motivation — OOS / debris / *satellites tumble*
| key | ref | DOI | role |
|---|---|---|---|
| [74] | Flores-Abad, Ma, Pham — A Review of Robotics Technologies for On-Orbit Services (2013/14) | 10.21236/ada576377 | OOS need, non-coop challenge |
| [85] | Ma, Jiang, Liu, Xie — Advances in Space Robots for On-Orbit Servicing: A Comprehensive Review (2023, Adv. Intell. Syst.) | 10.1002/aisy.202200397 | recent OOS review |
| **[84]** | Binz, Davis, Kelm, Moore — Optical Survey of the Tumble Rates of Retired GEO Satellites (2014) | — | ⭐ hard stat: defunct sats tumble → justifies "tumbling target" |
| [21] | Fallahiarezoodar, Zhu — Review of Autonomous Space Robotic Manipulators for OOS/ADR (2025) | 10.34133/space.0291 | optional recent breadth |

## §1 + §5 — ⭐ ω is ESTIMATED with noise (load-bearing premise)
| key | ref | DOI | role |
|---|---|---|---|
| **[31]** | Aghili — Prediction & Motion-Planning for Capturing Free-Floating Tumbling Objects with Uncertain Dynamics (2012, IEEE T-RO) | 10.1109/TRO.2011.2179581 | KF estimate of tumbling state from noisy data |
| **[8]** | Peng, Xu, Pan, Yan, Liang — Dual-arm coordinated capturing of an unknown tumbling target based on efficient parameters estimation (2019, **Acta Astronautica**) | 10.1016/J.ACTAASTRO.2019.03.008 | ⭐ Acta + dual-arm + estimation (perfect venue fit) |
| **[30]** | Kaki, Akella — Kinematic Batch Estimator for Angular Velocity and Associated Uncertainty (2024, JGCD) | 10.2514/1.g007688 | ⭐ ω estimate **with explicit uncertainty** |
| [7] | Lampariello et al. — Tracking Control for Grasping a Tumbling Satellite with a Free-Floating Robot (2018, RA-L) | 10.1109/LRA.2018.2855799 | EKF velocity est. + free-floating, OOS-SIM |
| [11] | Lampariello et al. — Robust Motion Prediction of a Free-Tumbling Satellite (2021, JGCD) | 10.2514/1.G005745 | prediction robustness, on-ground validated |
| [86] | Aghili, Parsa — Motion & Parameter Estimation Using Laser-Vision Data (2009, JGCD) | 10.2514/1.37129 | (optional) measurement noise covariance |

## §2 + §3 — Free-floating dynamics & Generalized Jacobian
| key | ref | DOI | role |
|---|---|---|---|
| **[79]** | Umetani, Yoshida — Resolved Motion Rate Control of Space Manipulators with Generalized Jacobian Matrix (1989, IEEE T-RA) | 10.1109/70.34766 | ⭐ THE GJM source (cite this over [56] JRSJ) |
| [48] | Vafa, Dubowsky — Kinematics & Dynamics of Space Manipulators: Virtual Manipulator Approach (1990, IJRR) | 10.1177/027836499000900401 | classical free-floating modeling |
| [26] | Papadopoulos, Dubowsky — On the Nature of Control Algorithms for Free-Floating Space Manipulators (1991, IEEE T-RA) | 10.1109/70.105384 | fixed-base IK fails; **dynamic singularities** (→ arm3) |
| [53] | Moosavian, Papadopoulos — Free-flying robots in space: overview (2007, Robotica) | 10.1017/S0263574707003438 | dynamics/planning/control survey |
| [73] | Yoshida, Hashizume, Abiko — Zero Reaction Maneuver: ETS-VII flight validation (2001, ICRA) | 10.1109/ROBOT.2001.932590 | reaction null-space, flight reality |

## §3 — Damped least-squares IK
| key | ref | DOI | role |
|---|---|---|---|
| [29] | Wampler — Manipulator IK Solutions Based on Damped Least-Squares (1986, IEEE T-SMC) | 10.1109/TSMC.1986.289285 | our λ=1e-3 DLS pseudoinverse |
| [66] | Chiaverini, Siciliano, Egeland — Review of the damped least-squares IK (1994, IEEE T-CST) | 10.1109/87.294335 | singularity-robust IK review |

## §2 + §4 — RL for space manipulators / tumbling capture (direct baselines)
| key | ref | DOI | role |
|---|---|---|---|
| **[40]** | Cao, Wang, Zheng, Ma, Xie, Liu — RL with Prior Policy Guidance for Dual-Arm Free-Floating Space Robot (2022, **Aerospace Sci. Tech.**) | 10.48550/arXiv.2209.01434 | ⭐ primary baseline (EfficientLPT; prior+RL, "no motion prediction") |
| [5] | Wang, Cao, Zheng, Zhang — A Learning System for Motion Planning of Free-Float Dual-Arm Space Manipulator toward Non-Cooperative Object (2022, AST) | 10.48550/arXiv.2207.02464 | same group, estimation + planning |
| **[36]** | Wei, Bai, Lu — Trajectory planning of free-floating space robot for non-cooperative tumbling target capture based on DRL (2025, Robotica) | 10.1017/S0263574725101902 | ⭐ the real "Wei 2025" (single-arm tumbling DRL) |
| [24] | Zhang et al. — Trajectory Optimization & Tracking Control of Free-flying Space Robots Capturing Non-coop Tumbling Objects (2023, AST) | 10.1016/j.ast.2023.108718 | model+RL capture, recent |
| [57] | Hovell, Ulrich — Laboratory Experimentation of Spacecraft Robotic Capture Using DRL-Based Guidance (2022, JGCD) | 10.2514/1.g006656 | DRL capture, hardware-in-loop |
| ★REPO | "Autonomous Capture Control of Non-Cooperative Targets by Space Manipulator Based on PPO" — IFAC-PapersOnLine 59-20 (2025) 2054–2059 | (from PDF) | single-arm PPO capture |
| ★REPO | MASR-LAPP — DRL-Based Joint Control for Multi-Arm Space Robots Targeting Malfunctioning Satellites — IFAC-PapersOnLine 59-20 (2025) 2212–2217 | (from PDF) | multi-arm DRL, thesis reproduction target |

## §4 — Residual learning + warm-start + domain randomization
| key | ref | DOI | role |
|---|---|---|---|
| [63] | Johannink et al. — Residual Reinforcement Learning for Robot Control (2019, ICRA) | 10.1109/ICRA.2019.8794127 | ⭐ residual = prior + learned correction |
| [3] | Silver, Allen, Tenenbaum, Kaelbling — Residual Policy Learning (2018) | — | improve imperfect controller with RL |
| [58] | Rajeswaran et al. — Learning Complex Dexterous Manipulation with DRL and Demonstrations (DAPG, 2018, RSS) | 10.15607/RSS.2018.XIV.049 | demo/BC warm-start |
| [92] | Ross, Gordon, Bagnell — Reduction of Imitation Learning to No-Regret Online Learning (DAgger, 2010) | — | imitation/BC foundation |
| [41] | Tobin et al. — Domain Randomization for sim→real transfer (2017, IROS) | 10.1109/IROS.2017.8202133 | ⭐ DR origin |
| [93] | Peng et al. — Sim-to-Real Transfer with Dynamics Randomization (2018, ICRA) | 10.1109/ICRA.2018.8460528 | DR over dynamics |
| [59] | Muratore et al. — Robot Learning From Randomized Simulations: A Review (2022) | 10.3389/frobt.2022.799893 | DR review |

## §4 — RL algorithm / engine cites
| key | ref | DOI | role |
|---|---|---|---|
| [32] | Schulman et al. — Proximal Policy Optimization Algorithms (2017) | — | PPO |
| [16] | Schulman et al. — High-Dimensional Continuous Control Using GAE (2016, ICLR) | — | GAE |
| [80] | Haarnoja et al. — Soft Actor-Critic (2018, ICML) | — | tanh-squashed Gaussian + log-prob correction |
| [54] | Yu et al. — The Surprising Effectiveness of MAPPO (2022) | — | CTDE / MAPPO |
| [81] | Lowe et al. — Multi-Agent Actor-Critic for Mixed Coop-Competitive (MADDPG, 2017, NeurIPS) | — | CTDE central-critic motivation |
| [60] | Todorov, Erez, Tassa — MuJoCo: a physics engine for model-based control (2012, IROS) | 10.1109/IROS.2012.6386109 | simulator |

## §7 — Future work (unknown target inertia; named, NOT a new experiment)
| key | ref | DOI | role |
|---|---|---|---|
| [44] | Gangapersaud, Liu, Ruiter — Detumbling a non-coop target with unknown inertial parameters (2019, ASR) | 10.1016/J.ASR.2019.03.002 | unknown-inertia regime where model+filter both fail |
| [70] | Aghili — Optimal Trajectories & Robot Control for Detumbling a Non-Coop Satellite (2020, JGCD) | 10.2514/1.g004758 | (optional) detumble control |

---

### Count: ~30 core + ~6 optional = comfortably within Acta range.
### Highest-priority slots (do not drop): [84] (sats tumble), [31]/[8]/[30] (ω estimated w/ noise), [79] (GJM), [40]/[36] (baselines), [63]/[41] (residual+DR), [32]/[60] (PPO/MuJoCo).
