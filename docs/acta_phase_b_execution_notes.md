# Acta Astronautica Phase B Execution Notes

This file records implementation artifacts for the Phase B evidence-building work. It intentionally does not modify the original plan file.

## 1. Post-success hold diagnosis

Diagnosis: the old `perturbation_benchmark.py` post-success hold metric was structurally truncated by the environment termination rule. `SpaceRobotEnv/envs/SpaceRobotQuadArm.py` sets `done = bool(reward.get('success_hold_docking_relaxed', False))`, while the benchmark loop stopped on `done`. As a result, `post_success_hold_steps` could only count the first success-hold detection step and could not actually continue for a 100-step hold assessment.

Implemented fix:

- `run_rollout` now treats environment `done` after first `success_hold_docking_relaxed` as a success-detection event rather than an immediate reason to exit.
- The rollout continues stepping until either:
  - `post_success_hold_steps >= post_success_steps`,
  - the post-success hold condition is lost,
  - `max_ep_len` is reached,
  - or a terminal condition occurs before first success.
- Added summary fields:
  - `success_hold_detection_steps_mean`
  - `first_success_lost_rate`
- Existing `post_success_hold_rate` remains defined as the fraction of episodes with at least 100 post-success hold steps.

Verification:

- Static regression test updated to guard against the old `while not (done or ep_len == max_ep_len)` pattern.
- `python3 -m pytest test_stage1_mainline_static.py -q` passes: `22 passed`.

## 2. Checkpoint and log inventory

### B+ramp low-authority checkpoints

Usable for Phase B main perturbation and checkpoint-sensitivity runs:

| Configuration | Seed | Checkpoints | Logs/assets |
|---|---:|---|---|
| `wInit=0.02, wMax=0.04, wGr=1e-5, event=1.0, gain=2.0, ws10, reg=0.001` | 7 | `model_epoch25.pt`, `model_epoch39.pt` | `episodes.csv`, `domain_params.jsonl`, TensorBoard events |
| same | 42 | `model_epoch25.pt`, `model_epoch39.pt` | `episodes.csv`, `domain_params.jsonl`, TensorBoard events |
| same | 123 | `model_epoch25.pt`, `model_epoch39.pt` | `episodes.csv`, `domain_params.jsonl`, TensorBoard events |

Paths:

- `runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed7/`
- `runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed42/`
- `runs/stage1_prior_wInit0.02_wMax0.04_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed123/`

Usable for collapse diagnostics:

| Configuration | Seed | Checkpoints | Logs/assets |
|---|---:|---|---|
| `wInit=0.02, wMax=0.035, wGr=1e-5, event=1.0, gain=2.0, ws10, reg=0.001` | 123 | `model_epoch25.pt`, `model_epoch39.pt` | `episodes.csv`, `domain_params.jsonl`, TensorBoard events |

Path:

- `runs/stage1_prior_wInit0.02_wMax0.035_wGr0.00001_ori1.0_event1.0_ps1.0_g2.0_ws10_reg0.001_seed123/`

### Prior-only assets

Main prior-only perturbation pilot already exists:

- `runs/perturbation_prior_gain2_episodes10.csv`

The prior-only method itself is analytic and does not require a neural checkpoint. For Phase B, use `perturbation_benchmark.py --prior-only --prior-gain 2.0` with protocol seeds recorded in the multi-seed driver output.

### Existing B+ramp perturbation pilot

- `runs/perturbation_bramp004_seed42_epoch39_episodes10.csv`

This is useful as a pilot but should be superseded by the Phase B multi-seed run because it uses only seed 42, epoch 39, and 10 episodes.

### Naive MARL / no-prior baseline candidates

Candidate legacy naive/pure-RL assets exist but are heterogeneous and mostly pre-Stage-1:

- `runs/reach_M1/` has many checkpoints and `episodes.csv`.
- `runs/reach_M1_baseline/` has `model_epoch10.pt` through `model_epoch80.pt`, `episodes.csv`, `train.log`.
- `runs/reach_M1_v2_entropy3/` has checkpoints through `model_epoch780.pt`, `episodes.csv`.
- `runs/stage1_baseline_seed42/` and `runs/stage1_baseline_event1.0_seed42/` contain Stage-1 baseline `episodes.csv` and TensorBoard events, but no saved checkpoints were found.

Phase B implication: for the main paper, report naive MARL as a nominal lower-bound baseline only if configuration compatibility is explicitly stated. If no clean Stage-1 no-prior checkpoints for seeds 7/42/123 are available, the honest route is to either re-run a small Stage-1 no-prior nominal baseline or label the existing assets as legacy/diagnostic rather than main-comparison evidence.

## 3. Main perturbation evaluation protocol

Primary question: whether low-authority B+ramp improves selected robustness relative to the `gain=2.0` GJM prior without claiming universal robustness.

### Methods

1. `prior-only`: analytic GJM prior, `prior_gain=2.0`, no neural checkpoint.
2. `bramp`: low-authority residual policy with `rl_weight=0.04`, `prior_gain=2.0`, `prior_scale_factor=1.0`, deterministic actor evaluation.

### Seeds and checkpoints

- Protocol seeds: `7,42,123`.
- B+ramp checkpoints: `model_epoch25.pt` and `model_epoch39.pt` for each protocol seed.
- Prior-only has no checkpoint; evaluate once per protocol seed so perturbation sampling and confidence intervals match B+ramp.

### Perturbation set

Main-text perturbations:

- `joint_noise_5deg`
- `joint_noise_10deg`
- `target_offset_0.02`
- `target_offset_0.05`
- `base_omega_0.03`
- `base_v_0.01`

Appendix/pilot-only perturbations remain available in `perturbation_benchmark.py` but should not dilute the Acta main claim unless Phase B results support them.

### Episodes and termination

- Preferred: 30 episodes per condition.
- Minimum under resource pressure: 20 episodes per condition.
- `max_ep_len=300` to allow 100-step post-success hold after initial success detection.

### Output

Use the resume-able driver:

```bash
python3 analysis/run_phase_b_multiseed_perturbations.py \
  --seeds 7,42,123 \
  --checkpoint-epochs 25,39 \
  --episodes 30 \
  --max-ep-len 300 \
  --output runs/phase_b_multiseed_perturbation.csv
```

The full protocol contains 54 conditions: 3 seeds × 6 prior-only conditions plus 3 seeds × 2 checkpoints × 6 B+ramp conditions. The driver skips completed `(method, seed, checkpoint_epoch, perturbation)` rows, so rerunning the command resumes interrupted evaluation.

### Reporting rule

Main text should report mean success/hold-docking rates with seed-level confidence intervals and checkpoint sensitivity. If B+ramp improves target offset and joint initialization perturbations but not base motion, the paper should explicitly state that base-motion robustness remains unresolved.

## 4. Naive MARL nominal baseline protocol

Purpose: establish a lower-bound baseline showing that pure/no-prior MARL does not solve the Stage-1 docking task reliably under the same sparse docking geometry. This baseline should not be overexpanded into the full perturbation matrix unless nominal performance is non-trivially successful.

### Preferred clean protocol

If compute is available, run a clean Stage-1 no-prior baseline with the same environment/reward/network family as B+ramp:

- Seeds: `7,42,123`.
- No GJM prior action in training or evaluation.
- Same active side-arm setting, event reward scale, orientation scale, network size, epoch/test schedule where possible.
- Evaluate nominal condition only: no perturbation, deterministic policy, 30 episodes per seed.

Decision rule:

- If nominal `success_hold_docking_rate` is near zero, report it as a nominal failure/lower-bound baseline and do not spend compute on perturbation tests.
- If nominal succeeds unexpectedly, run only a small appendix perturbation subset before deciding whether it belongs in the main comparison.

### Existing-asset fallback

If no clean re-run is performed, use existing assets only as diagnostic evidence:

- `runs/stage1_baseline_seed42/episodes.csv`
- `runs/stage1_baseline_event1.0_seed42/episodes.csv`
- legacy `runs/reach_M1*` checkpoints/logs

Fallback wording must say these are legacy or seed-limited diagnostic baselines, not full statistical evidence against modern naive MARL.

### Output target

Recommended output file for a future nominal-only baseline run:

- `runs/phase_b_naive_nominal_baseline.csv`

Fields should include `method`, `seed`, `checkpoint_epoch`, `episodes`, `success_rate`, `success_hold_docking_rate`, `d0_mean`, `d1_mean`, `e0_mean`, `e1_mean`, `ep_len_mean`, and the post-success hold fields now exposed by `perturbation_benchmark.py`.

## 5. Seed-123 collapse diagnostics protocol

Purpose: explain the non-monotonic failure mode rather than hiding it. The key comparison is not simply `0.04` versus `0.035`; it is stable low-authority residual behavior versus late/persistent residual drift.

### Comparisons

Use nominal deterministic rollouts for:

1. `wMax=0.04, seed=123, model_epoch25.pt` — pre-collapse / stable checkpoint.
2. `wMax=0.04, seed=123, model_epoch39.pt` — late-collapse checkpoint.
3. `wMax=0.035, seed=123, model_epoch25.pt` — reduced-cap comparison.
4. `wMax=0.035, seed=123, model_epoch39.pt` — persistent-collapse comparison.
5. `wMax=0.04, seed=42, model_epoch39.pt` — stable-reference checkpoint.

### Per-step diagnostics

For each rollout and active arm group, record:

- `prior_norm`: norm of normalized GJM prior action.
- `rl_norm`: norm of neural residual/action before blending.
- `rl_prior_norm_ratio = rl_norm / (prior_norm + eps)`.
- `cosine_alignment = dot(rl, prior) / ((rl_norm + eps) * (prior_norm + eps))`.
- `blend_action_norm` and clipped-action fraction.
- `d0`, `d1`, `e0`, `e1` trajectories.
- `entered_pos_10cm`, `entered_docking_relaxed`, `success_hold_docking_relaxed` event flags.
- `alpha_pos`, `alpha_ori`, and policy std diagnostics from TensorBoard/logs if available.

### Figure targets

- `fig_collapse_diagnostics_alignment`: time-aligned residual/prior norm ratio and cosine alignment.
- `fig_collapse_diagnostics_trajectory`: `d1/e1` trajectories for stable versus collapsed checkpoints.
- `fig_authority_nonmonotonicity`: authority cap × seed × epoch status panel, extending the existing authority-boundary figure.

### Interpretation rule

Only claim a mechanism if diagnostics show it directly. For example:

- If collapsed checkpoints show negative/low cosine alignment while prior-only remains in basin, write `residual-prior misalignment`.
- If action norms or clipped fractions spike late, write `late-stage residual magnitude drift`.
- If neither is observed, report the collapse as unresolved policy/critic drift and motivate Phase C prior-consistency or domain-randomized residual training.

## 6. Stage-1 paper assets v2 plan

The existing generator `analysis/generate_stage1_paper_assets.py` should be extended after the Phase B CSVs are produced. Do not replace the current v1 pilot assets; write v2 outputs alongside them.

### Inputs

- Main perturbation CSV: `runs/phase_b_multiseed_perturbation.csv`.
- Collapse diagnostics CSVs: recommended `runs/phase_b_collapse_diagnostics_*.csv`.
- Naive baseline CSV: `runs/phase_b_naive_nominal_baseline.csv` if a clean baseline is run.
- Existing v1 source data remains useful for authority-boundary context.

### New source-data tables

- `source_data_multiseed_perturbation_ci.csv`: method × perturbation × checkpoint summary with seed means, standard error, and binomial/seed-level CI.
- `source_data_checkpoint_sensitivity.csv`: B+ramp E25 versus E39 comparison across perturbations and seeds.
- `source_data_collapse_diagnostics.csv`: rollout-level residual/prior alignment and error trajectory summaries.
- `table_phase_b_protocol.csv`: explicit condition count, episodes, seeds, perturbation names, and checkpoint paths.

### New figures

- `fig_multiseed_perturbation_ci.svg/.pdf/.tiff`: main Acta robustness figure, showing prior-only versus B+ramp with seed-level CI.
- `fig_checkpoint_sensitivity.svg/.pdf/.tiff`: E25 versus E39 sensitivity, emphasizing non-monotonic training stability.
- `fig_collapse_diagnostics.svg/.pdf/.tiff`: alignment/norm/trajectory evidence for seed-123 failure.
- Optional `fig_naive_nominal_baseline.svg/.pdf/.tiff`: only if clean no-prior nominal data are available.

### Narrative update

Write a v2 narrative file:

- `analysis/stage1_paper_assets/stage1_results_narrative_v2.md`

Required wording constraints:

- Use `selected robustness gains`, not `universal robustness improvement`.
- Use `low-authority residual candidate`, not `optimal RL weight` or `safe upper bound`.
- Explicitly state that base-motion robustness is unresolved if Phase B repeats the pilot trend.
- Explicitly state whether post-success hold is now measured by continuing rollout after first success-hold detection.

### Acceptance criteria

Assets v2 are publication-ready only if the source-data CSVs can regenerate all figures from raw Phase B outputs and the figure captions disclose seed count, episodes per condition, checkpoint epochs, and confidence-interval definition.
