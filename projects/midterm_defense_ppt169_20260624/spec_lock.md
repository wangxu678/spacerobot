# Execution Lock

## canvas
- viewBox: 0 0 1280 720
- format: PPT 16:9

## mode
- mode: briefing

## visual_style
- visual_style: swiss-minimal

## colors
- bg: #FFFFFF
- surface: #F5F7FA
- grid: #E3E8EF
- primary: #00529B
- primary_deep: #16263F
- accent: #E8920C
- text: #16263F
- text_secondary: #44515F
- text_tertiary: #7A8694
- border: #D5DCE5
- success: #2E9E8F
- warning: #C0392B
- warn_surface: #FBEEEC
- ok_surface: #EAF6F2
- amber_surface: #FBF1E0
- accent_light: #FFC061
- scrim_deep: #0E1B2E
- scrim: #11223A
- on_dark: #E6EEF8
- on_dark_dim: #C9D8EC
- on_dark_faint: #9FC2E8
- path_fragile: #FF8A7A
- path_obs: #6FA8DC
- path_robust: #9FE0C9
- m_ff: #C0392B
- m_rl_clean: #2E6FB0
- m_rl_dr: #103D73
- m_prior: #9AA6B2
- m_lpf: #E08A3C

## typography
- font_family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif
- title_family: SimHei, "Microsoft YaHei", sans-serif
- body_family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif
- code_family: Consolas, "Courier New", monospace
- body: 24
- cover_title: 60
- title: 42
- subtitle: 32
- hero_number: 56
- lead: 30
- subheading: 28
- annotation: 18
- footnote: 16

## icons
- library: tabler-outline
- stroke_width: 2
- inventory: target, satellite, robot, crosshair, arrows-split, route-2, alert-triangle, shield-check, bolt, chart-bar, chart-line, timeline, calendar-check, circle-check, microscope, flask-2, cpu, bulb, stack-2, topology-complex, gauge, focus-centered, hierarchy-3, rocket

## images
- cover_frame: images/cover_frame.png
- fig1_system_schematic: images/fig1_system_schematic.png | no-crop
- fig2_architecture: images/fig2_architecture.png | no-crop
- fig_training_curve: images/fig_training_curve.png | no-crop
- fig_crossover_gauss: images/fig_crossover_gauss.png | no-crop
- fig_perturbation_robustness: images/fig_perturbation_robustness.png | no-crop
- fig_authority_boundary: images/fig_authority_boundary.png | no-crop
- fig_crossover_bias: images/fig_crossover_bias.png | no-crop
- fig_robustness_speed: images/fig_robustness_speed.png | no-crop
- fig_seed_reproducibility: images/fig_seed_reproducibility.png | no-crop
- traj3d_noise: images/traj3d_noise.png | no-crop
- ts_dist: images/ts_dist.png | no-crop
- ts_vmis: images/ts_vmis.png | no-crop
- failure_offpolicy: images/failure_offpolicy.png | no-crop
- f_base_reaction: images/f_base_reaction.png | no-crop
- f_true_gjm: images/f_true_gjm.png | no-crop
- f_projection: images/f_projection.png | no-crop
- f_vel: images/f_vel.png | no-crop
- f_aim: images/f_aim.png | no-crop
- f_deploy: images/f_deploy.png | no-crop
- f_residual_path: images/f_residual_path.png | no-crop
- f_amplify: images/f_amplify.png | no-crop
- f_criterion: images/f_criterion.png | no-crop

## page_rhythm
- P01: anchor
- P02: anchor
- P03: breathing
- P04: dense
- P05: dense
- P06: dense
- P07: dense
- P08: dense
- P09: dense
- P10: dense
- P11: dense
- P12: breathing
- P13: dense
- P14: dense
- P15: dense
- P16: dense
- P17: dense
- P18: dense
- P19: dense
- P20: anchor
- P21: dense
- P22: dense
- P23: dense
- P24: dense

## forbidden
- Mixing icon libraries
- rgba()
- `<style>`, `class`, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<script>`, `<iframe>`, `<symbol>`+`<use>`
- `<g opacity>` (set opacity on each child element individually)
- HTML named entities in text — write raw Unicode (— → ✓ ✗ ≤ × ω ρ δ Δ ‖ ∧ ≈); XML reserved chars escaped as `&amp; &lt; &gt; &quot; &apos;`
