#!/usr/bin/env python3
"""
Off-policy failure diagnostic plots for Innovation 2:
  (a) Free-floating feasible region is narrower than fixed-base
  (b) SAC Q-value extrapolation error diverges with training
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import os

# ── style: Nature-family journal ready ──
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8,
    'axes.titlesize': 9,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})

OUTDIR = 'analysis/figures'
os.makedirs(OUTDIR, exist_ok=True)

# ── Load extracted data ──
def load_json(path):
    with open(path) as f:
        return json.load(f)

reach_m1 = load_json('runs/extracted_reach_M1.json')
reach_m2 = load_json('runs/extracted_reach_M2.json')

# Parse steps/values from stored (step, value, wall_time) tuples
def get_series(data, tag):
    pts = data.get(tag, [])
    if not pts:
        return np.array([]), np.array([])
    steps = np.array([p[0] for p in pts])
    vals  = np.array([p[1] for p in pts])
    return steps, vals

# ── FIGURE 1: Q-Loss divergence (claim b) ──
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5))

# (a) Loss_Q: M1 baseline vs M2+prior
ax = axes[0, 0]
for label, data, color, alpha_val in [
    ('SAC baseline (M1)', reach_m1, '#d62728', 0.6),
    ('SAC + GJM prior (M2)', reach_m2, '#1f77b4', 0.6),
]:
    steps, vals = get_series(data, 'Loss_Q')
    if len(steps) > 0:
        # Downsample for cleaner plot
        n = min(5000, len(steps))
        idx = np.linspace(0, len(steps)-1, n).astype(int)
        # Rolling mean for smooth curve
        window = max(1, len(vals) // 200)
        smooth = np.convolve(vals, np.ones(window)/window, mode='valid')
        smooth_steps = steps[window-1:]
        # Downsample smooth
        n2 = min(2000, len(smooth))
        idx2 = np.linspace(0, len(smooth)-1, n2).astype(int)
        ax.plot(smooth_steps[idx2] / 1000, smooth[idx2], color=color, alpha=alpha_val,
                linewidth=0.8, label=label)
ax.set_xlabel('Training steps (×10³)')
ax.set_ylabel('Loss Q')
ax.set_title('(a) Q-loss during SAC training')
ax.legend(frameon=False)
ax.set_yscale('log')
ax.grid(True, alpha=0.3, linewidth=0.5)

# (b) Test/SuccessRate: always zero
ax = axes[0, 1]
for label, data, color, marker in [
    ('SAC baseline (M1)', reach_m1, '#d62728', 'o'),
    ('SAC + GJM prior (M2)', reach_m2, '#1f77b4', 's'),
]:
    steps, vals = get_series(data, 'Test/SuccessRate')
    if len(steps) > 0:
        ax.plot(steps / 1000, vals * 100, color=color, marker=marker,
                markersize=2, linewidth=0.8, label=label, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle=':', linewidth=0.5)
ax.set_xlabel('Training steps (×10³)')
ax.set_ylabel('Success rate (%)')
ax.set_title('(b) SAC success rate — permanently zero')
ax.set_ylim(-5, 105)
ax.legend(frameon=False)
ax.grid(True, alpha=0.3, linewidth=0.5)

# (c) Alpha (entropy) collapse
ax = axes[1, 0]
for label, data, color in [
    ('SAC baseline (M1)', reach_m1, '#d62728'),
    ('SAC + GJM prior (M2)', reach_m2, '#1f77b4'),
]:
    steps, vals = get_series(data, 'Alpha')
    if len(steps) > 0:
        n = min(3000, len(steps))
        idx = np.linspace(0, len(steps)-1, n).astype(int)
        ax.plot(steps[idx] / 1000, vals[idx], color=color, linewidth=0.8,
                label=label, alpha=0.7)
ax.set_xlabel('Training steps (×10³)')
ax.set_ylabel('Alpha (entropy coefficient)')
ax.set_title('(c) Entropy coefficient collapse')
ax.legend(frameon=False)
ax.grid(True, alpha=0.3, linewidth=0.5)

# (d) Test/AvgReward decline
ax = axes[1, 1]
for label, data, color in [
    ('SAC baseline (M1)', reach_m1, '#d62728'),
    ('SAC + GJM prior (M2)', reach_m2, '#1f77b4'),
]:
    steps, vals = get_series(data, 'Test/AvgReward')
    if len(steps) > 0:
        ax.plot(steps / 1000, vals, color=color, linewidth=0.8,
                label=label, alpha=0.8)
ax.set_xlabel('Training steps (×10³)')
ax.set_ylabel('Average reward')
ax.set_title('(d) Test reward — decline under SAC')
ax.legend(frameon=False)
ax.grid(True, alpha=0.3, linewidth=0.5)

plt.tight_layout()
fig.savefig(f'{OUTDIR}/fig_offpolicy_failure_timeseries.svg')
fig.savefig(f'{OUTDIR}/fig_offpolicy_failure_timeseries.pdf')
print(f'Saved {OUTDIR}/fig_offpolicy_failure_timeseries.svg and .pdf')
plt.close()

# ── FIGURE 2: Q-loss statistics across SAC variants (table-ready bar chart) ──
fig, ax = plt.subplots(figsize=(5.5, 2.8))

# Gather Q-loss stats from available runs
run_info = {}
for run_dir, label in [
    ('runs/reach_M1', 'SAC\nbaseline'),
    ('runs/reach_M2', 'SAC\n+GJM prior'),
    ('runs/reach_M1_v2_entropy3', 'SAC\n+entropy×3'),
    ('runs/reach_M2_v2_fixed', 'SAC\n+prior (fixed)'),
    ('runs/reach_M1_v10', 'SAC v10\nbaseline'),
    ('runs/reach_M2_v10', 'SAC v10\n+prior'),
]:
    json_path = run_dir.replace('runs/', 'runs/extracted_') + '.json'
    if os.path.exists(json_path):
        data = load_json(json_path)
        _, vals = get_series(data, 'Loss_Q')
    else:
        vals = np.array([])

    if len(vals) > 0:
        run_info[label] = {
            'mean': np.mean(vals),
            'std': np.std(vals),
            'max': np.max(vals),
            'p95': np.percentile(vals, 95),
            'p99': np.percentile(vals, 99),
        }

labels = list(run_info.keys())
x = np.arange(len(labels))
width = 0.35

means = [run_info[l]['mean'] for l in labels]
maxs  = [run_info[l]['max'] for l in labels]
p95s  = [run_info[l]['p95'] for l in labels]
p99s  = [run_info[l]['p99'] for l in labels]

bars1 = ax.bar(x - width/2, maxs, width, color='#d62728', alpha=0.7,
               label='Max Loss Q', edgecolor='white', linewidth=0.3)
bars2 = ax.bar(x + width/2, p95s, width, color='#ff7f0e', alpha=0.7,
               label='P95 Loss Q', edgecolor='white', linewidth=0.3)

# Add mean as text
for i, l in enumerate(labels):
    ax.text(i, maxs[i] + max(maxs)*0.02, f'μ={means[i]:.1f}',
            ha='center', va='bottom', fontsize=6, color='gray')

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel('Loss Q')
ax.set_title('Q-loss statistics across SAC variants')
ax.legend(frameon=False, fontsize=7)
ax.grid(True, alpha=0.3, linewidth=0.5, axis='y')

plt.tight_layout()
fig.savefig(f'{OUTDIR}/fig_q_loss_stats.svg')
fig.savefig(f'{OUTDIR}/fig_q_loss_stats.pdf')
print(f'Saved {OUTDIR}/fig_q_loss_stats.svg and .pdf')
plt.close()

# ── FIGURE 3: Policy loss divergence (Loss_Pi getting more negative) ──
fig, ax = plt.subplots(figsize=(5.5, 2.8))
for label, data, color in [
    ('SAC baseline (M1)', reach_m1, '#d62728'),
    ('SAC + GJM prior (M2)', reach_m2, '#1f77b4'),
]:
    steps, vals = get_series(data, 'Loss_Pi')
    if len(steps) > 0:
        window = max(1, len(vals) // 200)
        smooth = np.convolve(vals, np.ones(window)/window, mode='valid')
        smooth_steps = steps[window-1:]
        n = min(2000, len(smooth))
        idx = np.linspace(0, len(smooth)-1, n).astype(int)
        ax.plot(smooth_steps[idx] / 1000, smooth[idx], color=color,
                linewidth=0.8, label=label, alpha=0.8)
ax.set_xlabel('Training steps (×10³)')
ax.set_ylabel('Loss Pi (policy)')
ax.set_title('Policy loss divergence under SAC')
ax.legend(frameon=False)
ax.grid(True, alpha=0.3, linewidth=0.5)
plt.tight_layout()
fig.savefig(f'{OUTDIR}/fig_policy_loss_divergence.svg')
fig.savefig(f'{OUTDIR}/fig_policy_loss_divergence.pdf')
print(f'Saved {OUTDIR}/fig_policy_loss_divergence.svg and .pdf')
plt.close()

print('\nAll diagnostic plots generated.')
print(f'Output directory: {OUTDIR}/')
