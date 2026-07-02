#!/usr/bin/env python3
"""
Table 1: GJM gain sweep — prior-only terminal metrics.
Fig 1: Gain transition curve.
"""
import csv, os, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 8,
    'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'figure.dpi': 300,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})

OUTDIR = 'analysis/figures'
os.makedirs(OUTDIR, exist_ok=True)

# ── Load gain sweep data ──
data_dir = 'runs/stage1_v7_prior_only_diag_paper'
files = sorted(glob.glob(f'{data_dir}/prior_only_goal_gain*.csv'))

# Also load the multi-step gain sweep
multi_dir = 'runs/stage1_v7_prior_only_diag'
multi_files = sorted(glob.glob(f'{multi_dir}/prior_only_gain*steps500.csv'))

results = {}  # gain -> list of terminal metrics
multi_results = {}  # gain -> trajectory (step, d_mean, e1)

for f in files:
    gain = float(f.split('gain')[1].split('_')[0])
    seed = int(f.split('seed')[1].split('.')[0]) if 'seed' in f else 42
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
        last = rows[-1]
        metrics = {k: float(v) for k, v in last.items()}
        if gain not in results:
            results[gain] = []
        results[gain].append(metrics)

for f in multi_files:
    gain = float(f.split('gain')[1].split('_')[0])
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
        traj = [(int(r['step']), float(r['d_mean']), float(r['e1'])) for r in rows]
        multi_results[gain] = traj

# ── Print Table 1 ──
print("=" * 100)
print("Table 1: GJM prior gain sweep — terminal metrics (prior-only, seed=42, max_steps=500)")
print("=" * 100)
print(f"{'Gain':<8} {'d0(m)':<10} {'d1(m)':<10} {'d_mean(m)':<12} {'e0(rad)':<10} {'e1(rad)':<10} "
      f"{'base_drift(m)':<15} {'entered_dock':<14} {'hold_dock':<12} {'step':<8}")
print("-" * 100)

for gain in sorted(results.keys()):
    for m in results[gain]:
        print(f"{gain:<8.2f} {m['d0']:<10.4f} {m['d1']:<10.4f} {m['d_mean']:<12.4f} "
              f"{m['e0']:<10.4f} {m['e1']:<10.4f} {m['base_drift']:<15.4f} "
              f"{int(m['entered_docking_relaxed']):<14d} {int(m['success_hold_docking_relaxed']):<12d} "
              f"{int(m['step']):<8d}")
print("-" * 100)

# Also print gain=1.0 multiseed summary
print("\nGain=1.0 multiseed (5 seeds):")
print(f"{'Seed':<8} {'d_mean':<12} {'e1':<10} {'entered_dock':<14} {'hold_dock':<12}")
for gain, metrics_list in sorted(results.items()):
    if gain == 1.0 and len(metrics_list) > 1:
        for m in metrics_list:
            print(f"  {m.get('seed', '?'):<6} {m['d_mean']:<12.4f} {m['e1']:<10.4f} "
                  f"{int(m['entered_docking_relaxed']):<14d} {int(m['success_hold_docking_relaxed']):<12d}")

# ── FIGURE 1: Gain transition curve ──
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))

gains = sorted(results.keys())
d_means = [np.mean([m['d_mean'] for m in results[g]]) for g in gains]
d_stds  = [np.std([m['d_mean'] for m in results[g]]) for g in gains]
e1_means = [np.mean([m['e1'] for m in results[g]]) for g in gains]
e1_stds  = [np.std([m['e1'] for m in results[g]]) for g in gains]
base_means = [np.mean([m['base_drift'] for m in results[g]]) for g in gains]
hold_rates = [np.mean([m['success_hold_docking_relaxed'] for m in results[g]]) for g in gains]
enter_rates = [np.mean([m['entered_docking_relaxed'] for m in results[g]]) for g in gains]

# (a) Distance error
ax = axes[0]
ax.errorbar(gains, d_means, yerr=d_stds, marker='o', color='#1f77b4', ms=5, linewidth=1.2,
            capsize=3, label='d_mean (m)')
ax.axhline(y=0.10, color='green', linestyle='--', linewidth=0.8, label='Docking threshold (10cm)')
ax.axvline(x=2.0, color='red', linestyle=':', linewidth=0.5, alpha=0.5)
ax.set_xlabel('GJM Gain')
ax.set_ylabel('Position error (m)')
ax.set_title('(a) End-effector distance')
ax.legend(frameon=False, fontsize=6)
ax.grid(True, alpha=0.3, linewidth=0.5)

# (b) Orientation error
ax = axes[1]
ax.errorbar(gains, e1_means, yerr=e1_stds, marker='s', color='#d62728', ms=5, linewidth=1.2,
            capsize=3, label='e1 (rad)')
ax.axhline(y=0.20, color='green', linestyle='--', linewidth=0.8, label='Orientation threshold (0.20 rad)')
ax.axvline(x=2.0, color='red', linestyle=':', linewidth=0.5, alpha=0.5)
ax.set_xlabel('GJM Gain')
ax.set_ylabel('Orientation error (rad)')
ax.set_title('(b) Orientation error e1')
ax.legend(frameon=False, fontsize=6)
ax.grid(True, alpha=0.3, linewidth=0.5)

# (c) Base drift + success rate
ax = axes[2]
ax2 = ax.twinx()
ax.bar(gains, base_means, width=0.15, color='#ff7f0e', alpha=0.6, label='Base drift (m)')
ax.plot(gains, hold_rates, 'D-', color='#2ca02c', ms=6, linewidth=1.5, label='Hold docking rate')
ax.axvline(x=2.0, color='red', linestyle=':', linewidth=0.5, alpha=0.5)
ax.set_xlabel('GJM Gain')
ax.set_ylabel('Base drift (m) / Hold rate', color='#ff7f0e')
ax.set_title('(c) Base drift & hold success')
ax.legend(frameon=False, fontsize=6, loc='upper left')
ax.grid(True, alpha=0.3, linewidth=0.5, axis='y')

# Annotate the phase transition
for ax_i in axes:
    ax_i.annotate('Phase\ntransition', xy=(2.0, ax_i.get_ylim()[1]*0.85),
                  fontsize=6, color='red', ha='center',
                  bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

plt.tight_layout()
fig.savefig(f'{OUTDIR}/fig1_gjm_gain_transition.svg')
fig.savefig(f'{OUTDIR}/fig1_gjm_gain_transition.pdf')
print(f'\nSaved {OUTDIR}/fig1_gjm_gain_transition.svg and .pdf')
plt.close()

# ── FIGURE 1b: Multi-step trajectory for selected gains ──
if multi_results:
    fig, ax = plt.subplots(figsize=(5.5, 3))
    colors = {0.30: '#d62728', 0.60: '#ff7f0e', 1.00: '#1f77b4', 2.00: '#2ca02c'}
    for gain, traj in sorted(multi_results.items()):
        steps = [t[0] for t in traj]
        d_vals = [t[1] for t in traj]
        ax.plot(steps, d_vals, color=colors.get(gain, 'gray'), linewidth=1.0,
                label=f'gain={gain:.2f}')
    ax.axhline(y=0.10, color='green', linestyle='--', linewidth=0.8, alpha=0.7, label='10cm threshold')
    ax.set_xlabel('Step')
    ax.set_ylabel('d_mean (m)')
    ax.set_title('Prior-only trajectory: distance vs step for varying GJM gain')
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    # Log scale for y to show convergence
    # ax.set_yscale('log')
    plt.tight_layout()
    fig.savefig(f'{OUTDIR}/fig1b_gjm_trajectory.svg')
    fig.savefig(f'{OUTDIR}/fig1b_gjm_trajectory.pdf')
    print(f'Saved {OUTDIR}/fig1b_gjm_trajectory.svg and .pdf')
    plt.close()

print('\nDone.')
