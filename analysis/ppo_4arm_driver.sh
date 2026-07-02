#!/bin/bash
# 10-hour 4-arm training driver: 3 seeds × 140 epochs, sweet-spot domain rand.
# Produces multi-seed CI for the 4-arm 4-actor residual (paper contribution ③),
# and final checkpoints for the prior-vs-residual perturbation comparison.
set -u
cd /workspace/backup/spacerobot/.claude/worktrees/stage1-fixed-base-reach
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$PWD:$PWD/RL_algorithms/Torch/MARL_SAC:$PWD/utils:${PYTHONPATH:-}"
PY=/workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python
STATUS=/workspace/backup/spacerobot/analysis/ppo_4arm_driver_status.txt
echo "DRIVER START $(date)" > "$STATUS"
for seed in 42 123 2026; do
  echo "START seed $seed $(date)" >> "$STATUS"
  $PY RL_algorithms/Torch/MARL_SAC/ppo_quad.py \
    --epochs 140 --num-rollout-envs 2 --steps-per-env 1000 --max-ep-len 200 \
    --seed "$seed" --prior-gain 2.0 --prior-gain-final 2.0 \
    --prior-weight 0.92 --prior-weight-final 0.90 --max-rl-scale 0.08 \
    --action-penalty-lambda 1.0 \
    --domain-rand --test-freq 10 --num-test-episodes 10 --save-freq 20 \
    --log-dir runs/ppo_4arm_dr_s${seed} > /workspace/backup/spacerobot/analysis/ppo_4arm_dr_s${seed}.log 2>&1
  echo "DONE seed $seed rc=$? $(date)" >> "$STATUS"
done
echo "ALL_DONE $(date)" >> "$STATUS"
