#!/bin/bash
# Ablation batch: exp3 (no base reward) + exp1 (end-to-end, no prior) + exp4 (multi-axis)
# (exp2 projection-vs-true-GJM dropped: physical correctness + arm3-singularity already justify true GJM)
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/root/.mujoco/mujoco210/bin
PY=/workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python
cd /workspace/backup/spacerobot
R=.claude/worktrees/stage1-fixed-base-reach/runs
COMMON="--omega-lo 0.10 --omega-hi 0.18 --num-rollout-envs 4 --steps-per-env 1000 --max-ep-len 150 --pi-lr 2e-5 --reward-scale 0.05 --max-rl-scale 0.4 --prior-weight 0.6 --two-stage-threshold 0.2"

echo "########## EXP3: no base-disturbance reward (w_base=0) ##########"
$PY -u launch_ppo_tumbling.py --init-actors runs/bc_armactor.pt $COMMON --epochs 20 --w-base 0 --log-dir runs/exp3_nobase
echo "=== EXP3 boundary ==="
$PY -u eval_tumbling_boundary.py --ckpt $R/exp3_nobase/ppo_final_epoch20.pt --omegas 0.10 0.14 0.18 --eps 8

echo "########## EXP1: end-to-end RL (no prior) ##########"
$PY -u launch_ppo_tumbling.py $COMMON --epochs 20 --prior-gain 0 --prior-weight 0 --max-rl-scale 1.0 --log-dir runs/exp1_e2e
echo "(end-to-end: flat ret => fails => prior necessary)"

echo "########## EXP4: multi-axis tumbling training ##########"
$PY -u train_bc_armactor.py --axis-random --omega-lo 0.10 --omega-hi 0.16 --rl-scale 0.4 --epochs 400 --checkpoint runs/bc_multiaxis.pt
$PY -u launch_ppo_tumbling.py --init-actors runs/bc_multiaxis.pt $COMMON --epochs 28 --axis-random --log-dir runs/exp4_multiaxis
echo "=== EXP4 multi-axis eval (omega=0.14, different axes) ==="
for AX in "0 0 1" "1 0 1" "0 1 1" "1 1 1"; do
  echo "axis=$AX:"
  $PY -u eval_tumbling_boundary.py --ckpt $R/exp4_multiaxis/ppo_final_epoch28.pt --axis $AX --omegas 0.14 --eps 8
done
echo "########## DONE (exp3, exp1, exp4) ##########"
