#!/bin/bash
# =========================================================================
# run_e1_diagnostic.sh
# 诊断: e1 为什么不学习？放大朝向惩罚权重 10x，跑到 epoch 50
# 如果 e1 响应了 → 权重问题，调参
# 如果 e1 不响应 → 结构性堵塞，查代码
# =========================================================================

export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH
export PYTHONPATH=/workspace/backup/spacerobot:/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC
export OMP_NUM_THREADS=4

SPACEROBOT_BIN="/workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python"
LOGDIR="/workspace/backup/spacerobot/runs"
EPOCHS=50
STEPS=1000
EP_LEN=200
BATCH=256
N_ENVS=16
TEST_FREQ=5

echo "==========================================================="
echo "启动 e1 诊断实验：朝向惩罚放大 10x"
echo "目标: 判断 e1 不动是权重问题还是结构问题"
echo "==========================================================="

# Kill old training processes
pkill -f "sac_quad.py" 2>/dev/null
sleep 2

# Run diagnostic: prior ON, fixed weight, orientation penalty x10
nohup $SPACEROBOT_BIN -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --steps-per-epoch $STEPS --max-ep-len $EP_LEN --batch-size $BATCH --n-envs $N_ENVS \
    --test-freq $TEST_FREQ --save-freq 25 \
    --prior \
    --rl-weight-init 0.15 \
    --rl-weight-max 0.15 \
    --rl-weight-growth 1.0 \
    --ori-weight-scale 10.0 \
    --epochs $EPOCHS \
    --seed 42 \
    --log-dir $LOGDIR/e1_diagnostic \
    > $LOGDIR/e1_diagnostic_train.log 2>&1 &

echo "e1_diagnostic PID=$!"
echo "查看日志: tail -f runs/e1_diagnostic_train.log"
echo "==========================================================="