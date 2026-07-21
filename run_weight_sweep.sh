#!/bin/bash
# =========================================================================
# run_weight_sweep.sh
# 三路对比: 固定 rl_weight = 0.10 / 0.20 / 0.30，各跑到 epoch 100
# growth=1.0 → 权重固定在 init，不衰减
# =========================================================================

export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH
export PYTHONPATH=/workspace/backup/spacerobot:/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC
export OMP_NUM_THREADS=4

SPACEROBOT_BIN="/workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python"
LOGDIR="/workspace/backup/spacerobot/runs"
EPOCHS=100
STEPS=1000
EP_LEN=200
BATCH=256
N_ENVS=16
TEST_FREQ=5
SAVE_FREQ=25

run_fixed_weight() {
    local W=$1
    local SEED=$2
    echo "[M2_FIXED_${W}] seed=$SEED"
    nohup $SPACEROBOT_BIN -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
        --env SpaceRobotQuadArm-v0 \
        --steps-per-epoch $STEPS --max-ep-len $EP_LEN --batch-size $BATCH --n-envs $N_ENVS \
        --test-freq $TEST_FREQ --save-freq $SAVE_FREQ \
        --prior \
        --rl-weight-init $W \
        --rl-weight-max $W \
        --rl-weight-growth 1.0 \
        --epochs $EPOCHS \
        --seed $SEED \
        --log-dir $LOGDIR/m2_w${W}_seed${SEED} \
        > $LOGDIR/m2_w${W}_seed${SEED}_train.log 2>&1 &
    echo "M2_w${W}_seed${SEED} PID=$!"
}

echo "==========================================================="
echo "启动三路固定权重对比实验 (6 个进程)"
echo "==========================================================="
echo "M2_w0.10: rl_weight = 0.10 (prior=90%)"
echo "M2_w0.20: rl_weight = 0.20 (prior=80%)"
echo "M2_w0.30: rl_weight = 0.30 (prior=70%)"
echo "growth=1.0 → 权重固定，不衰减"
echo "每个配置 2 个 seed (42, 123)，epoch 100 停止"
echo "==========================================================="

# Kill old training processes
pkill -f "sac_quad.py" 2>/dev/null
sleep 2

# Launch 6 processes in parallel (3 weights × 2 seeds)
run_fixed_weight 0.10 42 &
run_fixed_weight 0.10 123 &
run_fixed_weight 0.20 42 &
run_fixed_weight 0.20 123 &
run_fixed_weight 0.30 42 &
run_fixed_weight 0.30 123 &
wait

echo ""
echo "==========================================================="
echo "所有实验已启动，后台运行"
echo "==========================================================="
echo "查看进程: ps aux | grep sac_quad"
echo "查看日志: tail -f runs/m2_w0.10_seed42_train.log"
echo "对比曲线: tensorboard --logdir runs/ --port 6006"
echo "==========================================================="
