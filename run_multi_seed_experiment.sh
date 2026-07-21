#!/bin/bash
# =========================================================================
# run_multi_seed_experiment.sh
# 多 seed 并行实验: M0/M1_v2/M2_v2 × 多 seed，物理指标 CSV 输出
# =========================================================================

export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH
export PYTHONPATH=/workspace/backup/spacerobot:/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC
export OMP_NUM_THREADS=4

LOGDIR="/workspace/backup/spacerobot/runs"
SPACEROBOT_BIN="/workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python"
EPOCHS=5000
STEPS=1000
EP_LEN=200
BATCH=256
N_ENVS=16           # 4→16: ~4x faster data collection
TEST_FREQ=5         # 每5个epoch评估一次（原每epoch评估）
SAVE_FREQ=50        # 每50个epoch保存一次（原10）

# M0: Pure Prior (no RL) - 1 seed
# rl_weight_init=0.0 + rl_weight_max=0.0 → action = 0.0*rl + 1.0*prior = pure prior
run_m0() {
    local SEED=$1
    echo "[M0_PURE_PRIOR] seed=$SEED"
    nohup $SPACEROBOT_BIN -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
        --env SpaceRobotQuadArm-v0 \
        --steps-per-epoch $STEPS --max-ep-len $EP_LEN --batch-size $BATCH --n-envs $N_ENVS \
        --test-freq $TEST_FREQ --save-freq $SAVE_FREQ \
        --prior \
        --rl-weight-init 0.0 --rl-weight-max 0.0 \
        --epochs $EPOCHS \
        --seed $SEED \
        --log-dir $LOGDIR/m0_seed${SEED} \
        > $LOGDIR/m0_seed${SEED}_train.log 2>&1 &
    echo "M0_PURE_PRIOR seed=$SEED PID=$!"
}

# M1_v2: Pure RL (no prior) - 1 seed
# --no-prior → prior_normalized = zeros, rl_weight=1.0 → action = 1.0*rl + 0.0*prior
run_m1() {
    local SEED=$1
    echo "[M1_PURE_RL] seed=$SEED"
    nohup $SPACEROBOT_BIN -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
        --env SpaceRobotQuadArm-v0 \
        --steps-per-epoch $STEPS --max-ep-len $EP_LEN --batch-size $BATCH --n-envs $N_ENVS \
        --test-freq $TEST_FREQ --save-freq $SAVE_FREQ \
        --no-prior --rl-weight-init 1.0 --rl-weight-max 1.0 \
        --epochs $EPOCHS \
        --seed $SEED \
        --log-dir $LOGDIR/m1_seed${SEED} \
        > $LOGDIR/m1_seed${SEED}_train.log 2>&1 &
    echo "M1_PURE_RL seed=$SEED PID=$!"
}

# M2_v2: RL + fixed GJM Prior (prior=0.85, RL=0.15) - N seeds
# rl_weight_init=0.15 + growth=1.0 → rl_weight stays at 0.15 forever (fixed)
run_m2() {
    local SEED=$1
    echo "[M2_PRIOR_0.15] seed=$SEED"
    nohup $SPACEROBOT_BIN -u RL_algorithms/Torch/MARL_SAC/sac_quad.py \
        --env SpaceRobotQuadArm-v0 \
        --steps-per-epoch $STEPS --max-ep-len $EP_LEN --batch-size $BATCH --n-envs $N_ENVS \
        --test-freq $TEST_FREQ --save-freq $SAVE_FREQ \
        --prior --rl-weight-init 0.15 --rl-weight-max 0.15 --rl-weight-growth 1.0 \
        --epochs $EPOCHS \
        --seed $SEED \
        --log-dir $LOGDIR/m2_seed${SEED} \
        > $LOGDIR/m2_seed${SEED}_train.log 2>&1 &
    echo "M2_PRIOR_0.15 seed=$SEED PID=$!"
}

echo "==========================================================="
echo "启动 4 个并行实验 (6 个进程)"
echo "==========================================================="
echo "M0: Pure Prior (1 seed)"
echo "M1: Pure RL  (1 seed)"
echo "M2: RL+Prior=0.15 (3 seeds)"
echo "==========================================================="

# Kill old training processes
pkill -f "sac_quad.py" 2>/dev/null
sleep 2

# Clear old log files
rm -f $LOGDIR/m0_seed42_train.log
rm -f $LOGDIR/m1_seed42_train.log
rm -f $LOGDIR/m2_seed1_train.log
rm -f $LOGDIR/m2_seed42_train.log
rm -f $LOGDIR/m2_seed123_train.log

# Launch all 6 processes in parallel
run_m0 42 &
run_m1 42 &
run_m2 1 &
run_m2 42 &
run_m2 123 &
wait

echo ""
echo "==========================================================="
echo "所有实验已启动，后台运行"
echo "==========================================================="
echo "查看进程: ps aux | grep sac_quad"
echo "查看日志: tail -f runs/m0_seed42_train.log"
echo "==========================================================="