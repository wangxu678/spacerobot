#!/bin/bash
# 四臂 Reach 任务实验启动脚本
# 对齐文献参数: EfficientLPT (SAC) + SpaceOctopus (四臂)
#
# 用法:
#   bash run_experiments.sh smoke     # 先跑 smoke test 验证
#   bash run_experiments.sh m1        # 启动 M1 基线训练
#   bash run_experiments.sh m2        # 启动 M2 (Prior) 训练
#   bash run_experiments.sh all       # 串行启动 M1 + M2
#   bash run_experiments.sh all-bg    # 后台并行启动 M1 + M2

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Python 环境
PYTHON=/workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/RL_algorithms/Torch/MARL_SAC:$PYTHONPATH"

COMMON_ARGS=(
    --env SpaceRobotQuadArm-v0
    --steps-per-epoch 1000
    --max-ep-len 200
    --pi-lr 1e-3
    --q-lr 5e-4
    --batch-size 256
    --hid 256
    --l 2
    --n-envs 4
)

SMOKE_ARGS=(
    --epochs 10
    --log-dir "$SCRIPT_DIR/runs/reach_smoke"
)

M1_ARGS=(
    --no-prior
    --epochs 5000
    --log-dir "$SCRIPT_DIR/runs/reach_M1"
)

M2_ARGS=(
    --prior
    --epochs 5000
    --log-dir "$SCRIPT_DIR/runs/reach_M2"
)

case "${1:-smoke}" in
    smoke)
        echo "=== Running smoke test (10 epochs) ==="
        $PYTHON RL_algorithms/Torch/MARL_SAC/sac_quad.py "${COMMON_ARGS[@]}" "${SMOKE_ARGS[@]}"
        ;;
    m1)
        echo "=== Starting M1: pure MARL (no prior) ==="
        $PYTHON RL_algorithms/Torch/MARL_SAC/sac_quad.py "${COMMON_ARGS[@]}" "${M1_ARGS[@]}"
        ;;
    m2)
        echo "=== Starting M2: MARL + GJM Prior ==="
        $PYTHON RL_algorithms/Torch/MARL_SAC/sac_quad.py "${COMMON_ARGS[@]}" "${M2_ARGS[@]}"
        ;;
    all)
        echo "=== Running M1 then M2 sequentially ==="
        $PYTHON RL_algorithms/Torch/MARL_SAC/sac_quad.py "${COMMON_ARGS[@]}" "${M1_ARGS[@]}"
        $PYTHON RL_algorithms/Torch/MARL_SAC/sac_quad.py "${COMMON_ARGS[@]}" "${M2_ARGS[@]}"
        ;;
    all-bg)
        echo "=== Starting M1 and M2 in parallel (background) ==="
        nohup $PYTHON RL_algorithms/Torch/MARL_SAC/sac_quad.py "${COMMON_ARGS[@]}" "${M1_ARGS[@]}" \
            > "$SCRIPT_DIR/runs/reach_M1_train.log" 2>&1 &
        M1_PID=$!
        nohup $PYTHON RL_algorithms/Torch/MARL_SAC/sac_quad.py "${COMMON_ARGS[@]}" "${M2_ARGS[@]}" \
            > "$SCRIPT_DIR/runs/reach_M2_train.log" 2>&1 &
        M2_PID=$!
        echo "M1 PID: $M1_PID, M2 PID: $M2_PID"
        echo "Logs: runs/reach_M1_train.log, runs/reach_M2_train.log"
        ;;
    *)
        echo "Usage: $0 {smoke|m1|m2|all|all-bg}"
        exit 1
        ;;
esac
