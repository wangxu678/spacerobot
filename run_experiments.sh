#!/bin/bash
# M1-M3 实验启动脚本
# 生成时间: 2026-05-09

set -e  # 遇到错误立即退出

EPOCHS=50
ENV="SpaceRobotCaptureRepair-v0"
TASK_MODE="capture_repair"

echo "=========================================="
echo "四臂空间机器人 MARL 实验 (M1-M3)"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""

# M1: 纯RL基线
echo "[1/3] 启动 M1 实验 (纯RL基线)..."
echo "配置: --no-prior --assignment none"
echo "日志目录: runs/M1_baseline"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env $ENV \
    --task-mode $TASK_MODE \
    --no-prior \
    --assignment none \
    --epochs $EPOCHS \
    --log-dir runs/M1_baseline \
    2>&1 | tee logs/M1_baseline_$(date +%Y%m%d_%H%M%S).log
echo "M1 完成时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# M2: Prior引导
echo "[2/3] 启动 M2 实验 (Prior引导)..."
echo "配置: --prior --assignment none"
echo "日志目录: runs/M2_prior"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env $ENV \
    --task-mode $TASK_MODE \
    --prior \
    --assignment none \
    --epochs $EPOCHS \
    --log-dir runs/M2_prior \
    2>&1 | tee logs/M2_prior_$(date +%Y%m%d_%H%M%S).log
echo "M2 完成时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# M3: 贪心分配
echo "[3/3] 启动 M3 实验 (贪心分配)..."
echo "配置: --no-prior --assignment greedy"
echo "日志目录: runs/M3_greedy"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
python RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env $ENV \
    --task-mode $TASK_MODE \
    --no-prior \
    --assignment greedy \
    --epochs $EPOCHS \
    --log-dir runs/M3_greedy \
    2>&1 | tee logs/M3_greedy_$(date +%Y%m%d_%H%M%S).log
echo "M3 完成时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

echo "=========================================="
echo "所有实验完成！"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""
echo "日志位置:"
echo "  - TensorBoard: runs/M1_baseline, runs/M2_prior, runs/M3_greedy"
echo "  - 训练日志: logs/*.log"
echo ""
echo "查看结果:"
echo "  tensorboard --logdir runs/ --port 6006"
