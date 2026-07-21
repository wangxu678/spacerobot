#!/bin/bash
# Stage-1 双侧臂对接 smoke test：只验证环境、动作、replay/update 入口能否跑通。
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${SPACEROBOT_PYTHON:-python}"
VIDEO_EVERY="${VIDEO_EVERY:-0}"
export PYTHONPATH="$SCRIPT_DIR/../spacerobot-venv/lib/python3.11/site-packages:$SCRIPT_DIR:$SCRIPT_DIR/RL_algorithms/Torch/MARL_SAC:$PYTHONPATH"
export PYTHONUNBUFFERED=1

$PYTHON_BIN RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --task-mode reach \
    --assignment none \
    --steps-per-epoch 20 \
    --epochs 1 \
    --max-ep-len 20 \
    --batch-size 16 \
    --n-envs 1 \
    --test-freq 999 \
    --save-freq 999 \
    --prior \
    --rl-weight-init 0.2 \
    --rl-weight-max 0.2 \
    --rl-weight-growth 1.0 \
    --log-dir runs/stage1_smoke \
    --num-test-episodes 1 \
    --video-every "$VIDEO_EVERY"
