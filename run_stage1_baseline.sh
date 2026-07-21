#!/bin/bash
# Stage-1 双侧臂对接：纯 MARL 基线
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${SPACEROBOT_PYTHON:-python}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-200}"
STEPS="${STEPS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_EP_LEN="${MAX_EP_LEN:-200}"
TEST_FREQ="${TEST_FREQ:-5}"
SAVE_FREQ="${SAVE_FREQ:-25}"
TEST_EPISODES="${TEST_EPISODES:-1}"
VIDEO_EVERY="${VIDEO_EVERY:-0}"
EVENT_REWARD_SCALE="${EVENT_REWARD_SCALE:-1.0}"
export PYTHONPATH="$SCRIPT_DIR/../spacerobot-venv/lib/python3.11/site-packages:$SCRIPT_DIR:$SCRIPT_DIR/RL_algorithms/Torch/MARL_SAC:$PYTHONPATH"
export PYTHONUNBUFFERED=1

$PYTHON_BIN RL_algorithms/Torch/MARL_SAC/sac_quad.py \
    --env SpaceRobotQuadArm-v0 \
    --task-mode reach \
    --assignment none \
    --steps-per-epoch "$STEPS" \
    --epochs "$EPOCHS" \
    --max-ep-len "$MAX_EP_LEN" \
    --batch-size "$BATCH_SIZE" \
    --n-envs 1 \
    --test-freq "$TEST_FREQ" \
    --save-freq "$SAVE_FREQ" \
    --seed "$SEED" \
    --no-prior \
    --event-reward-scale "$EVENT_REWARD_SCALE" \
    --log-dir "runs/stage1_baseline_event${EVENT_REWARD_SCALE}_seed${SEED}" \
    --num-test-episodes "$TEST_EPISODES" \
    --video-every "$VIDEO_EVERY"
