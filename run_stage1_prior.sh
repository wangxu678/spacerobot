#!/bin/bash
# Stage-1 双侧臂对接：GJM prior + MARL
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
RL_WEIGHT="${RL_WEIGHT:-0.2}"
# 独立控制 RL_WEIGHT 的 init / max / growth，让 ramp 实验不再被 RL_WEIGHT 同步绑定
RL_WEIGHT_INIT="${RL_WEIGHT_INIT:-$RL_WEIGHT}"
RL_WEIGHT_MAX="${RL_WEIGHT_MAX:-$RL_WEIGHT}"
RL_WEIGHT_GROWTH="${RL_WEIGHT_GROWTH:-1.0}"
RL_WEIGHT_ADDITIVE="${RL_WEIGHT_ADDITIVE:-false}"
RESIDUAL_ACTION="${RESIDUAL_ACTION:-false}"
RESIDUAL_ACT_SCALE="${RESIDUAL_ACT_SCALE:-1.0}"
ORI_WEIGHT_SCALE="${ORI_WEIGHT_SCALE:-1.0}"
EVENT_REWARD_SCALE="${EVENT_REWARD_SCALE:-1.0}"
PRIOR_SCALE_FACTOR="${PRIOR_SCALE_FACTOR:-1.0}"
PRIOR_GAIN="${PRIOR_GAIN:-1.0}"
SUCCESS_MODE="${SUCCESS_MODE:-docking_hold}"
PRIOR_WARMSTART_EPOCHS="${PRIOR_WARMSTART_EPOCHS:-0}"
BC_WARMSTART="${BC_WARMSTART:-false}"
BC_LR="${BC_LR:-0.001}"
BC_UPDATES_PER_STEP="${BC_UPDATES_PER_STEP:-1}"
PRIOR_REG_LAMBDA="${PRIOR_REG_LAMBDA:-0.0}"
TEST_EPISODES="${TEST_EPISODES:-1}"
VIDEO_EVERY="${VIDEO_EVERY:-0}"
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
    --prior \
    --rl-weight-init "$RL_WEIGHT_INIT" \
    --rl-weight-max "$RL_WEIGHT_MAX" \
    --rl-weight-growth "$RL_WEIGHT_GROWTH" \
    $([ "$RL_WEIGHT_ADDITIVE" = "true" ] && echo "--rl-weight-additive") \
    $([ "$RESIDUAL_ACTION" = "true" ] && echo "--residual-action") \
    --residual-act-scale "$RESIDUAL_ACT_SCALE" \
    $([ "$BC_WARMSTART" = "true" ] && echo "--bc-warmstart --bc-lr $BC_LR --bc-updates-per-step $BC_UPDATES_PER_STEP") \
    --ori-weight-scale "$ORI_WEIGHT_SCALE" \
    --event-reward-scale "$EVENT_REWARD_SCALE" \
    --success-mode "$SUCCESS_MODE" \
    --prior-scale-factor "$PRIOR_SCALE_FACTOR" \
    --prior-gain "$PRIOR_GAIN" \
    --prior-warmstart-epochs "$PRIOR_WARMSTART_EPOCHS" \
    --prior-reg-lambda "$PRIOR_REG_LAMBDA" \
    --log-dir "runs/stage1_prior_wInit${RL_WEIGHT_INIT}_wMax${RL_WEIGHT_MAX}_wGr${RL_WEIGHT_GROWTH}_ori${ORI_WEIGHT_SCALE}_event${EVENT_REWARD_SCALE}_ps${PRIOR_SCALE_FACTOR}_g${PRIOR_GAIN}_ws${PRIOR_WARMSTART_EPOCHS}_reg${PRIOR_REG_LAMBDA}_seed${SEED}" \
    --num-test-episodes "$TEST_EPISODES" \
    --video-every "$VIDEO_EVERY"
