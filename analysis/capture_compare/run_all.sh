#!/usr/bin/env bash
set -e
cd /workspace/backup/spacerobot
PY="LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin /workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python"
SEEDS="7000 7001 7002 7003 7004 7005 7006 7007 7008 7009"
eval $PY analysis/capture_compare/run_data.py --seeds $SEEDS
eval $PY analysis/capture_compare/plot_timeseries.py
eval $PY analysis/capture_compare/plot_3d.py
eval $PY analysis/capture_compare/plot_distributions.py
eval $PY analysis/capture_compare/plot_comparison.py
eval $PY analysis/capture_compare/plot_sweeps.py --spins 6 8 10 11.5 --seeds 7000 7001 7002
echo "[run_all] done -> analysis/capture_compare/figures/"
