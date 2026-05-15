#!/bin/bash
export LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH
exec /workspace/IsaacLab/data/miniconda/envs/spacerobot/bin/python "$@"