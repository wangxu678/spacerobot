#!/bin/bash
# ============================================
# 4090 云服务器部署脚本
# SpaceRobotEnv MARL 训练环境配置
# ============================================

set -e

echo "=========================================="
echo "SpaceRobotEnv 4090 部署脚本"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# ============================================
# 第1步：系统依赖
# ============================================
echo ""
echo "[1/6] 安装系统依赖..."
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    libgl1-mesa-glx \
    libgl1-mesa-dev \
    libosmesa6-dev \
    patchelf \
    python3-dev \
    python3-pip \
    python3-venv \
    xorg \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxi6 \
    wget \
    curl \
    htop \
    tmux

echo "✓ 系统依赖安装完成"

# ============================================
# 第2步：安装 Miniconda
# ============================================
echo ""
echo "[2/6] 安装 Miniconda..."
if [ ! -d "$HOME/miniconda3" ]; then
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p $HOME/miniconda3
    rm /tmp/miniconda.sh

    # 初始化bash
    eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
    conda init bash
fi
echo "✓ Miniconda 安装完成"

# ============================================
# 第3步：创建 conda 环境
# ============================================
echo ""
echo "[3/6] 创建 conda 环境..."
source $HOME/miniconda3/etc/profile.d/conda.sh

conda create -n spacerobot python=3.10 -y
conda activate spacerobot

echo "✓ conda 环境创建完成"

# ============================================
# 第4步：安装 PyTorch (CUDA 11.8)
# ============================================
echo ""
echo "[4/6] 安装 PyTorch with CUDA..."
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# 验证CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo "✓ PyTorch 安装完成"

# ============================================
# 第5步：安装项目依赖
# ============================================
echo ""
echo "[5/6] 安装项目依赖..."
pip install \
    gym==0.25.2 \
    mujoco-py==2.1.2.14 \
    numpy==1.23.5 \
    scipy \
    tensorboard \
    pynput \
    matplotlib

# 安装 mujoco
MUJOCO_VERSION="210"
MUJOCO_DIR="$HOME/.mujoco"
if [ ! -d "$MUJOCO_DIR" ]; then
    mkdir -p $MUJOCO_DIR
    wget https://github.com/google-deepmind/mujoco/releases/download/$MUJOCO_VERSION/mujoco$MUJOCO_VERSION-linux-x86_64.tar.gz -O /tmp/mujoco.tar.gz
    tar -xzf /tmp/mujoco.tar.gz -C $MUJOCO_DIR
    rm /tmp/mujoco.tar.gz
fi

# 设置环境变量
echo 'export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH' >> ~/.bashrc

echo "✓ 项目依赖安装完成"

# ============================================
# 第6步：克隆项目并安装
# ============================================
echo ""
echo "[6/6] 克隆项目..."
if [ ! -d "SpaceRobotEnv" ]; then
    git clone https://github.com/YOUR_USERNAME/SpaceRobotEnv.git
fi

cd SpaceRobotEnv
pip install -e .

echo "✓ 项目安装完成"

# ============================================
# 验证安装
# ============================================
echo ""
echo "=========================================="
echo "验证环境..."
echo "=========================================="

python -c "
import torch
import gym
import SpaceRobotEnv
from utils.quad_arm_gjm_prior import QuadArmGJMPrior
from utils.task_assignment import ScoreCalculator, DifferentiableAssignment

print('✓ 所有模块导入成功')
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
print(f'  Gym: {gym.__version__}')

# 测试环境
env = gym.make('SpaceRobotCaptureRepair-v0')
obs = env.reset()
print(f'  环境观测维度: {obs[\"observation\"].shape}')
env.close()
print('✓ 环境测试成功')
"

echo ""
echo "=========================================="
echo "✅ 部署完成！"
echo "=========================================="
echo ""
echo "激活环境: conda activate spacerobot"
echo "运行实验: cd SpaceRobotEnv && ./run_experiments.sh"
echo "查看TensorBoard: tensorboard --logdir runs/ --port 6006"
echo ""
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
