# 4090 云服务器部署指南

## 📋 快速开始

### 1. 上传代码到 GitHub

在你的本地机器执行：

```bash
# 进入项目目录
cd /home/wangxu/school/SpaceRobotEnv

# 创建 GitHub 仓库（首次）
# 在 GitHub 上创建新仓库：SpaceRobotEnv
# 不要初始化 README、.gitignore、license

# 提交代码
git add .
git commit -m "feat: 添加四臂空间机器人MARL训练框架

- SAC + CTDE 架构实现
- GJM逆运动学先验引导
- 可学习任务分配（Sinkhorn）
- CaptureRepair两阶段任务
- 完整训练脚本和文档"

# 推送到 GitHub
git remote add origin https://github.com/YOUR_USERNAME/SpaceRobotEnv.git
git branch -M main
git push -u origin main
```

### 2. 在 4090 云服务器上部署

```bash
# SSH 登录云服务器
ssh user@your-server-ip

# 下载部署脚本
wget https://raw.githubusercontent.com/YOUR_USERNAME/SpaceRobotEnv/main/deploy_4090.sh

# 运行部署脚本
chmod +x deploy_4090.sh
./deploy_4090.sh
```

**部署脚本会自动安装**：
- ✅ Miniconda
- ✅ PyTorch 2.0.1 with CUDA 11.8
- ✅ MuJoCo 210
- ✅ 所有项目依赖

### 3. 运行实验

```bash
# 激活环境
conda activate spacerobot

# 进入项目
cd SpaceRobotEnv

# 运行 M1-M3 实验（50 epochs）
./run_experiments.sh

# 或者手动运行单个实验
python sac_quad.py \
    --env SpaceRobotCaptureRepair-v0 \
    --task-mode capture_repair \
    --no-prior \
    --assignment none \
    --epochs 50 \
    --log-dir runs/M1_baseline
```

---

## 🚀 4090 性能预估

### 训练速度对比

| 环境 | CPU (你的电脑) | RTX 4090 | 加速比 |
|------|---------------|----------|--------|
| 单epoch | ~16分钟 | ~4分钟 | 4x |
| 50 epochs | ~13小时 | ~3.5小时 | 4x |
| 200 epochs | ~52小时 | ~13小时 | 4x |

### 显存需求

- **模型大小**: ~3MB（4个Actor + 1个Critic）
- **Batch 256**: ~50MB
- **Replay Buffer**: ~4GB（1M × 136D × 4 bytes）
- **总显存占用**: ~5GB（4090有24GB，绰绰有余）

---

## 🔧 手动部署步骤（可选）

如果自动脚本不工作，可以手动部署：

### 1. 安装 Miniconda

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda init bash
source ~/.bashrc
```

### 2. 创建环境

```bash
conda create -n spacerobot python=3.10 -y
conda activate spacerobot
```

### 3. 安装 PyTorch

```bash
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

### 4. 安装 MuJoCo

```bash
# 下载 MuJoCo 210
mkdir -p $HOME/.mujoco
wget https://github.com/google-deepmind/mujoco/releases/download/210/mujoco210-linux-x86_64.tar.gz
tar -xzf mujoco210-linux-x86_64.tar.gz -C $HOME/.mujoco

# 设置环境变量
echo 'export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### 5. 安装依赖

```bash
pip install \
    mujoco-py==2.1.2.14 \
    gym==0.25.2 \
    numpy==1.23.5 \
    scipy \
    tensorboard \
    pynput
```

### 6. 克隆并安装项目

```bash
git clone https://github.com/YOUR_USERNAME/SpaceRobotEnv.git
cd SpaceRobotEnv
pip install -e .
```

---

## 📊 监控训练

### 方法1：TensorBoard（推荐）

```bash
# 在服务器上启动 TensorBoard
tensorboard --logdir runs/ --port 6006 --bind_all

# 本地浏览器访问
# http://your-server-ip:6006
```

### 方法2：实时日志

```bash
# 查看训练日志
tail -f logs/M1_baseline_*.log

# 或者查看所有实验
tail -f experiment_master.log
```

### 方法3：使用 tmux

```bash
# 创建 tmux 会话
tmux new -s training

# 运行实验
./run_experiments.sh

# 分离会话: Ctrl+B, D
# 重新连接: tmux attach -t training
```

---

## 🐛 常见问题

### 1. MuJoCo 编译错误

```bash
# 确保安装了编译工具
sudo apt-get install -y build-essential cmake patchelf

# 重新安装 mujoco-py
pip uninstall mujoco-py
pip install mujoco-py==2.1.2.14
```

### 2. CUDA 找不到

```bash
# 检查 NVIDIA 驱动
nvidia-smi

# 检查 CUDA 版本
nvcc --version

# 重新安装 PyTorch with CUDA
pip uninstall torch
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

### 3. 内存不足

```bash
# 减小 batch size（修改 sac_quad.py 或命令行参数）
python sac_quad.py --batch-size 128 ...

# 或者减小 replay buffer
python sac_quad.py --replay-size 500000 ...
```

### 4. 文件权限问题

```bash
chmod +x run_experiments.sh
chmod +x deploy_4090.sh
```

---

## 📝 实验配置

### M1-M3 配置（当前）

| ID | Prior | Assignment | Epochs | 预计时间 |
|----|-------|------------|--------|----------|
| M1 | ✗ | none | 50 | ~3.5小时 |
| M2 | ✓ | none | 50 | ~3.5小时 |
| M3 | ✗ | greedy | 50 | ~3.5小时 |

### 完整实验（建议）

| ID | Prior | Assignment | Epochs | 预计时间 |
|----|-------|------------|--------|----------|
| M1 | ✗ | none | 200 | ~13小时 |
| M2 | ✓ | none | 200 | ~13小时 |
| M3 | ✗ | greedy | 200 | ~13小时 |
| M4 | ✓ | greedy | 200 | ~13小时 |
| M5 | ✓ | learned | 200 | ~13小时 |
| M6 | ✓ | random | 200 | ~13小时 |

**总计**: 6 × 13 = 78小时（约3.5天）

---

## 💡 优化建议

### 1. 使用 screen/tmux 避免中断

```bash
# 使用 screen
screen -S training
./run_experiments.sh
# Ctrl+A+D 分离

# 使用 tmux
tmux new -s training
./run_experiments.sh
# Ctrl+B+D 分离
```

### 2. 并行运行实验（如果有多个GPU）

```bash
# GPU 0: M1
CUDA_VISIBLE_DEVICES=0 ./run_experiments_m1.sh &

# GPU 1: M2
CUDA_VISIBLE_DEVICES=1 ./run_experiments_m2.sh &

# GPU 2: M3
CUDA_VISIBLE_DEVICES=2 ./run_experiments_m3.sh &
```

### 3. 自动化结果收集

```bash
# 训练完成后自动打包结果
tar -czf results_M1_M2_M3_$(date +%Y%m%d).tar.gz runs/ logs/

# 上传到 Google Drive 或其他存储
```

---

## 📚 相关文档

- [CODE_REVIEW_REPORT.md](CODE_REVIEW_REPORT.md) - 代码审查报告
- [TEST_REPORT.md](TEST_REPORT.md) - 端到端测试报告
- [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) - 实验记录模板
- [VIEWER_MANUAL.md](VIEWER_MANUAL.md) - 可视化工具使用手册

---

**祝训练顺利！** 🚀
