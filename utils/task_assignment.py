"""
Task Assignment Module for Multi-Arm Space Robot
任务分配模块：分数计算 + 可微分配(Sinkhorn) + 贪心/Hungarian基线

核心组件：
  1. ScoreCalculator: 可学习的(臂,目标)分数网络
  2. DifferentiableAssignment: Sinkhorn可微分配
  3. greedy_assignment: 贪心基线（基于距离）
  4. hungarian_assignment: Hungarian最优匹配基线
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class ScoreCalculator(nn.Module):
    """
    可学习的分配分数计算器
    输入: tip_positions (batch, 4, 3), goal_positions (batch, 4, 3)
    输出: scores (batch, 4, 4)，S[i,j] = 臂i到目标j的分数
    """

    def __init__(self, hidden_dim=64):
        super().__init__()
        # 输入6D = tip_pos(3) + goal_pos(3)
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tip_positions, goal_positions):
        """
        Args:
            tip_positions: (batch, 4, 3)
            goal_positions: (batch, 4, 3)
        Returns:
            scores: (batch, 4, 4)
        """
        batch_size = tip_positions.shape[0]
        device = tip_positions.device
        scores = torch.zeros(batch_size, 4, 4, device=device)

        for i in range(4):
            for j in range(4):
                feat = torch.cat([tip_positions[:, i], goal_positions[:, j]], dim=1)
                scores[:, i, j] = self.net(feat).squeeze(-1)

        # 加入距离先验（距离越近分数越高）
        distances = torch.cdist(tip_positions, goal_positions)  # (batch, 4, 4)
        dist_scores = -distances
        scores = scores + 0.5 * dist_scores

        return scores


class DifferentiableAssignment(nn.Module):
    """
    可微任务分配模块（Sinkhorn算法）

    输入: scores (batch, 4, 4) 或 (4, 4)
    输出: 软分配矩阵 A (batch, 4, 4)，A[i,j]∈[0,1]，行和≈1，列和≈1
    """

    def __init__(self, num_arms=4, temperature=1.0, num_iters=10):
        super().__init__()
        self.num_arms = num_arms
        self.temperature = temperature
        self.num_iters = num_iters

    def forward(self, scores):
        """
        Sinkhorn迭代：可微的双随机矩阵
        """
        S = scores / self.temperature

        if S.dim() == 2:
            # 单样本: (4, 4)
            A = F.softmax(S, dim=-1)
            for _ in range(self.num_iters):
                A = A / (A.sum(dim=1, keepdim=True) + 1e-8)
                A = A / (A.sum(dim=0, keepdim=True) + 1e-8)
        else:
            # batch: (batch, 4, 4)
            A = F.softmax(S, dim=-1)
            for _ in range(self.num_iters):
                A = A / (A.sum(dim=2, keepdim=True) + 1e-8)
                A = A / (A.sum(dim=1, keepdim=True) + 1e-8)

        return A

    def get_hard_assignment(self, scores):
        """
        Hungarian算法输出硬分配（推理用，不可微）
        """
        if scores.dim() == 3:
            batch_size = scores.shape[0]
            hard_ass = torch.zeros_like(scores)
            for b in range(batch_size):
                row_ind, col_ind = linear_sum_assignment(
                    -scores[b].detach().cpu().numpy()
                )
                hard_ass[b, row_ind, col_ind] = 1.0
            return hard_ass
        else:
            row_ind, col_ind = linear_sum_assignment(
                -scores.detach().cpu().numpy()
            )
            hard_ass = torch.zeros_like(scores)
            hard_ass[row_ind, col_ind] = 1.0
            return hard_ass


def greedy_assignment(tip_positions, goal_positions):
    """
    贪心分配（基线）：基于距离的Hungarian最优匹配

    Args:
        tip_positions: (4, 3) numpy
        goal_positions: (4, 3) numpy
    Returns:
        assignment: (4, 4) numpy，硬分配矩阵
    """
    distances = np.linalg.norm(
        tip_positions[:, np.newaxis, :] - goal_positions[np.newaxis, :, :],
        axis=2,
    )
    row_ind, col_ind = linear_sum_assignment(distances)
    assignment = np.zeros((4, 4))
    assignment[row_ind, col_ind] = 1.0
    return assignment


def random_assignment(num_arms=4):
    """
    随机分配（基线）：随机打乱的排列矩阵
    """
    perm = np.random.permutation(num_arms)
    assignment = np.zeros((num_arms, num_arms))
    assignment[np.arange(num_arms), perm] = 1.0
    return assignment


def fixed_assignment(arm_indices=None, goal_indices=None, num_arms=4):
    """
    固定分配（基线）：arm[i] → goal[i]

    Args:
        arm_indices: None则使用默认 [0,1,2,3]
        goal_indices: None则使用默认 [0,1,2,3]
    """
    if arm_indices is None:
        arm_indices = list(range(num_arms))
    if goal_indices is None:
        goal_indices = list(range(num_arms))
    assignment = np.zeros((num_arms, num_arms))
    assignment[arm_indices, goal_indices] = 1.0
    return assignment
