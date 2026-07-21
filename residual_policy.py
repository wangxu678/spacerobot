#!/usr/bin/env python3
"""Shared residual policy utilities for GJM-prior residual control."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


ACTIVE_ACTION_DIM = 12
FULL_ACTION_DIM = 24


class ResidualPolicy(nn.Module):
    """Small MLP that predicts active-arm residual actions from full observations."""

    def __init__(self, obs_dim: int = 100, action_dim: int = ACTIVE_ACTION_DIM, hidden_sizes: Sequence[int] = (128, 128)):
        super().__init__()
        layers = []
        last_dim = obs_dim
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(last_dim, int(hidden_dim)))
            layers.append(nn.Tanh())
            last_dim = int(hidden_dim)
        output_layer = nn.Linear(last_dim, action_dim)
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)
        self.net = nn.Sequential(*layers)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_sizes = tuple(int(x) for x in hidden_sizes)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


def active_to_full_action(active_action: np.ndarray) -> np.ndarray:
    full = np.zeros(FULL_ACTION_DIM, dtype=np.float64)
    full[:ACTIVE_ACTION_DIM] = np.asarray(active_action, dtype=np.float64)[:ACTIVE_ACTION_DIM]
    return full


def full_to_active_action(full_action: np.ndarray) -> np.ndarray:
    return np.asarray(full_action, dtype=np.float64)[:ACTIVE_ACTION_DIM].copy()


def combine_prior_residual(prior_action: np.ndarray, residual: np.ndarray, residual_scale: float, action_low: np.ndarray, action_high: np.ndarray) -> np.ndarray:
    residual_full = active_to_full_action(residual)
    action = np.asarray(prior_action, dtype=np.float64).copy() + float(residual_scale) * residual_full
    action[ACTIVE_ACTION_DIM:FULL_ACTION_DIM] = 0.0
    return np.clip(action, action_low, action_high)


def residual_action(policy: ResidualPolicy, obs: np.ndarray, device: torch.device | str = "cpu", deterministic: bool = True) -> np.ndarray:
    del deterministic
    policy.eval()
    with torch.no_grad():
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device).unsqueeze(0)
        residual = policy(obs_t).squeeze(0).detach().cpu().numpy()
    return residual.astype(np.float64)


def parse_hidden_sizes(value: str | Iterable[int]) -> Tuple[int, ...]:
    if isinstance(value, str):
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())
    return tuple(int(item) for item in value)


def load_residual_policy(checkpoint: str | Path, device: torch.device | str = "cpu") -> tuple[ResidualPolicy, dict]:
    ckpt = torch.load(checkpoint, map_location=device)
    policy = ResidualPolicy(
        obs_dim=int(ckpt.get("obs_dim", 100)),
        action_dim=int(ckpt.get("action_dim", ACTIVE_ACTION_DIM)),
        hidden_sizes=tuple(ckpt.get("hidden_sizes", (128, 128))),
    )
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.to(device)
    policy.eval()
    return policy, ckpt


def save_residual_policy(path: str | Path, policy: ResidualPolicy, **metadata) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy_state_dict": policy.state_dict(),
        "obs_dim": policy.obs_dim,
        "action_dim": policy.action_dim,
        "hidden_sizes": policy.hidden_sizes,
        **metadata,
    }
    torch.save(payload, output)
