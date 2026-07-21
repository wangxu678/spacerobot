#!/usr/bin/env python3
"""Behavior-cloning warm start for GJM-prior residual policies."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT.parent / "spacerobot-venv" / "lib" / "python3.11" / "site-packages"))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from residual_policy import ACTIVE_ACTION_DIM, ResidualPolicy, full_to_active_action, parse_hidden_sizes


def load_dataset(path: Path, residual_target: str = "zero", hold_only: bool = False):
    data = np.load(path, allow_pickle=True)
    obs = data["observations"].astype(np.float32)
    active_actions = np.asarray([full_to_active_action(action) for action in data["prior_actions"]], dtype=np.float32)
    if residual_target == "zero":
        zero_residual = np.zeros_like(active_actions)
        targets = zero_residual
    elif residual_target == "prior-action":
        targets = active_actions
    else:
        raise ValueError(f"unsupported residual_target={residual_target!r}")
    if hold_only:
        max_hold = data.get("max_hold_docking")
        if max_hold is None:
            raise ValueError("hold_only requested but dataset has no max_hold_docking")
        mask = np.asarray(max_hold, dtype=np.float32) > 0.0
        if np.any(mask):
            obs = obs[mask]
            targets = targets[mask]
    return obs, targets


def behavior_cloning_train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    obs, actions = load_dataset(args.dataset, residual_target=args.residual_target, hold_only=args.hold_only)
    policy = ResidualPolicy(obs_dim=obs.shape[1], action_dim=ACTIVE_ACTION_DIM, hidden_sizes=parse_hidden_sizes(args.hidden_sizes)).to(device)
    dataset = TensorDataset(torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(actions, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    last_loss = 0.0
    for epoch in range(args.epochs):
        losses = []
        for obs_b, action_b in loader:
            obs_b = obs_b.to(device)
            action_b = action_b.to(device)
            pred = policy(obs_b)
            loss = F.mse_loss(pred, action_b) + args.action_l2 * torch.mean(pred ** 2)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        last_loss = float(np.mean(losses)) if losses else 0.0
        if epoch % max(1, args.log_every) == 0 or epoch == args.epochs - 1:
            print(f"epoch={epoch} bc_loss={last_loss:.6f}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "obs_dim": policy.obs_dim,
            "action_dim": policy.action_dim,
            "hidden_sizes": policy.hidden_sizes,
            "dataset": str(args.dataset),
            "bc_loss": last_loss,
            "residual_scale_hint": args.residual_scale_hint,
            "residual_target": args.residual_target,
            "hold_only": bool(args.hold_only),
        },
        args.checkpoint,
    )
    return {"bc_loss": last_loss, "samples": int(obs.shape[0])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/residual_bc.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-sizes", default="128,128")
    parser.add_argument("--action-l2", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--residual-scale-hint", type=float, default=0.10)
    parser.add_argument("--residual-target", choices=("zero", "prior-action"), default="zero")
    parser.add_argument("--hold-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args()

    stats = behavior_cloning_train(args)
    print(f"saved={args.checkpoint} samples={stats['samples']} bc_loss={stats['bc_loss']:.6f}")


if __name__ == "__main__":
    main()
