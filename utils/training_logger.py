"""Training Data Logger for Space Robot Quad-Arm RL"""

import os
import csv
import json
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class EpisodeCSVLogger:
    """Writes one CSV row per episode to runs/exp_name/episodes.csv"""

    def __init__(self, log_dir: str):
        self.path = os.path.join(log_dir, "episodes.csv")
        self._file = None
        self._writer = None

    def log(self, data: Dict) -> None:
        """Append a row using csv.writer. Header written if file doesn't exist."""
        file_exists = os.path.exists(self.path)
        self._file = open(self.path, "a", newline="")
        self._writer = csv.writer(self._file)
        if not file_exists:
            self._writer.writerow(["epoch", "episode", "reward", "success",
                                   "grasp_count", "ep_len", "grasp_timing"])
        self._writer.writerow([
            data.get("epoch", ""),
            data.get("episode", ""),
            data.get("reward", ""),
            data.get("success", ""),
            data.get("grasp_count", ""),
            data.get("ep_len", ""),
            data.get("grasp_timing", ""),
        ])
        self._file.flush()
        os.fsync(self._file.fileno())

    def flush(self) -> None:
        """No-op: data is already flushed and fsynced on every log() call."""
        pass

    def close(self) -> None:
        """Close the file handle."""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None


class DomainParamLogger:
    """Writes one JSON line per episode to runs/exp_name/domain_params.jsonl"""

    def __init__(self, log_dir: str):
        self.path = os.path.join(log_dir, "domain_params.jsonl")
        os.makedirs(os.path.dirname(self.path) if os.path.dirname(self.path) else ".", exist_ok=True)

    def log(self, params: Dict) -> None:
        """Append json.dumps(params, sort_keys=True) + newline."""
        with open(self.path, "a") as f:
            f.write(json.dumps(params, sort_keys=True) + "\n")


class TrajectoryRecorder:
    """Records test episode step-by-step data, saves all at epoch end."""

    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        self._current_episode = {
            "obs": [],
            "actions": [],
            "rewards": [],
            "tips": [],
            "goals": [],
            "grasp": [],
        }
        self._episodes: List[Dict] = []

    def start_episode(self) -> None:
        """Reset all lists."""
        self._current_episode = {
            "obs": [],
            "actions": [],
            "rewards": [],
            "tips": [],
            "goals": [],
            "grasp": [],
        }

    def record_step(self, obs: np.ndarray, action: np.ndarray, reward: float,
                    tip_pos: np.ndarray, goal_pos: np.ndarray,
                    grasp_state: List[bool]) -> None:
        """Append one step of data."""
        self._current_episode["obs"].append(obs.astype(np.float32))
        self._current_episode["actions"].append(action.astype(np.float32))
        self._current_episode["rewards"].append(float(reward))
        self._current_episode["tips"].append(tip_pos.astype(np.float32))
        self._current_episode["goals"].append(goal_pos.astype(np.float32))
        self._current_episode["grasp"].append(list(grasp_state))

    def save_episode(self, epoch: int, ep_idx: int) -> None:
        """Cache one episode into self._episodes list."""
        self._episodes.append(dict(self._current_episode))

    def save_all(self, epoch: int) -> None:
        """Save all cached episodes as one compressed npz."""
        if not self._episodes:
            return

        out_dir = os.path.join(self.log_dir, "trajectories")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"epoch{epoch:04d}_traj.npz")

        num_episodes = len(self._episodes)
        data: Dict[str, np.ndarray] = {"num_episodes": np.array(num_episodes, dtype=np.int32)}

        for i, ep in enumerate(self._episodes):
            for key, val in ep.items():
                arr = np.array(val, dtype=np.float32)
                data[f"ep{i}_{key}"] = arr

        np.savez_compressed(out_path, **data)
        self._episodes.clear()


class VideoRenderer:
    """Mujoco rgb_array to ffmpeg mp4."""

    def __init__(self, log_dir: str, fps: int = 30):
        self.log_dir = log_dir
        self.fps = fps
        self._frames: List[np.ndarray] = []

    def start_episode(self) -> None:
        """Reset frame list."""
        self._frames.clear()

    def add_frame(self, rgb_array: np.ndarray) -> None:
        """Append one frame (H, W, 3) uint8."""
        self._frames.append(rgb_array.astype(np.uint8))

    def save_episode(self, epoch: int, ep_idx: int) -> None:
        """Save frames as MP4 via ffmpeg."""
        if not self._frames:
            return

        # Import PIL inside method as required
        from PIL import Image

        out_dir = os.path.join(self.log_dir, "videos")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, f"epoch{epoch:04d}_ep{ep_idx:02d}.mp4")

        tmp_dir = tempfile.mkdtemp()
        try:
            for j, frame in enumerate(self._frames):
                img = Image.fromarray(frame)
                img.save(os.path.join(tmp_dir, f"frame_{j:04d}.png"))

            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-framerate", str(self.fps),
                    "-i", os.path.join(tmp_dir, "frame_%04d.png"),
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-crf", "23",
                    output_path,
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                print(f"ffmpeg error: {result.stderr}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        self._frames.clear()


class TrainingLogger:
    """Facade owning all four loggers."""

    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir

        self.ep_csv = EpisodeCSVLogger(log_dir)
        self.domain_params = DomainParamLogger(log_dir)
        self.traj_rec = TrajectoryRecorder(log_dir)

    def on_episode_end(self, data: Dict) -> None:
        """Calls ep_csv.log(data)."""
        self.ep_csv.log(data)

    def on_test_episode(self, epoch: int, ep_idx: int, successes: List[bool],
                       rewards: List[float], grasp_counts: List[int],
                       grasp_timings: List[float]) -> None:
        """Logs to CSV + saves trajectories."""
        # Build one row per test episode
        for i, (success, reward, gc, gt) in enumerate(zip(successes, rewards, grasp_counts, grasp_timings)):
            self.ep_csv.log({
                "epoch": epoch,
                "episode": ep_idx + i,
                "reward": reward,
                "success": success,
                "grasp_count": gc,
                "ep_len": "",
                "grasp_timing": gt,
            })
        # Record success of first test episode into trajectory recorder
        # (called externally when traj_rec.start_episode / record_step are used)
        # save_episode is called externally after each test episode
        _ = successes  # suppress unused warning

    def on_epoch_end(self, epoch: int) -> None:
        """Calls traj_rec.save_all(epoch)."""
        self.traj_rec.save_all(epoch)
