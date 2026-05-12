"""
Unit tests for utils/training_logger.py
训练日志模块的单元测试
"""
import os
import tempfile
import json
import shutil
import unittest

import numpy as np
import pytest

from utils.training_logger import (
    EpisodeCSVLogger, DomainParamLogger, TrajectoryRecorder,
    VideoRenderer, TrainingLogger
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _check_mujoco_available():
    try:
        import mujoco_py  # noqa: F401
        return True
    except ImportError:
        return False


def _check_pil_available():
    try:
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


def _check_ffmpeg_available():
    return shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------------------
# EpisodeCSVLogger tests
# ---------------------------------------------------------------------------

class TestEpisodeCSVLogger:
    def test_log_creates_file_and_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "episodes.csv")
            # File should not exist yet
            assert not os.path.exists(log_path)

            logger = EpisodeCSVLogger(tmpdir)

            # After __init__, file should exist and have header
            assert os.path.exists(log_path)
            # Need to close first so the header buffer is flushed to disk
            logger.close()
            with open(log_path, "r") as f:
                content = f.read()
            assert "epoch" in content
            assert "reward" in content
            assert "success" in content

    def test_log_appends_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = EpisodeCSVLogger(tmpdir)

            logger.log({"epoch": 1, "episode": 0, "reward": 10.0,
                         "success": True, "grasp_count": 2,
                         "ep_len": 100, "grasp_timing": 0.5})
            logger.log({"epoch": 1, "episode": 1, "reward": 20.0,
                         "success": False, "grasp_count": 1,
                         "ep_len": 80, "grasp_timing": 0.3})
            logger.close()

            with open(logger.path, "r") as f:
                lines = f.readlines()
            # header + 2 data rows
            assert len(lines) == 3

    def test_flush_works(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = EpisodeCSVLogger(tmpdir)
            logger.log({"epoch": 1, "episode": 0, "reward": 1.0,
                         "success": False, "grasp_count": 0,
                         "ep_len": 50, "grasp_timing": 0.0})
            # flush() should not raise
            logger.flush()
            logger.close()

    def test_close_works(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = EpisodeCSVLogger(tmpdir)
            logger.close()
            # After close, file handle should be None
            assert logger._file is None
            assert logger._writer is None

    def test_file_contains_expected_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = EpisodeCSVLogger(tmpdir)

            row1 = {"epoch": 5, "episode": 2, "reward": 123.456,
                    "success": True, "grasp_count": 3,
                    "ep_len": 200, "grasp_timing": 1.23}
            row2 = {"epoch": 5, "episode": 3, "reward": -10.0,
                    "success": False, "grasp_count": 0,
                    "ep_len": 150, "grasp_timing": 0.0}

            logger.log(row1)
            logger.log(row2)
            logger.close()

            with open(logger.path, "r") as f:
                reader = list(csv.reader(f))

            assert len(reader) == 3  # header + 2 rows
            # Check second row
            r = reader[1]
            assert r[0] == "5"
            assert r[1] == "2"
            assert r[2] == "123.456"
            assert r[3] == "True"
            assert r[4] == "3"
            assert r[5] == "200"
            assert r[6] == "1.23"
            # Check third row
            r = reader[2]
            assert r[0] == "5"
            assert r[1] == "3"
            assert r[2] == "-10.0"
            assert r[3] == "False"


import csv  # used in test_file_contains_expected_data


# ---------------------------------------------------------------------------
# DomainParamLogger tests
# ---------------------------------------------------------------------------

class TestDomainParamLogger:
    def test_log_creates_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = os.path.join(tmpdir, "domain_params.jsonl")
            assert not os.path.exists(log_path)

            logger = DomainParamLogger(tmpdir)
            logger.log({"mass": 1.0, "damping": 0.1})

            assert os.path.exists(log_path)
            # DomainParamLogger has no close() method — verified no AttributeError

    def test_log_writes_jsonl_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = DomainParamLogger(tmpdir)

            params = {"mass": 2.5, "friction": 0.5, "kp": 100.0}
            logger.log(params)
            logger.log({"mass": 3.0, "friction": 0.6, "kp": 120.0})

            with open(logger.path, "r") as f:
                for line_num, line in enumerate(f, 1):
                    parsed = json.loads(line.strip())
                    assert isinstance(parsed, dict)
                    assert "mass" in parsed
                    assert "friction" in parsed
                    assert "kp" in parsed

    def test_log_appends_lines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = DomainParamLogger(tmpdir)

            logger.log({"step": 1})
            logger.log({"step": 2})
            logger.log({"step": 3})

            with open(logger.path, "r") as f:
                lines = [l for l in f if l.strip()]
            assert len(lines) == 3


# ---------------------------------------------------------------------------
# TrajectoryRecorder tests
# ---------------------------------------------------------------------------

class TestTrajectoryRecorder:
    def test_start_episode_resets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = TrajectoryRecorder(tmpdir)

            # Add some fake data
            obs = np.random.randn(10)
            action = np.random.randn(4)
            rec._current_episode["obs"].append(obs)
            rec._current_episode["actions"].append(action)

            # start_episode should clear
            rec.start_episode()

            assert rec._current_episode["obs"] == []
            assert rec._current_episode["actions"] == []
            assert rec._current_episode["rewards"] == []

    def test_record_step_accumulates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = TrajectoryRecorder(tmpdir)

            obs = np.random.randn(10).astype(np.float32)
            action = np.random.randn(4).astype(np.float32)
            reward = -0.5
            tip = np.random.randn(3).astype(np.float32)
            goal = np.random.randn(3).astype(np.float32)
            grasp = [True, False]

            rec.record_step(obs, action, reward, tip, goal, grasp)

            assert len(rec._current_episode["obs"]) == 1
            assert len(rec._current_episode["actions"]) == 1
            assert len(rec._current_episode["rewards"]) == 1
            assert len(rec._current_episode["tips"]) == 1
            assert len(rec._current_episode["goals"]) == 1
            assert len(rec._current_episode["grasp"]) == 1

            # Second step
            rec.record_step(obs * 2, action * 2, reward * 2, tip * 2, goal * 2, [False, True])
            assert len(rec._current_episode["obs"]) == 2

    def test_save_episode_caches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = TrajectoryRecorder(tmpdir)

            obs = np.random.randn(10)
            action = np.random.randn(4)
            rec.record_step(obs, action, 0.0,
                           np.zeros(3), np.zeros(3), [False])

            assert len(rec._episodes) == 0
            rec.save_episode(epoch=0, ep_idx=0)
            assert len(rec._episodes) == 1
            assert "obs" in rec._episodes[0]
            assert "actions" in rec._episodes[0]

            # Save another
            rec.start_episode()
            rec.record_step(obs, action, 1.0,
                           np.zeros(3), np.zeros(3), [True])
            rec.save_episode(epoch=0, ep_idx=1)
            assert len(rec._episodes) == 2

    def test_save_all_produces_npz(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = TrajectoryRecorder(tmpdir)

            # Record one episode
            obs = np.random.randn(10)
            action = np.random.randn(4)
            rec.record_step(obs, action, 1.0,
                           np.zeros(3), np.zeros(3), [True])
            rec.save_episode(epoch=0, ep_idx=0)

            assert len(rec._episodes) == 1

            out_dir = os.path.join(tmpdir, "trajectories")
            rec.save_all(epoch=0)

            npz_path = os.path.join(out_dir, "epoch0000_traj.npz")
            assert os.path.exists(npz_path)

            # Check keys in npz
            data = np.load(npz_path)
            assert "num_episodes" in data
            assert data["num_episodes"].item() == 1

    def test_npz_contains_expected_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rec = TrajectoryRecorder(tmpdir)

            obs = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            action = np.array([0.1, 0.2], dtype=np.float32)
            reward = 5.0
            tip = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            goal = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            grasp = [True, True]

            rec.record_step(obs, action, reward, tip, goal, grasp)
            rec.save_episode(epoch=1, ep_idx=0)
            rec.save_all(epoch=1)

            npz_path = os.path.join(tmpdir, "trajectories", "epoch0001_traj.npz")
            data = np.load(npz_path)

            assert data["num_episodes"].item() == 1

            obs_arr = data["ep0_obs"]
            assert obs_arr.shape == (1, 3)
            assert np.allclose(obs_arr[0], [1.0, 2.0, 3.0])

            rewards_arr = data["ep0_rewards"]
            assert np.allclose(rewards_arr, [5.0])


# ---------------------------------------------------------------------------
# VideoRenderer tests
# ---------------------------------------------------------------------------

_video_skip = pytest.mark.skipif(
    not (_check_ffmpeg_available() and _check_pil_available()),
    reason="ffmpeg and/or PIL not available"
)

class TestVideoRenderer:
    @_video_skip
    def test_start_episode_resets_frames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            renderer = VideoRenderer(tmpdir)

            # Add fake frames
            frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            renderer.add_frame(frame)
            renderer.add_frame(frame)
            assert len(renderer._frames) == 2

            renderer.start_episode()
            assert len(renderer._frames) == 0

    @_video_skip
    def test_add_frame_accumulates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            renderer = VideoRenderer(tmpdir)

            frame1 = np.zeros((48, 64, 3), dtype=np.uint8)
            frame2 = np.ones((48, 64, 3), dtype=np.uint8) * 255

            renderer.add_frame(frame1)
            assert len(renderer._frames) == 1

            renderer.add_frame(frame2)
            assert len(renderer._frames) == 2

    @_video_skip
    def test_save_episode_creates_mp4(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            renderer = VideoRenderer(tmpdir)

            frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            renderer.add_frame(frame)
            renderer.add_frame(frame)
            renderer.add_frame(frame)

            out_dir = os.path.join(tmpdir, "videos")
            renderer.save_episode(epoch=0, ep_idx=0)

            mp4_path = os.path.join(out_dir, "epoch0000_ep00.mp4")
            assert os.path.exists(mp4_path)

            file_size = os.path.getsize(mp4_path)
            assert file_size > 0, "MP4 file should be non-empty"

    @_video_skip
    def test_save_episode_no_frames_no_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            renderer = VideoRenderer(tmpdir)

            # No frames added
            out_dir = os.path.join(tmpdir, "videos")
            renderer.save_episode(epoch=1, ep_idx=5)

            mp4_path = os.path.join(out_dir, "epoch0001_ep05.mp4")
            assert not os.path.exists(mp4_path)


# ---------------------------------------------------------------------------
# TrainingLogger tests
# ---------------------------------------------------------------------------

class TestTrainingLogger:
    def test_init_creates_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "runs", "test_exp")
            assert not os.path.exists(log_dir)

            logger = TrainingLogger(log_dir)

            assert os.path.exists(log_dir)
            assert os.path.isdir(log_dir)

    def test_on_episode_end_calls_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "runs", "test")
            logger = TrainingLogger(log_dir)

            data = {"epoch": 3, "episode": 1, "reward": 77.0,
                    "success": True, "grasp_count": 4,
                    "ep_len": 300, "grasp_timing": 2.5}
            logger.on_episode_end(data)

            csv_path = logger.ep_csv.path
            assert os.path.exists(csv_path)

            with open(csv_path, "r") as f:
                lines = f.readlines()
            # header + 1 data row
            assert len(lines) == 2
            assert "77.0" in lines[1]
            assert "True" in lines[1]

    def test_on_epoch_end_calls_traj_rec(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "runs", "test")
            logger = TrainingLogger(log_dir)

            # Simulate one episode
            obs = np.random.randn(10)
            action = np.random.randn(4)
            logger.traj_rec.record_step(obs, action, 1.0,
                                        np.zeros(3), np.zeros(3), [True])
            logger.traj_rec.save_episode(epoch=0, ep_idx=0)

            traj_dir = os.path.join(log_dir, "trajectories")
            assert not os.path.exists(traj_dir)

            logger.on_epoch_end(epoch=0)

            npz_path = os.path.join(traj_dir, "epoch0000_traj.npz")
            assert os.path.exists(npz_path)

    def test_on_test_episode_logs_multiple_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "runs", "test")
            logger = TrainingLogger(log_dir)

            logger.on_test_episode(
                epoch=2, ep_idx=0,
                successes=[True, False],
                rewards=[10.0, -5.0],
                grasp_counts=[2, 1],
                grasp_timings=[0.5, 0.2],
            )

            with open(logger.ep_csv.path, "r") as f:
                lines = f.readlines()
            # header + 2 rows
            assert len(lines) == 3
            assert "2" in lines[1]  # epoch
            assert "10.0" in lines[1]
            assert "True" in lines[1]
            assert "-5.0" in lines[2]
            assert "False" in lines[2]


# ---------------------------------------------------------------------------
# Smoke test (guarded)
# ---------------------------------------------------------------------------

mujoco_available = _check_mujoco_available()

@unittest.skipIf(not mujoco_available, "Requires mujoco_py")
class TestSmokeTest(unittest.TestCase):
    def test_training_logger_instantiation(self):
        """Verify TrainingLogger can be instantiated with sac_quad env."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "smoke_run")
            logger = TrainingLogger(log_dir)

            # Verify all sub-components exist
            assert hasattr(logger, "ep_csv")
            assert hasattr(logger, "domain_params")
            assert hasattr(logger, "traj_rec")

            # Verify directories were created
            assert os.path.exists(log_dir)

    def test_training_logger_on_episode_end_flow(self):
        """Verify full on_episode_end -> on_epoch_end flow works."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "smoke_run")
            logger = TrainingLogger(log_dir)

            # Simulate one episode
            for step in range(3):
                obs = np.random.randn(20)
                action = np.random.randn(4)
                logger.traj_rec.record_step(
                    obs, action, -0.1 * step,
                    np.random.randn(3), np.random.randn(3),
                    [False]
                )
            logger.traj_rec.save_episode(epoch=0, ep_idx=0)

            # Simulate test episode
            logger.on_episode_end({
                "epoch": 0, "episode": 0, "reward": 10.0,
                "success": True, "grasp_count": 1,
                "ep_len": 200, "grasp_timing": 1.0
            })

            # End of epoch
            logger.on_epoch_end(epoch=0)

            # Verify files created
            assert os.path.exists(logger.ep_csv.path)
            traj_path = os.path.join(log_dir, "trajectories", "epoch0000_traj.npz")
            assert os.path.exists(traj_path)

            # Verify traj data
            data = np.load(traj_path)
            self.assertEqual(data["num_episodes"].item(), 1)
