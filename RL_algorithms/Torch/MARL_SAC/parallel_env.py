"""
并行环境采集器：多进程运行 MuJoCo 环境 + 策略网络副本

每个 worker 持有独立的环境和策略网络副本，定期从主进程同步权重。
数据通过 Queue 回传到主进程的 replay buffer。

用法：
    collector = ParallelEnvCollector(env_fn, n_workers=4)
    collector.start(policy_state_dict)  # 传入初始权重
    transitions, episodes = collector.collect(max_transitions=1000)
    collector.sync_weights(policy_state_dict)  # 定期同步最新权重
    collector.stop()
"""

import numpy as np
import multiprocessing as mp
from multiprocessing import Process, Queue
import torch
import sys


def _worker_fn(worker_id, env_fn, model_state_queue, data_queue, max_steps, shutdown_event):
    """工作进程：独立环境 + 策略网络副本"""
    sys.path.insert(0, '/workspace/backup/spacerobot')
    sys.path.insert(0, '/workspace/backup/spacerobot/RL_algorithms/Torch/MARL_SAC')

    import gym
    import SpaceRobotEnv
    from core_quad import DualAgentActorCriticQuad
    from sac_quad import split_obs

    env = env_fn()
    ac = DualAgentActorCriticQuad(arm_obs_dim=28, num_agents=8, act_dim_per_agent=3)
    ac.eval()

    obs_result = env.reset()
    obs = obs_result['observation'] if isinstance(obs_result, dict) else obs_result
    ep_ret, ep_len = 0, 0
    step_count = 0

    def get_action(obs):
        obs_list = split_obs(obs, "reach")
        actions = []
        for i in range(8):
            obs_i = torch.as_tensor(obs_list[i], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                a_i, _ = ac.actors[i](obs_i, deterministic=False, with_logprob=False)
                actions.append(a_i.numpy().flatten())
        return np.concatenate(actions)

    while not shutdown_event.is_set():
        # 检查是否有新权重
        try:
            while not model_state_queue.empty():
                state_dict = model_state_queue.get_nowait()
                ac.load_state_dict(state_dict)
        except Exception:
            pass

        action = get_action(obs)
        try:
            step_result = env.step(action)
            if isinstance(step_result[0], dict):
                next_obs = step_result[0]['observation']
            else:
                next_obs = step_result[0]
            reward, terminated, truncated, info = step_result[1], step_result[2], step_result[3], step_result[4]
            done = terminated or truncated
        except Exception:
            done = True
            reward = 0.0
            next_obs = obs

        if isinstance(reward, dict):
            reward = reward.get('dense', reward.get('sparse', 0.0))
        if not np.isfinite(reward):
            reward = 0.0
            done = True
        reward = np.clip(reward, -50.0, 50.0)
        ep_ret += reward
        ep_len += 1
        done = done or (ep_len >= 200)

        data_queue.put((obs.copy(), action.copy(), reward, next_obs.copy(), float(done)))
        obs = next_obs
        step_count += 1

        if done:
            data_queue.put(('episode_end', ep_ret, ep_len))
            obs_result = env.reset()
            obs = obs_result['observation'] if isinstance(obs_result, dict) else obs_result
            ep_ret, ep_len = 0, 0

        if max_steps and step_count >= max_steps:
            break

    env.close()
    data_queue.put(('worker_done', worker_id))


class ParallelEnvCollector:
    """
    多环境并行数据采集器（带策略网络副本）

    每个 worker 持有独立的 Actor 网络副本，定期从主进程同步权重。
    """

    def __init__(self, env_fn, n_workers=4):
        self.env_fn = env_fn
        self.n_workers = n_workers
        self.data_queue = mp.Queue(maxsize=10000)
        self.shutdown_event = mp.Event()
        self.processes = []
        # 每个 worker 一个权重队列
        self.weight_queues = []

    def start(self, initial_state_dict=None):
        self.shutdown_event.clear()
        self.processes = []
        self.weight_queues = []
        for i in range(self.n_workers):
            wq = mp.Queue(maxsize=2)
            self.weight_queues.append(wq)
            p = Process(
                target=_worker_fn,
                args=(i, self.env_fn, wq, self.data_queue, None, self.shutdown_event),
                daemon=True,
            )
            p.start()
            self.processes.append(p)
            # 发送初始权重
            if initial_state_dict is not None:
                wq.put(initial_state_dict)
        print(f"[ParallelEnv] Started {self.n_workers} workers with policy copies")

    def collect(self, max_transitions=1000):
        transitions = []
        episodes = []
        collected = 0

        while collected < max_transitions:
            try:
                item = self.data_queue.get(timeout=5.0)
            except Exception:
                break

            if isinstance(item, tuple) and len(item) == 5:
                transitions.append(item)
                collected += 1
            elif isinstance(item, tuple) and item[0] == 'episode_end':
                episodes.append((item[1], item[2]))

        return transitions, episodes

    def sync_weights(self, state_dict):
        """向所有 worker 发送最新权重"""
        for wq in self.weight_queues:
            try:
                # 清除旧权重
                while not wq.empty():
                    try:
                        wq.get_nowait()
                    except Exception:
                        break
                wq.put_nowait(state_dict)
            except Exception:
                pass

    def stop(self):
        self.shutdown_event.set()
        for p in self.processes:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        self.processes = []
        while not self.data_queue.empty():
            try:
                self.data_queue.get_nowait()
            except Exception:
                break
        print("[ParallelEnv] All workers stopped")

    @property
    def num_alive(self):
        return sum(1 for p in self.processes if p.is_alive())
