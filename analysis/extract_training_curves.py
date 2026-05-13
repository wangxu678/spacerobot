"""
从 TensorBoard events 文件提取训练曲线数据，用于论文绘图
用法:
    python extract_training_curves.py                    # 提取 M1 + M2
    python extract_training_curves.py --run M1          # 只提取 M1
    python extract_training_curves.py --run M2 --output my_data.json
"""

import os
import json
import argparse
import numpy as np
from tensorboard.backend.event_processing import event_accumulator


def extract_events(log_dir, tags=None):
    """从 TensorBoard events 提取标量数据"""
    events_files = [f for f in os.listdir(log_dir) if f.startswith('events.out')]
    if not events_files:
        return None

    ea = event_accumulator.EventAccumulator(os.path.join(log_dir, events_files[0]))
    ea.Reload()

    if tags is None:
        tags = ea.Tags()['scalars']

    data = {}
    for tag in tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = {'steps': steps, 'values': values}

    return data


def extract_episode_stats(log_dir):
    """从 episodes.csv 提取 episode 级别统计"""
    csv_path = os.path.join(log_dir, 'episodes.csv')
    if not os.path.exists(csv_path):
        return None

    rewards = []
    successes = []
    epochs = []

    with open(csv_path) as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 5:
                epochs.append(int(parts[0]))
                rewards.append(float(parts[2]))
                successes.append(float(parts[3]))

    if not rewards:
        return None

    epochs = np.array(epochs)
    rewards = np.array(rewards)
    successes = np.array(successes)

    # 按 epoch 聚合
    unique_epochs = np.unique(epochs)
    epoch_stats = []
    for ep in unique_epochs:
        mask = epochs == ep
        epoch_stats.append({
            'epoch': int(ep),
            'mean_reward': float(np.mean(rewards[mask])),
            'std_reward': float(np.std(rewards[mask])),
            'min_reward': float(np.min(rewards[mask])),
            'max_reward': float(np.max(rewards[mask])),
            'success_rate': float(np.mean(successes[mask])),
            'n_episodes': int(np.sum(mask)),
        })

    return epoch_stats


def extract_prior_weight_curve(log_dir):
    """从 train.log 提取 prior weight 衰减曲线"""
    log_path = os.path.join(log_dir, 'train.log')
    if not os.path.exists(log_path):
        return None

    prior_weights = []
    episodes = []
    rewards = []
    episode_num = 0

    with open(log_path) as f:
        for line in f:
            if 'Episode ' in line and 'prior_w=' in line:
                parts = line.strip().split()
                # 格式: "Episode N: ret=X.X, avg=X.X, prior_w=X.XXX, alpha=X.XXXX"
                try:
                    ep_part = parts[1].rstrip(':')
                    episode_num = int(ep_part)
                    ret_part = parts[2].rstrip(',').split('=')[1]
                    ret = float(ret_part)
                    avg_part = parts[3].rstrip(',').split('=')[1]
                    avg = float(avg_part)
                    pw_part = parts[4].rstrip(',').split('=')[1]
                    prior_w = float(pw_part)
                    alpha_part = parts[5].rstrip(',').split('=')[1]
                    alpha = float(alpha_part)

                    episodes.append(episode_num)
                    rewards.append(avg)
                    prior_weights.append({
                        'episode': episode_num,
                        'avg_reward': avg,
                        'prior_weight': prior_w,
                        'alpha': alpha,
                    })
                except (IndexError, ValueError):
                    continue

    return prior_weights


def extract_test_summary(log_dir):
    """从 train.log 提取 epoch 级别的测试结果"""
    log_path = os.path.join(log_dir, 'train.log')
    if not os.path.exists(log_path):
        return None

    test_summaries = []

    with open(log_path) as f:
        for line in f:
            if '[Epoch' in line and 'test_ret=' in line:
                # 格式: "[Epoch N/M] test_ret=X.X, success=X.X%, prior_w=X.XXXX, time=XXXs"
                parts = line.strip().split()
                try:
                    epoch_part = parts[0].rstrip(']').lstrip('[')
                    epoch = int(epoch_part.replace('Epoch', ''))

                    test_ret = float(parts[1].rstrip(',').split('=')[1])
                    success = float(parts[2].rstrip(',').split('=')[1].rstrip('%'))
                    prior_w = float(parts[3].rstrip(',').split('=')[1])
                    time_s = int(parts[4].rstrip(',').split('=')[1].rstrip('s'))

                    test_summaries.append({
                        'epoch': epoch,
                        'test_return': test_ret,
                        'success_rate': success,
                        'prior_weight': prior_w,
                        'time_seconds': time_s,
                    })
                except (IndexError, ValueError):
                    continue

    return test_summaries


def downsample(values, target_len=200):
    """均匀下采样到目标长度，用于快速绘图预览"""
    if len(values) <= target_len:
        return values
    indices = np.linspace(0, len(values) - 1, target_len, dtype=int)
    return [values[i] for i in indices]


def main():
    parser = argparse.ArgumentParser(description='提取训练曲线数据')
    parser.add_argument('--run', type=str, default='both',
                        choices=['M1', 'M2', 'both'],
                        help='提取哪个实验')
    parser.add_argument('--output', type=str, default='training_curves.json',
                        help='输出 JSON 文件路径')
    parser.add_argument('--tensorboard-dir', type=str, default='runs',
                        help='runs 目录路径')
    parser.add_argument('--downsample', type=int, default=500,
                        help='每个曲线下采样到的最大点数')
    args = parser.parse_args()

    results = {}

    # M1: 无 Prior
    if args.run in ['M1', 'both']:
        m1_dir = os.path.join(args.tensorboard_dir, 'reach_M1_baseline')
        if os.path.exists(m1_dir):
            print("Extracting M1 (no prior)...")
            m1_data = {
                'experiment': 'M1_baseline',
                'label': 'Pure MARL (no Prior)',
                'log_dir': m1_dir,
            }

            # TensorBoard scalars
            tb_data = extract_events(m1_dir)
            if tb_data:
                for tag, d in tb_data.items():
                    m1_data[tag] = {
                        'steps': downsample(d['steps'], args.downsample),
                        'values': downsample(d['values'], args.downsample),
                    }

            # Episode stats from CSV
            ep_stats = extract_episode_stats(m1_dir)
            if ep_stats:
                m1_data['episode_stats'] = ep_stats

            # Prior weight curve (won't change since no prior)
            # but still record for consistency
            pw_curve = extract_prior_weight_curve(m1_dir)
            if pw_curve:
                m1_data['prior_weight_curve'] = pw_curve

            # Test summaries
            test_sum = extract_test_summary(m1_dir)
            if test_sum:
                m1_data['test_summaries'] = test_sum

            results['M1_baseline'] = m1_data
            print(f"  M1: {len(tb_data.get('Train/AvgRet', {}).get('values', []))} train steps, "
                  f"{len(test_sum)} test epochs")
        else:
            print(f"M1 dir not found: {m1_dir}")

    # M2: 有 GJM Prior
    if args.run in ['M2', 'both']:
        m2_dir = os.path.join(args.tensorboard_dir, 'reach_M2_prior')
        if os.path.exists(m2_dir):
            print("Extracting M2 (with GJM Prior)...")
            m2_data = {
                'experiment': 'M2_prior',
                'label': 'MARL + GJM Prior',
                'log_dir': m2_dir,
            }

            tb_data = extract_events(m2_dir)
            if tb_data:
                for tag, d in tb_data.items():
                    m2_data[tag] = {
                        'steps': downsample(d['steps'], args.downsample),
                        'values': downsample(d['values'], args.downsample),
                    }

            ep_stats = extract_episode_stats(m2_dir)
            if ep_stats:
                m2_data['episode_stats'] = ep_stats

            pw_curve = extract_prior_weight_curve(m2_dir)
            if pw_curve:
                m2_data['prior_weight_curve'] = pw_curve

            test_sum = extract_test_summary(m2_dir)
            if test_sum:
                m2_data['test_summaries'] = test_sum

            results['M2_prior'] = m2_data
            print(f"  M2: {len(tb_data.get('Train/AvgRet', {}).get('values', []))} train steps, "
                  f"{len(test_sum)} test epochs")
        else:
            print(f"M2 dir not found: {m2_dir}")

    # 保存
    if results:
        output_path = os.path.join('/workspace/backup/spacerobot/analysis', args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {output_path}")
        print(f"Keys: {list(results.keys())}")
    else:
        print("No data extracted.")


if __name__ == '__main__':
    main()