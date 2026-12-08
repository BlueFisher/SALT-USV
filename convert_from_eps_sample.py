import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tqdm

DEFAULT_WORKERS = min(8, os.cpu_count() or 1)


def ma_name2path_name(ma_name: str):
    return ma_name.replace('?team=', '-team=')


def convert_episode(source_path, output_path, obs_names):
    """独立读取、转换和保存一个 episode，只返回长度，避免保留大数组。"""
    with np.load(source_path) as npz:
        ep_obses_list = [npz[f'obs-{name}'].astype(np.float32) for name in obs_names]
        ep_actions = npz['action'].astype(np.float32)
        ep_rewards = npz['reward'].astype(np.float32)

        ep_dones = npz['done'].astype(bool)
        ep_max_reached = np.zeros_like(ep_dones, dtype=bool)
        # -1 是 next_obs，-2 是最后一个 done 的 obs。
        ep_max_reached[-2] = ~ep_dones[-2]
        ep_max_reached[-1] = True
        ep_dones[-2] = ep_dones[-1] = True

        ep_padding_mask = np.zeros_like(ep_dones, dtype=bool)
        ep_padding_mask[-1] = True

    np.savez_compressed(output_path, **{
        **{f'obs-{n}': obses for n, obses in zip(obs_names, ep_obses_list)},
        'action': ep_actions,
        'reward': ep_rewards,
        'done': ep_dones,
        'max_reached': ep_max_reached,
        'padding_mask': ep_padding_mask,
    })

    if len(ep_actions) > 401:
        print(f'Warning: {source_path} has {output_path} steps, which exceeds 400. '
              f'This may cause issues with some RL algorithms.')
    return len(ep_actions)


def convert_dataset(episodes_dir, dataset_dir, workers=DEFAULT_WORKERS):
    """按文件并行转换；workers=1 可用于限制内存或比较串行速度。"""
    if workers < 1:
        raise ValueError('workers must be at least 1')
    episodes_dir = Path(episodes_dir)
    dataset_dir = Path(dataset_dir)
    ma_dataset_info = json.loads((episodes_dir / 'episodes_info.json').read_text())
    dataset_dir.mkdir(parents=True, exist_ok=True)

    print('EPISODES_DIR', episodes_dir)
    print('DATASET_DIR', dataset_dir)
    print('WORKERS', workers)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for ma_name, source_info in ma_dataset_info.items():
            path_name = ma_name2path_name(ma_name)
            if len(ma_dataset_info) == 1:
                episode_dir = episodes_dir / 'episodes'
            else:
                episode_dir = episodes_dir / path_name / 'episodes'
            print('Generating', ma_name, episode_dir)

            obs_names = source_info['obs_names']
            all_npzs = list(episode_dir.glob('*.npz'))
            # 提交时固定编号，避免完成顺序影响输出文件名。
            futures = [
                executor.submit(
                    convert_episode, source_path,
                    dataset_dir / f'{path_name}-{ep_i}.npz', obs_names,
                )
                for ep_i, source_path in enumerate(all_npzs)
            ]
            ep_max_step = 0

            try:
                for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
                    ep_max_step = max(ep_max_step, future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

            dataset_info = {
                'path_name': path_name,
                'obs_names': obs_names,
                'obs_shapes': source_info['obs_shapes'],
                'd_action_sizes': source_info['d_action_sizes'],
                'c_action_size': source_info['c_action_size'],
                'ep_count': len(all_npzs),
                'max_step': ep_max_step - 1,  # 不包含最后一个 next_obs。
            }
            ma_dataset_info[ma_name] = dataset_info
            print(json.dumps(dataset_info, indent=4))

    # 所有任务成功后由主线程统一写入统计信息。
    with open(dataset_dir / 'info.json', 'w') as f:
        json.dump(ma_dataset_info, f, indent=4)
    return ma_dataset_info


def main():
    parser = argparse.ArgumentParser(description='Convert episode NPZ files in parallel.')
    parser.add_argument('--episodes-dir', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                        help=f'number of conversion threads (default: {DEFAULT_WORKERS})')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')
    convert_dataset(args.episodes_dir, args.dataset_dir, args.workers)


if __name__ == '__main__':
    main()
