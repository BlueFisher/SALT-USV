"""Train offline USV policies, evaluate them in Unity, and compare paired runs."""

import argparse
from collections import defaultdict, deque
import os
from pathlib import Path
import re
import socket
import sys
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from usv_cli import (add_command, arrays, mix_fraction, nonnegative, positive, resolve_model_dir, resolve_seed,
                     save_checkpoint, seed_run, tensor_statistics)
from usv_data import (FEATURE_VERSION, OBS_NAMES, STATE_DIM, Episode, ObservationEncoder,
                      load_split, observation_stats, read_json, replay, write_json)
from usv_offline import ALGORITHMS, History, OfflineAgent, algorithm_config, sample_batch, synthetic_batch_size


OFFLINE_RUNS = Path(__file__).resolve().parent / "runs/usv/offline"


def train_policy(args):
    option_names = ("actor_bc", "critic_bc", "awr_temperature", "value_expectile",
                    "behavior_steps", "tau_min", "tau_max")
    config = algorithm_config(args.algorithm, {k: getattr(args, k) for k in option_names
                                              if getattr(args, k, None) is not None})
    mix = args.mix
    if mix is None:
        mix = .5 if args.synthetic is not None else 0.
    generated = synthetic_batch_size(args.batch_size, mix)
    if generated and args.synthetic is None:
        raise ValueError("--synthetic is required when --mix is greater than zero")
    seed = resolve_seed(args.seed)
    rng = seed_run(seed)
    manifest = read_json(args.cache / "manifest.json")
    episodes = load_split(args.cache, "train")
    stats = observation_stats(episodes)
    if args.burn_in:
        # Preserve box validity/class indicators and normalized image coordinates.
        stats["state_mean"][:36] = 0.
        stats["state_std"][:36] = 1.
    real = replay(episodes, stats) if generated < args.batch_size else None
    synthetic = None
    if generated:
        gen = read_json(args.synthetic / "manifest.json")
        if (gen["cache_id"], gen["feature_version"]) != (manifest["cache_id"], FEATURE_VERSION):
            raise ValueError("Synthetic data use a different real split or observation interface")
        synthetic = replay([Episode.load(args.synthetic / entry["file"]) for entry in gen["episodes"]], stats)
    agent = OfflineAgent(STATE_DIM, args.algorithm, args.device, recurrent=bool(args.burn_in), config=config)
    if args.algorithm == "cosiql":
        # Pretraining must not advance the RL minibatch RNG or policy RNG state.
        bc_rng = np.random.default_rng(np.random.SeedSequence([seed, 2025]))
        cuda_devices = [torch.device(args.device).index or torch.cuda.current_device()] if str(args.device).startswith("cuda") else []
        with torch.random.fork_rng(devices=cuda_devices):
            for step in range(1, config["behavior_steps"] + 1):
                batch = sample_batch(real, synthetic, args.batch_size, mix, bc_rng, args.device, args.burn_in)
                loss = agent.pretrain_behavior(batch)
                if not np.isfinite(loss):
                    raise ValueError(f"Nonfinite Cos-IQL behavior loss at step {step}")
                if step % 1000 == 0 or step == config["behavior_steps"]:
                    print(f"cosiql behavior {step}/{config['behavior_steps']} loss={loss:.6f}", flush=True)
        agent.finish_behavior_pretraining()
    for step in range(1, args.steps + 1):
        batch = sample_batch(real, synthetic, args.batch_size, mix, rng, args.device, args.burn_in)
        report = step % 1000 == 0 or step == args.steps
        losses = agent.update(batch, report=report)
        if report:
            if not all(np.isfinite(x) for x in losses.values()):
                raise ValueError(f"Nonfinite policy loss at step {step}")
            print(f"{args.algorithm} {step}/{args.steps} {losses}", flush=True)
    save_checkpoint(args.out, dict(actor=agent.actor.state_dict(), stats=tensor_statistics(stats),
                                  model_dir=manifest.get("model_dir"), cache_id=manifest["cache_id"],
                                  feature_version=FEATURE_VERSION, algorithm=args.algorithm,
                                  steps=args.steps, batch_size=args.batch_size, mix=mix, seed=seed,
                                  algorithm_config=config,
                                  algorithm_version="usv-2025-v1" if config else None,
                                  burn_in=args.burn_in,
                                  synthetic=str(args.synthetic.resolve()) if generated else None))


class EvaluationEpisode:
    def __init__(self, agent_id, sensors, row, burn_in, trajectory_path):
        self.trajectory_path = trajectory_path
        self.observations = deque(maxlen=burn_in + 1)
        self.previous_actions = deque(maxlen=burn_in + 1)
        self.previous_action = np.zeros(2, dtype=np.float32)
        self.total = 0.
        self.steps = 0
        self.outcome = "truncated"
        if trajectory_path is not None:
            self.sensor_frames = [[sensor[row].copy()] for sensor in sensors]
            self.agent_ids = [agent_id]
            self.actions, self.rewards = [], []
            self.unity_done, self.unity_interrupted, self.all_envs_done = [], [], []

    def record(self, action, step, behavior, row, finished, env_done):
        reward = float(step.ma_last_reward[behavior][row])
        interrupted = finished and bool(step.ma_max_reached[behavior][row])
        self.total += reward
        self.steps += 1
        self.previous_action = action
        if finished and not interrupted:
            self.outcome = "success" if reward >= 1. else "collision" if reward <= -.5 else "other"
        if self.trajectory_path is not None:
            for frames, sensor in zip(self.sensor_frames, step.ma_obs_list[behavior], strict=True):
                frames.append(sensor[row].copy())
            self.agent_ids.append(step.ma_agent_ids[behavior][row])
            self.actions.append(action.copy())
            self.rewards.append(reward)
            self.unity_done.append(finished)
            self.unity_interrupted.append(interrupted)
            self.all_envs_done.append(env_done)

    def result(self, horizon):
        if self.trajectory_path is not None:
            unity_done = np.asarray(self.unity_done, dtype=bool)
            unity_interrupted = np.asarray(self.unity_interrupted, dtype=bool)
            terminated = unity_done & ~unity_interrupted
            horizon_reached = (np.arange(1, self.steps + 1) == horizon) & ~unity_done
            truncated = unity_interrupted | horizon_reached
            trace = {name: np.stack(frames) for name, frames in zip(OBS_NAMES, self.sensor_frames, strict=True)}
            temporary = self.trajectory_path.with_suffix(".tmp.npz")
            try:
                np.savez_compressed(temporary, **trace, agent_id=np.asarray(self.agent_ids),
                                    action=np.stack(self.actions), reward=np.asarray(self.rewards),
                                    done=terminated | truncated, terminated=terminated, truncated=truncated,
                                    unity_done=unity_done, unity_interrupted=unity_interrupted,
                                    horizon_reached=horizon_reached, all_envs_done=np.asarray(self.all_envs_done, dtype=bool),
                                    outcome=self.outcome)
                temporary.replace(self.trajectory_path)
            finally:
                temporary.unlink(missing_ok=True)
        return dict(episode_return=self.total, steps=self.steps, outcome=self.outcome)


def evaluate_round(env, encoder, agent, stats, behavior, horizon, burn_in=0, *, trajectory_paths):
    ids, obs = env.reset(dict(force_reset=True, spectrum=0,
                              bounding_box_random=0, semantic_segmentation_random=0))
    decision_ids, sensors = ids[behavior], obs[behavior]
    if len(set(decision_ids)) != len(decision_ids) or len(decision_ids) != len(trajectory_paths):
        raise RuntimeError(f"Expected {len(trajectory_paths)} distinct USV agents at reset, got {list(decision_ids)}")
    episodes = {
        agent_id: EvaluationEpisode(agent_id, sensors, row, burn_in, trajectory_path)
        for row, (agent_id, trajectory_path) in enumerate(zip(decision_ids, trajectory_paths, strict=True))
    }
    active = episodes.copy()
    pending_actions = {}
    idle_steps = 0
    while active:
        rows = [row for row, agent_id in enumerate(decision_ids) if agent_id in active]
        agent_ids = [decision_ids[row] for row in rows]
        # Unity still expects an action for respawned agents while other scenes finish this round.
        actions = np.zeros((len(decision_ids), 2), dtype=np.float32)
        if rows:
            features = encoder(*(sensor[rows] for sensor in sensors))
            state = (features - stats["state_mean"]) / stats["state_std"]
            if burn_in:
                histories = [active[agent_id] for agent_id in agent_ids]
                for history, feature in zip(histories, state, strict=True):
                    history.observations.append(feature)
                    history.previous_actions.append(history.previous_action)
                observations = [torch.as_tensor(np.stack(history.observations)) for history in histories]
                previous_actions = [torch.as_tensor(np.stack(history.previous_actions)) for history in histories]
                state = History(pad_sequence(observations, batch_first=True).to(agent.device),
                                pad_sequence(previous_actions, batch_first=True).to(agent.device),
                                torch.tensor([len(history.observations) - 1 for history in histories],
                                             device=agent.device))
            actions[rows] = agent.action(state)
            pending_actions.update((agent_id, actions[row].copy())
                                   for row, agent_id in zip(rows, agent_ids, strict=True))

        decision, terminal, env_done = env.step({}, {behavior: actions})
        decision_ids = decision.ma_agent_ids[behavior] if decision is not None else ()
        decision_rows = {agent_id: row for row, agent_id in enumerate(decision_ids)}
        terminal_rows = {agent_id: row for row, agent_id in enumerate(terminal.ma_agent_ids[behavior])}
        # A scene can be absent from both packets while other scenes request decisions.
        returned_agents = pending_actions.keys() & (terminal_rows.keys() | decision_rows.keys())
        for agent_id in returned_agents:
            episode = active[agent_id]
            finished = agent_id in terminal_rows
            step, row = (terminal, terminal_rows[agent_id]) if finished else (decision, decision_rows[agent_id])
            episode.record(pending_actions.pop(agent_id), step, behavior, row, finished, env_done)
            if finished or episode.steps == horizon:
                del active[agent_id]
        idle_steps = 0 if returned_agents else idle_steps + 1
        if idle_steps >= 100:
            raise RuntimeError(f"Unity returned no decision or terminal steps for active USV agents: {list(active)}")
        sensors = decision.ma_obs_list[behavior] if decision is not None and active else ()
    return [episode.result(horizon) for episode in episodes.values()]


def evaluate_episode(env, encoder, agent, stats, behavior, horizon, burn_in=0, *, trajectory_path=None):
    return evaluate_round(env, encoder, agent, stats, behavior, horizon, burn_in,
                          trajectory_paths=[trajectory_path])[0]


def resolve_evaluation_checkpoint(path):
    path = path.expanduser()
    if path.is_file():
        return path
    if path.parent == Path("."):
        directories = [OFFLINE_RUNS, *OFFLINE_RUNS.rglob("policies")]
        matches = sorted(directory / path.name for directory in directories
                         if (directory / path.name).is_file())
        if len(matches) == 1:
            return matches[0]
        if matches:
            paths = "\n".join(str(match) for match in matches)
            raise ValueError(f"Multiple checkpoints named {path.name}. Pass the desired path:\n{paths}")
    raise FileNotFoundError(f"Checkpoint not found: {path}. Pass its path or a unique filename under {OFFLINE_RUNS}.")


def evaluate_policy(args):
    checkpoint_path = resolve_evaluation_checkpoint(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if args.algorithm is not None and checkpoint["algorithm"] != args.algorithm:
        raise ValueError(f"{checkpoint_path} contains algorithm {checkpoint['algorithm']}, requested {args.algorithm}")

    if not args.unity.is_file() or not (args.advanced_sac / "mlagents_envs").is_dir():
        raise ValueError("Specify the Unity executable and local Advanced-SAC directory")
    import_path = str(args.advanced_sac.resolve())
    sys.path.insert(0, import_path)
    from algorithm.env_wrapper.unity_wrapper import UnityWrapper
    from envs.usv.usv_search.obs_preprocessor import ObsPreprocessor

    algorithm = re.escape(checkpoint["algorithm"])
    eval_seed = resolve_seed(args.seed)
    run_match = re.fullmatch(
        rf"(?:align-[0-9]+-mix-[0-9.e+-]+-)?{algorithm}-seed-([0-9]+)(?:-real|-mixed)?",
        checkpoint_path.stem,
    )
    if run_match:
        # Keep the legacy JSON field for callers that use the filename's run label.
        identity = dict(policy_seed=int(run_match[1]), eval_seed=eval_seed)
    else:
        batch_match = re.fullmatch(rf"{algorithm}-([1-9][0-9]*)-(?:real|mixed)", checkpoint_path.stem)
        batch = int(batch_match[1]) if batch_match else checkpoint.get("batch", 1)
        identity = dict(batch=batch)
    if checkpoint["feature_version"] != FEATURE_VERSION:
        raise ValueError("Policy observation interface does not match this code")
    burn_in = checkpoint.get("burn_in", 0)
    agent = OfflineAgent(STATE_DIM, checkpoint["algorithm"], args.device, recurrent=bool(burn_in),
                         config=checkpoint.get("algorithm_config"))
    agent.actor.load_state_dict(checkpoint["actor"])
    stats = arrays(checkpoint["stats"])
    model_dir = checkpoint.get("model_dir")
    if not model_dir or not Path(model_dir).expanduser().is_dir():
        model_dir = "/data/Qwen3-VL-2B-Instruct"
    encoder = ObservationEncoder(resolve_model_dir(args.model, model_dir), args.device)
    checkpoint_dir = checkpoint_path.parent
    run_dir = checkpoint_dir.parent if checkpoint_dir.name == "policies" else checkpoint_dir
    output_path = args.out if args.out is not None else run_dir / "eval" / checkpoint_path.with_suffix(".json").name
    output_dir = output_path.parent.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir = None
    if args.save_episodes:
        trajectory_root = output_dir / "trajectories"
        trajectory_root.mkdir(parents=True, exist_ok=True)
        trajectory_dir = Path(mkdtemp(prefix=f"{output_path.stem}-", dir=trajectory_root))
    os.environ.setdefault("DISPLAY", ":0")
    port = args.port
    if port == 0:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as available:
            available.bind(("::", 0))
            port = available.getsockname()[1]
    env = UnityWrapper(env_name=str(args.unity.resolve()), scene="USVSearch",
                       seed=eval_seed, base_port=port, train_mode=True,
                       no_graphics=False, force_vulkan=args.force_vulkan,
                       n_envs=args.n_envs, time_scale=args.time_scale, force_seq=True)
    behavior = "USV?team=0"
    results = []
    try:
        preprocessor = ObsPreprocessor(env)
        names, shapes, _, discrete, continuous = preprocessor.init()
        if (tuple(names[behavior]) != OBS_NAMES or list(shapes[behavior]) !=
                [(6, 6), (3, 84, 84), (3, 84, 84), (7,)]
                or discrete[behavior] or continuous[behavior] != 2):
            raise ValueError(f"Unity observation or action spec is incompatible: {names}, {shapes}")

        def encode_raw(*sensors):
            return encoder(*preprocessor._preprocess_obs(sensors))

        total_episodes = args.episodes * args.n_envs
        for round_index in range(args.episodes):
            first_episode = round_index * args.n_envs
            trajectories = [
                None if trajectory_dir is None else trajectory_dir / f"episode-{index:04d}.npz"
                for index in range(first_episode, first_episode + args.n_envs)
            ]
            batch = evaluate_round(env, encode_raw, agent, stats, behavior, args.horizon, burn_in,
                                   trajectory_paths=trajectories)
            for index, (result, trajectory) in enumerate(zip(batch, trajectories, strict=True), start=first_episode):
                result.update(episode=index)
                if trajectory is not None:
                    result["trajectory"] = trajectory.relative_to(output_dir).as_posix()
                results.append(result)
                print(f"Unity episode {index + 1}/{total_episodes}: {result}", flush=True)
    finally:
        env.close()
    with NamedTemporaryFile(dir=output_dir, prefix=f"{output_path.stem}-", suffix=".tmp.json",
                            delete=False) as temporary:
        temporary_summary = Path(temporary.name)
    try:
        write_json(temporary_summary, dict(algorithm=checkpoint["algorithm"], **identity,
                              checkpoint=str(checkpoint_path.resolve()),
                              policy_steps=checkpoint["steps"], batch_size=checkpoint["batch_size"],
                              cache_id=checkpoint["cache_id"], synthetic=checkpoint["synthetic"],
                              mix=checkpoint["mix"], horizon=args.horizon, burn_in=burn_in,
                              algorithm_config=checkpoint.get("algorithm_config", {}),
                              algorithm_version=checkpoint.get("algorithm_version"),
                              unity=str(args.unity.resolve()), time_scale=args.time_scale,
                              n_envs=args.n_envs, episodes_per_env=args.episodes,
                              save_episodes=args.save_episodes,
                              trajectory_format=1 if args.save_episodes else None,
                              episodes=results))
        temporary_summary.replace(output_path)
    finally:
        temporary_summary.unlink(missing_ok=True)
    print(f"Evaluation saved to {output_path.resolve()}", flush=True)


def evaluation_metrics(rows):
    successful = [ep["steps"] for ep in rows if ep["outcome"] == "success"]
    return dict(success=np.mean([ep["outcome"] == "success" for ep in rows]),
                collision=np.mean([ep["outcome"] == "collision" for ep in rows]),
                truncation=np.mean([ep["outcome"] == "truncated" for ep in rows]),
                other=np.mean([ep["outcome"] == "other" for ep in rows]),
                mean_return=np.mean([ep["episode_return"] for ep in rows]),
                mean_success_steps=np.mean(successful) if successful else None)


def compare(args):
    runs = defaultdict(dict)
    for path in args.results:
        data = read_json(path)
        data.setdefault("burn_in", 0)
        data.setdefault("algorithm_config", {})
        data.setdefault("algorithm_version", None)
        if "batch" in data:
            key = data["algorithm"], data["batch"]
        else:
            key = data["algorithm"], data["policy_seed"], data["eval_seed"]
        arm = "real" if data["mix"] == 0 else "mixed"
        if arm in runs[key]:
            raise ValueError(f"Duplicate {arm} result for {key}")
        runs[key][arm] = data
    pairs = []
    experiment_settings = {}
    shared_fields = ("cache_id", "policy_steps", "batch_size", "horizon", "unity", "time_scale", "burn_in",
                     "algorithm_config", "algorithm_version")
    for key, group in sorted(runs.items()):
        if set(group) != {"real", "mixed"}:
            raise ValueError(f"Missing paired result for {key}")
        real, mixed = group["real"], group["mixed"]
        for field in shared_fields:
            if real[field] != mixed[field]:
                raise ValueError(f"Mismatched {field} for {key}")
        if len(real["episodes"]) != len(mixed["episodes"]):
            raise ValueError(f"Mismatched evaluation episode count for {key}")
        settings = (len(key), *[mixed[field] for field in (*shared_fields, "synthetic", "mix")],
                    len(mixed["episodes"]))
        if experiment_settings.setdefault(key[0], settings) != settings:
            raise ValueError(f"Cannot pool inconsistent settings for {key[0]}")
        metrics = {arm: evaluation_metrics(data["episodes"]) for arm, data in group.items()}
        delta = {k: metrics["mixed"][k] - metrics["real"][k]
                 if all(arm[k] is not None for arm in metrics.values()) else None
                 for k in metrics["real"]}
        identity = dict(batch=key[1]) if len(key) == 2 else dict(policy_seed=key[1], eval_seed=key[2])
        pairs.append(dict(algorithm=key[0], **identity, real=metrics["real"], mixed=metrics["mixed"],
                          mixed_minus_real=delta))
    summary = {}
    for algorithm in sorted({p["algorithm"] for p in pairs}):
        selected = [p for p in pairs if p["algorithm"] == algorithm]
        group_field, count_field = ("batch", "n_batches") if "batch" in selected[0] else ("policy_seed", "n_seeds")
        summary[algorithm] = {}
        for key in selected[0]["mixed_minus_real"]:
            by_batch = defaultdict(list)
            for pair in selected:
                value = pair["mixed_minus_real"][key]
                if value is not None:
                    by_batch[pair[group_field]].append(value)
            values = [np.mean(values) for values in by_batch.values()]
            summary[algorithm][key] = dict(mean=float(np.mean(values)) if values else None,
                                           sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                                           **{count_field: len(values)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, dict(pairs=pairs, mixed_minus_real=summary))
    for algorithm, metrics in summary.items():
        print(f"{algorithm}: success Δ={metrics['success']['mean']:+.2%}, "
              f"return Δ={metrics['mean_return']['mean']:+.3f}")


def add_commands(commands):
    cmd = add_command(commands, "train-policy", train_policy)
    cmd.add_argument("--cache", type=Path, required=True)
    cmd.add_argument("--batch-size", type=positive, default=256)
    cmd.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    cmd.add_argument("--synthetic", type=Path)
    cmd.add_argument("--mix", type=mix_fraction, help="Synthetic fraction (default: 0, or 0.5 with --synthetic)")
    cmd.add_argument("--steps", type=positive, default=500000)
    cmd.add_argument("--burn-in", type=nonnegative, default=10,
                     help="Number of prior steps for the USV GRU (0 uses the original MLP)")
    for name in ("actor-bc", "critic-bc", "awr-temperature", "value-expectile", "tau-min", "tau-max"):
        cmd.add_argument(f"--{name}", type=float, help="Override a TD3-AWR/Cos-IQL hyperparameter")
    cmd.add_argument("--behavior-steps", type=positive, help="Cos-IQL BC pretraining updates (default: 20000)")

    cmd = add_command(commands, "evaluate", evaluate_policy, requires_out=False)
    cmd.add_argument("--algorithm", choices=ALGORITHMS, help="Verify the checkpoint uses this algorithm")
    cmd.add_argument("--checkpoint", type=Path, required=True, help="Path or unique checkpoint filename")
    cmd.add_argument("--horizon", type=positive, default=401)
    cmd.add_argument("--episodes", type=positive, default=100, help="Episodes per Unity scene (default: 100)")
    cmd.add_argument("--n-envs", "--n_envs", type=int, choices=range(1, 11), default=1, metavar="1-10",
                     help="Parallel scenes in one Unity process (default: 1)")
    cmd.add_argument("--save-episodes", action="store_true",
                     help="Save per-episode NPZ trajectories (default: disabled)")
    cmd.add_argument("--model", type=Path, help="Local Qwen weights override for the policy checkpoint")
    cmd.add_argument("--unity", type=Path, default=Path("/data/linux-RL-Envs/RLEnvironments.x86_64"),
                     help="Unity executable")
    cmd.add_argument("--advanced-sac", type=Path, default=Path("/data/asac"), help="Advanced-SAC checkout directory")
    cmd.add_argument("--force-vulkan", action=argparse.BooleanOptionalAction, default=True,
                     help="Launch Unity with -force-vulkan (default: enabled)")
    cmd.add_argument("--port", type=nonnegative, default=5005, help="Unity port (0 selects a free port)")
    cmd.add_argument("--time-scale", type=float, default=1.)

    cmd = add_command(commands, "compare", compare, device_and_seed=False)
    cmd.add_argument("results", type=Path, nargs="+")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    add_commands(root.add_subparsers(dest="stage", required=True))
    return root


if __name__ == "__main__":
    options = parser().parse_args()
    options.run(options)
