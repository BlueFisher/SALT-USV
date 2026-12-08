"""Prepare Qwen features, fine-tune SAFT, and generate USV trajectories."""

import argparse
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from usv_cli import (add_command, arrays, nonnegative, positive, resolve_model_dir, resolve_seed,
                     save_checkpoint, seed_run, tensor_statistics)
from usv_data import (FEATURE_VERSION, OBS_NAMES, STATE_DIM, Episode,
                      ObservationEncoder, episode_from_raw, load_split, observation_stats,
                      read_json, split_files, windows, write_json)
from usv_saft import alignment_loss, batch_windows, load_model, rollout, scale_episode


def empty_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Output directory is already populated: {path}")


def prepare(args):
    model_dir = resolve_model_dir(args.model)
    if not args.data.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {args.data}")
    sources = sorted(path for path in args.data.glob(args.episode_glob) if path.is_file())
    if args.limit:
        sources = sources[:args.limit]
    if len({path.name for path in sources}) != len(sources):
        raise ValueError("Matched episodes must have distinct filenames within the feature cache")
    splits = split_files(sources, args.seed)
    empty_directory(args.out)
    encoder = ObservationEncoder(model_dir, args.device)
    for i, path in enumerate(sources, 1):
        with np.load(path, allow_pickle=False) as z:
            inputs = [z[f"obs-{name}"] for name in OBS_NAMES]
            features = encoder(*inputs, batch_size=args.batch_size)
            episode_from_raw(z, features).save(args.out / path.name)
        if i % 25 == 0 or i == len(sources):
            print(f"Encoded {i}/{len(sources)} episodes", flush=True)
    write_json(args.out / "manifest.json", dict(cache_id=uuid4().hex, feature_version=FEATURE_VERSION,
                                                model_dir=model_dir, splits=splits))


@torch.no_grad()
def generator_metrics(model, chunks, batch_size, weights, device):
    model.eval()
    totals = defaultdict(float)
    correct = np.zeros(3)
    support = np.zeros(3)
    count = 0
    for start in range(0, len(chunks), batch_size):
        batch = batch_windows(chunks[start:start + batch_size], device)
        mask = batch["mask"]
        action, reward, logits, state = model(batch)
        truth, prediction = batch["status"][mask], logits[mask].argmax(-1)
        count += mask.sum().item()
        for key, estimate, target in (("action_mse", action, batch["action"]),
                                       ("reward_mse", reward, batch["reward"]),
                                       ("state_mse", state, batch["next_state"])):
            error = (estimate[mask] - target[mask]).square()
            totals[key] += error.reshape(len(truth), -1).mean(1).sum().item()
        ce = torch.nn.functional.cross_entropy(logits[mask], truth, weight=weights, reduction="sum")
        totals["weighted_ce"] += ce.item()
        totals["weight"] += weights[truth].sum().item()
        support += torch.bincount(truth, minlength=3).cpu().numpy()
        correct += torch.bincount(truth[prediction == truth], minlength=3).cpu().numpy()
    metrics = {key: totals[key] / count for key in ("action_mse", "reward_mse", "state_mse")}
    metrics["status_ce"] = totals["weighted_ce"] / totals["weight"]
    metrics["status_recall"] = [float(c / n) if n else None for c, n in zip(correct, support)]
    metrics["status_support"] = support.astype(int).tolist()
    metrics["loss"] = (metrics["action_mse"] + .3 * metrics["reward_mse"]
                       + .5 * metrics["status_ce"] + metrics["state_mse"])
    return metrics


def train_generator(args):
    seed = resolve_seed(args.seed)
    rng = seed_run(seed)
    manifest = read_json(args.cache / "manifest.json")
    model_dir = resolve_model_dir(args.model, manifest.get("model_dir"))
    raw, val = [load_split(args.cache, key) for key in ("train", "val")]
    stats = observation_stats(raw)
    rewards = np.concatenate([ep.reward for ep in raw])
    reward_mean, reward_std = float(rewards.mean()), max(.01, float(rewards.std()))
    train = [scale_episode(ep, stats, reward_mean, reward_std) for ep in raw]
    val = [scale_episode(ep, stats, reward_mean, reward_std) for ep in val]
    train_chunks = list(windows(train, args.chunk, args.overlap))
    val_chunks = list(windows(val, args.chunk, args.overlap))
    max_steps = max(args.max_steps, max(len(ep.action) for ep in train + val))
    model, tokenizer = load_model(model_dir, args.device, STATE_DIM, max_steps, args.rank,
                                  training=True)
    trainable = {key: param for key, param in model.named_parameters() if param.requires_grad}
    print(f"Trainable generator parameters: {sum(p.numel() for p in trainable.values()):,}; "
          f"Qwen dtype: {model.backbone.dtype}; semantic alignment steps: {args.align_steps}",
          flush=True)

    if args.align_steps:
        encoders = [model.state_encoder, model.reward_encoder, model.status_encoder,
                    model.action_encoder, model.fusion]
        optimizer = torch.optim.AdamW([p for module in encoders for p in module.parameters()],
                                      lr=6e-5, weight_decay=.02)
        index = [(i, t) for i, ep in enumerate(train) for t in range(len(ep.action))]
        for step in range(1, args.align_steps + 1):
            chosen = [index[i] for i in rng.integers(len(index), size=args.align_batch)]
            loss = alignment_loss(model, tokenizer, raw, train, chosen)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 100 == 0 or step == args.align_steps:
                print(f"Alignment {step}/{args.align_steps}: {loss.item():.5f}", flush=True)

    rng = seed_run(seed)
    counts = np.bincount(np.concatenate([ep.status for ep in train]), minlength=3)
    class_weights = torch.tensor((counts[0] / counts.clip(min=1)) ** .5, device=args.device,
                                 dtype=torch.float32).clamp(1, 20)
    optimizer = torch.optim.AdamW(trainable.values(), lr=5e-5, weight_decay=.02)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_chunks))
        batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        for start in range(0, len(batches), args.accumulate):
            group = batches[start:start + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            for indices in group:
                batch = batch_windows([train_chunks[i] for i in indices], args.device)
                loss, _ = model.loss(batch, class_weights)
                (loss / len(group)).backward()
            try:
                torch.nn.utils.clip_grad_norm_(trainable.values(), 1., error_if_nonfinite=True)
            except RuntimeError as error:
                error.add_note(f"Generator epoch {epoch}, update {start // args.accumulate + 1}, "
                               f"Qwen dtype {model.backbone.dtype}, chunk indices "
                               f"{np.concatenate(group).tolist()}")
                raise
            optimizer.step()
        metrics = generator_metrics(model, val_chunks, args.batch_size, class_weights, args.device)
        print(f"Epoch {epoch}/{args.epochs} validation {metrics}", flush=True)
        if metrics["loss"] < best:
            best = metrics["loss"]
            save_checkpoint(args.out, dict(params={k: p.detach().cpu() for k, p in trainable.items()},
                                           cache_id=manifest["cache_id"], model_dir=model_dir,
                                           rank=args.rank, max_steps=max_steps,
                                           stats=tensor_statistics(stats), reward_mean=reward_mean,
                                           reward_std=reward_std, epoch=epoch,
                                           align_steps=args.align_steps, validation=metrics))
    if not np.isfinite(best):
        raise ValueError("No finite generator validation loss")


def train_alignment_ablation(args):
    if len(args.align_steps) != len(args.devices):
        raise SystemExit("Pass one --devices entry for each --align-steps value.")
    if len(set(args.align_steps)) != len(args.align_steps):
        raise SystemExit("--align-steps values must be distinct.")

    manifest = read_json(args.cache / "manifest.json")
    model_dir = resolve_model_dir(args.model, manifest.get("model_dir"))
    common = [sys.executable, "-u", str(Path(__file__).resolve()), "train-generator",
              "--model", model_dir, "--cache", str(args.cache), "--seed", str(resolve_seed(args.seed))]
    for name in ("batch_size", "epochs", "align_batch", "rank", "chunk", "overlap", "accumulate",
                 "max_steps"):
        common.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))

    jobs = []
    for steps, device in zip(args.align_steps, args.devices):
        run_dir = args.out / f"align-{steps}"
        command = [*common, "--device", device, "--align-steps", str(steps),
                   "--out", str(run_dir / "saft.pt")]
        jobs.append((run_dir, command))
    if args.dry_run:
        for run_dir, command in jobs:
            print(f"{shlex.join(command)} > {shlex.quote(str(run_dir / 'train.log'))} 2>&1")
        return

    try:
        args.out.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"Output path already exists: {args.out}. Choose a new --out directory.") from None

    processes = []
    failed = False
    try:
        for run_dir, command in jobs:
            run_dir.mkdir()
            log_path = run_dir / "train.log"
            with log_path.open("wb") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            processes.append((process, log_path))
            print(f"Started {run_dir.name} (PID {process.pid}); log: {log_path}", flush=True)
        for process, log_path in processes:
            code = process.wait()
            print(f"{log_path.parent.name} exited with code {code}; log: {log_path}", flush=True)
            failed |= code != 0
    finally:
        for process, _ in processes:
            if process.poll() is None:
                process.terminate()
        for process, _ in processes:
            process.wait()
    if failed:
        raise SystemExit(1)


def generate(args):
    rng = seed_run(args.seed)
    manifest = read_json(args.cache / "manifest.json")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["cache_id"] != manifest["cache_id"]:
        raise ValueError("Generator checkpoint and feature cache use different splits")
    model_dir = resolve_model_dir(args.model, checkpoint.get("model_dir", manifest.get("model_dir")))
    print(f"Loading generator from {model_dir} on {args.device}", flush=True)
    model, _ = load_model(model_dir, args.device, STATE_DIM,
                          checkpoint["max_steps"], checkpoint["rank"])
    expected = {key for key, param in model.named_parameters() if param.requires_grad}
    if checkpoint["params"].keys() != expected:
        raise ValueError("Generator checkpoint has missing or unexpected adapter/task parameters")
    model.load_state_dict(checkpoint["params"], strict=False)
    model.eval()
    stats = arrays(checkpoint["stats"])
    mean, std = stats["state_mean"], stats["state_std"]
    lo, hi = (stats["state_min"] - mean) / std, (stats["state_max"] - mean) / std
    names = manifest["splits"]["train"]
    if args.episodes > len(names):
        raise ValueError(f"At most {len(names)} distinct training seeds are available")
    order = rng.choice(len(names), size=args.episodes or len(names), replace=False)
    empty_directory(args.out)
    entries = []
    started = monotonic()
    print(f"Generating {len(order)} episodes, up to {args.horizon} steps each "
          f"(two Qwen forwards per step); output: {args.out}", flush=True)
    print("--episodes 0 selects all training seeds; use --episodes 1 for a smoke run.", flush=True)
    for i in order:
        episode_started = monotonic()
        number = len(entries) + 1
        print(f"Episode {number}/{len(order)}: starting from {names[i]}", flush=True)

        def report_progress(step, horizon):
            if step == 1 or step % 50 == 0 or step == horizon:
                print(f"Episode {number}/{len(order)}: step {step}/{horizon}, "
                      f"elapsed {monotonic() - episode_started:.1f}s", flush=True)

        initial = Episode.load(args.cache / names[i]).state[0]
        episode, capped = rollout(model, (initial - mean) / std, args.horizon,
                                  checkpoint["reward_mean"], checkpoint["reward_std"], lo, hi,
                                  progress=report_progress)
        state = episode.state * std + mean
        state[0] = initial
        name = f"synthetic-{len(entries):05d}.npz"
        Episode(state, episode.action, episode.reward, episode.status).save(args.out / name)
        entries.append(dict(file=name, initial_episode=names[i], steps=len(episode.action),
                            episode_return=float(episode.reward.sum()), status=int(episode.status[-1]),
                            reached_horizon=capped))
        elapsed = monotonic() - started
        remaining = elapsed / len(entries) * (len(order) - len(entries))
        print(f"Generated {len(entries)}/{len(order)} episodes; {len(episode.action)} steps "
              f"in {monotonic() - episode_started:.1f}s; estimated remaining {remaining / 60:.1f} min",
              flush=True)
    write_json(args.out / "manifest.json", dict(cache_id=manifest["cache_id"],
                                                feature_version=FEATURE_VERSION, horizon=args.horizon,
                                                align_steps=checkpoint["align_steps"],
                                                checkpoint=str(args.checkpoint.resolve()), episodes=entries))


def add_generator_training_options(cmd):
    cmd.add_argument("--cache", type=Path, required=True)
    cmd.add_argument("--model", type=Path, help="Local Qwen weights override for the feature manifest")
    cmd.add_argument("--batch-size", type=positive, default=2)
    cmd.add_argument("--epochs", type=positive, default=20)
    cmd.add_argument("--align-batch", type=positive, default=128)
    cmd.add_argument("--rank", type=nonnegative, default=16)
    cmd.add_argument("--chunk", type=positive, default=128)
    cmd.add_argument("--overlap", type=nonnegative, default=32)
    cmd.add_argument("--accumulate", type=positive, default=8)
    cmd.add_argument("--max-steps", type=positive, default=401)


def add_commands(commands):
    cmd = add_command(commands, "prepare", prepare)
    cmd.add_argument("--data", type=Path, required=True, help="Directory containing real episode NPZ files")
    cmd.add_argument("--model", type=Path, required=True, help="Local Qwen weights directory")
    cmd.add_argument("--episode-glob", default="USV-team=0-*.npz",
                     help="Episode filename pattern relative to --data (default: %(default)s)")
    cmd.add_argument("--limit", type=nonnegative, default=0)
    cmd.add_argument("--batch-size", type=positive, default=32)

    cmd = add_command(commands, "train-generator", train_generator)
    add_generator_training_options(cmd)
    cmd.add_argument("--align-steps", type=nonnegative, default=2000,
                     help="Semantic alignment optimizer steps before fine-tuning; 0 skips alignment (default: %(default)s)")

    cmd = add_command(commands, "train-alignment-ablation", train_alignment_ablation, device_and_seed=False)
    add_generator_training_options(cmd)
    cmd.add_argument("--seed", type=nonnegative, help="Shared random seed when omitted")
    cmd.add_argument("--align-steps", nargs="+", type=nonnegative, default=[0, 10000],
                     help="Semantic alignment step counts for independent runs (default: 0 10000)")
    cmd.add_argument("--devices", nargs="+", required=True,
                     help="One PyTorch device per step count, e.g. cuda:0 cuda:1")
    cmd.add_argument("--dry-run", action="store_true", help="Print launch commands without training")

    cmd = add_command(commands, "generate", generate)
    cmd.add_argument("--cache", type=Path, required=True)
    cmd.add_argument("--model", type=Path, help="Local Qwen weights override for the generator checkpoint")
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--horizon", type=positive, default=401)
    cmd.add_argument("--episodes", type=nonnegative, default=0,
                     help="Number of training seeds to generate from (0: all; use 1 for a smoke run)")


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    add_commands(root.add_subparsers(dest="stage", required=True))
    return root


if __name__ == "__main__":
    options = parser().parse_args()
    options.run(options)
