"""Shared command-line arguments and checkpoint helpers."""

import argparse
from pathlib import Path
from secrets import randbelow

import numpy as np
import torch


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def resolve_seed(seed):
    return randbelow(2**31) if seed is None else seed


def seed_run(seed):
    seed = resolve_seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def tensor_statistics(stats):
    return {key: torch.from_numpy(value) for key, value in stats.items()}


def arrays(stats):
    return {key: value.cpu().numpy() for key, value in stats.items()}


def resolve_model_dir(override, recorded=None):
    location = override if override is not None else recorded
    if location is None:
        raise ValueError("Pass --model with the path to the local Qwen weights directory.")
    path = Path(location).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Qwen weights directory does not exist: {path}. Pass --model to set its local path.")
    return str(path.resolve())


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def mix_fraction(value):
    value = float(value)
    if not 0. <= value <= 1.:
        raise argparse.ArgumentTypeError("expected a synthetic fraction in [0, 1]")
    return value or 0.


def add_command(commands, name, run, *, device_and_seed=True, requires_out=True):
    command = commands.add_parser(name, help=name.replace("-", " "))
    command.set_defaults(run=run)
    command.add_argument("--out", type=Path, required=requires_out)
    if device_and_seed:
        command.add_argument("--device", default="cuda")
        command.add_argument("--seed", type=nonnegative, help="Randomly generated when omitted")
    return command
