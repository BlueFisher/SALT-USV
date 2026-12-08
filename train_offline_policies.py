"""Train one offline USV policy and evaluate it in Unity."""

import argparse
from contextlib import nullcontext
from errno import EADDRINUSE
from hashlib import sha256
from os import environ, fsencode
from pathlib import Path
import shlex
import socket
import subprocess
import sys

from usv_cli import mix_fraction, nonnegative, positive
from usv_data import read_json
from usv_offline import ALGORITHMS, synthetic_batch_size


OFFLINE_RUNS = Path(__file__).resolve().parent / "runs/usv/offline"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--align", type=nonnegative, required=True, help="Generator alignment steps")
    parser.add_argument("--mix", type=mix_fraction, required=True, help="Synthetic fraction in [0, 1]")
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--seed", type=nonnegative, required=True, help="Seed for training and evaluation")
    parser.add_argument("--features", "--cache", type=Path, required=True, help="Real feature cache directory")
    parser.add_argument("--synthetic", type=Path, help="Synthetic trajectory directory (required for mix > 0)")
    parser.add_argument("--policy-dir", type=Path, default=OFFLINE_RUNS,
                        help="Checkpoint directory (default: runs/usv/offline)")
    parser.add_argument("--steps", type=positive, default=500000)
    parser.add_argument("--batch-size", type=positive, default=256)
    parser.add_argument("--burn-in", type=nonnegative, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--behavior-steps", type=positive, default=20000)
    parser.add_argument("--episodes", type=positive, default=100, help="Episodes per Unity scene")
    parser.add_argument("--n-envs", type=int, choices=range(1, 11), default=10, metavar="1-10")
    parser.add_argument("--horizon", type=positive, default=401)
    parser.add_argument("--port", type=nonnegative, default=0, help="Unity port (0 selects a free port)")
    parser.add_argument("--save-episodes", action="store_true", help="Save per-episode trajectories")
    parser.add_argument("--overwrite", action="store_true",
                        help="Retrain from scratch and replace the existing checkpoint and evaluation")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = parser.parse_args(argv)

    if args.mix > 0 and args.synthetic is None:
        parser.error("--synthetic is required when --mix is greater than zero")

    mix = str(args.mix).removesuffix(".0")
    name = f"align-{args.align}-mix-{mix}-{args.algorithm}-seed-{args.seed}"
    checkpoint = args.policy_dir / f"{name}.pt"
    output = args.policy_dir / "eval" / f"{name}.json"
    worker = [sys.executable, "-u", str(Path(__file__).resolve().with_name("usv_policy.py"))]
    common = ["--algorithm", args.algorithm, "--seed", str(args.seed), "--device", args.device]
    train = [
        *worker, "train-policy", *common, "--cache", str(args.features), "--mix", mix,
        "--steps", str(args.steps), "--batch-size", str(args.batch_size), "--burn-in", str(args.burn_in),
        "--out", str(checkpoint),
    ]
    if args.mix > 0:
        train.extend(["--synthetic", str(args.synthetic)])
    if args.algorithm == "cosiql":
        train.extend(["--behavior-steps", str(args.behavior_steps)])
    evaluate = [
        *worker, "evaluate", *common, "--checkpoint", str(checkpoint),
        "--episodes", str(args.episodes), "--n-envs", str(args.n_envs),
        "--horizon", str(args.horizon), "--port", str(args.port), "--out", str(output),
    ]
    if args.save_episodes:
        evaluate.append("--save-episodes")

    reservation = nullcontext() if args.dry_run else socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    with reservation as lock:
        if lock is not None:
            # Reserve this run across both stages, including when a child outlives the launcher.
            path_key = sha256(fsencode(checkpoint.resolve())).digest()
            try:
                lock.bind(b"\0usv-offline-policy-" + path_key)
            except OSError as error:
                if error.errno != EADDRINUSE:
                    raise
                parser.error(f"Run is already in progress: {checkpoint}")

        stages = []
        train_needed = args.overwrite or not checkpoint.is_file()
        if train_needed:
            try:
                synthetic_batch_size(args.batch_size, args.mix)
            except ValueError as error:
                parser.error(str(error))
            for directory in (args.features, args.synthetic) if args.mix > 0 else (args.features,):
                manifest = directory / "manifest.json"
                if not manifest.is_file():
                    parser.error(f"Missing manifest: {manifest}")
            if args.mix > 0:
                recorded_align = read_json(args.synthetic / "manifest.json").get("align_steps")
                if recorded_align is not None and recorded_align != args.align:
                    parser.error(f"--align {args.align} does not match synthetic manifest align_steps={recorded_align}")
            stages.append(("Training", train))
        if train_needed or not output.is_file() or output.stat().st_mtime_ns < checkpoint.stat().st_mtime_ns:
            stages.append(("Unity evaluation", evaluate))
        if not stages:
            print(f"Run already complete: {output}", flush=True)

        for label, command in stages:
            print(f"{label}: {name} (align={args.align}, mix={mix})", flush=True)
            env = {**environ, "DISPLAY": ":0"} if command is evaluate else None
            if args.dry_run:
                prefix = f'DISPLAY={env["DISPLAY"]} ' if env is not None else ""
                print(prefix + shlex.join(command), flush=True)
                continue
            try:
                subprocess.run(command, check=True, pass_fds=(lock.fileno(),), env=env)
            except subprocess.CalledProcessError as error:
                print(f"{label} failed for {name} (exit code {error.returncode}).", file=sys.stderr)
                return error.returncode if error.returncode > 0 else 128 - error.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
