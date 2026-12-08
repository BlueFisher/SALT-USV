"""Compatibility entry point. Use usv_finetune.py and usv_policy.py for new runs."""

import argparse

import usv_finetune
import usv_policy


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="stage", required=True)
    usv_finetune.add_commands(commands)
    usv_policy.add_commands(commands)
    return root


if __name__ == "__main__":
    options = parser().parse_args()
    options.run(options)
