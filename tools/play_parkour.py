#!/usr/bin/env python3
"""Playback launcher for the Go2 parkour task package (mirror of tools/train_parkour.py).

Registers ``Isaac-Velocity-Parkour-S0-UnitreeGo2`` before the stock Isaac Lab play entrypoint runs,
so ``--checkpoint`` / ``--num_envs`` behave exactly as upstream. Run it with the Isaac Lab venv
interpreter:

    cd "/home/tc63/Issac Lab/IsaacLab-3.0"
    ISAACSIM_ASSET_ROOT="https://assets.simready.cn/Assets/Isaac/6.2" \
      .venv/bin/python "/home/tc63/Issac Lab/go2-mix-train/tools/play_parkour.py" \
      --rl_library rsl_rl --task Isaac-Velocity-Parkour-S0-UnitreeGo2 --num_envs 64 \
      --checkpoint logs/rsl_rl/go2_parkour_s0/<run>/model_449.pt
"""

import os
import sys

import warp as wp

wp.config.enable_backward = False

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(WORKSPACE, "src"), WORKSPACE):
    if p not in sys.path:
        sys.path.insert(0, p)

import mixcontroller_parkour  # noqa: E402,F401  (registers the gym ids)

from isaaclab_rl.entrypoints import run_play_cli  # noqa: E402


def main(argv=None) -> int:
    return run_play_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
