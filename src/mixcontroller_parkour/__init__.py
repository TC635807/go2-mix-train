"""Unitree Go2 complex-terrain locomotion task package (MixController v2)."""

from __future__ import annotations

import gymnasium as gym

from . import env_cfg as _env_cfg
from . import ppo_cfg as _ppo_cfg
from .layout import CRITIC_DIM, POLICY_DIM, check_layout

__version__ = "2.0.0"

check_layout()

ROUGH_TASK_ID = "Isaac-Velocity-Mix-Rough-UnitreeGo2"
STONES_TASK_ID = "Isaac-Velocity-Mix-Stones-UnitreeGo2"
FLAT_TASK_ID = "Isaac-Velocity-Mix-Flat-UnitreeGo2"

for _task_id, _cfg_name in (
    (ROUGH_TASK_ID, "MixGo2RoughEnvCfg"),
    (STONES_TASK_ID, "MixGo2StonesEnvCfg"),
    (FLAT_TASK_ID, "MixGo2FlatEnvCfg"),
):
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_env_cfg.__name__}:{_cfg_name}",
            "rsl_rl_cfg_entry_point": f"{_ppo_cfg.__name__}:MixPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

__all__ = ["ROUGH_TASK_ID", "STONES_TASK_ID", "FLAT_TASK_ID", "POLICY_DIM", "CRITIC_DIM", "check_layout"]
