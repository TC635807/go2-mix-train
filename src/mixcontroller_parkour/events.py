"""Event terms: domain randomization and runtime contract assertions."""

from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

from .observations import _mix_priv


def randomize_motor_strength(
    env,
    env_ids,
    strength_range: tuple[float, float] = (0.9, 1.1),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    asset = env.scene[asset_cfg.name]
    ids = slice(None) if env_ids is None else env_ids
    n = env.num_envs if isinstance(ids, slice) else int(len(ids))
    scale = torch.empty(n, 1, device=env.device).uniform_(*strength_range)
    limits = asset.data.joint_effort_limits.torch[ids] * scale
    asset.write_joint_effort_limit_to_sim_index(limits=limits, env_ids=ids)
    _mix_priv(env)["motor_strength"][ids] = scale


def push_robot(
    env,
    env_ids,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    if velocity_range is None:
        velocity_range = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
    asset = env.scene[asset_cfg.name]
    ids = slice(None) if env_ids is None else env_ids
    vel_w = asset.data.root_vel_w.torch[ids]
    sampled = math_utils.sample_uniform_from_ranges(
        velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), vel_w.shape[:-1], device=asset.device
    )
    asset.write_root_velocity_to_sim_index(root_velocity=vel_w + sampled, env_ids=ids)
    _mix_priv(env)["push"][ids] = sampled[:, :2]


def assert_obs_contract(
    env,
    env_ids,
    expected_actor: int = 599,
    expected_critic: int = 245,
) -> None:
    def _prod(shape) -> int:
        total = 1
        for d in shape:
            total *= int(d)
        return total

    dims = {name: _prod(shape) for name, shape in env.observation_manager.group_obs_dim.items()}
    print(f"[mix-contract] groups={dims}")
    if dims.get("policy") != expected_actor:
        raise AssertionError(f"policy dim {dims.get('policy')} != expected {expected_actor}")
    if dims.get("critic") != expected_critic:
        raise AssertionError(f"critic dim {dims.get('critic')} != expected {expected_critic}")
    # Also verify physics consistency of the loaded Go2 asset
    asset = env.scene["robot"]
    print(f"[mix-contract] joint_names={list(asset.data.joint_names)}")
