"""Termination terms for Go2 complex-terrain locomotion."""

from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from .observations import ground_height_under_base


def bad_orientation(
    env,
    limit_angle: float = 1.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when roll/pitch exceeds ``limit_angle`` rad (projected gravity z > -cos(limit))."""
    asset = env.scene[asset_cfg.name]
    gz = asset.data.projected_gravity_b.torch[:, 2]
    return gz > -float(torch.cos(torch.tensor(limit_angle)).item())


def root_height_below_terrain(
    env,
    minimum_height: float = 0.12,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when base clearance above local ground drops below ``minimum_height``."""
    asset = env.scene[asset_cfg.name]
    ground = ground_height_under_base(env, sensor_cfg)
    clearance = asset.data.root_pos_w.torch[:, 2] - ground
    return clearance < float(minimum_height)


def knee_too_low(
    env,
    min_height: float = 0.055,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    calf_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_calf"),
) -> torch.Tensor:
    """Terminate if any elbow/knee joint drops onto the support surface (``calf_z - support_z < min_height``)."""
    asset = env.scene[calf_cfg.name]
    support_z = ground_height_under_base(env, sensor_cfg).unsqueeze(-1)
    calf_z = asset.data.body_pos_w.torch[:, calf_cfg.body_ids, 2]
    return ((calf_z - support_z) < float(min_height)).any(dim=-1)


def stalled_on_terrain(
    env,
    command_name: str = "base_velocity",
    min_speed: float = 0.12,
    grace_steps: int = 125,
    ema_alpha: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate cliff-edge braking / stalling so PPO cannot survive 20s by huddling at stone edge."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    cmd_speed = torch.linalg.norm(cmd, dim=-1)
    vel_xy = asset.data.root_lin_vel_b.torch[:, :2]
    v_proj = torch.sum(vel_xy * (cmd / cmd_speed.clamp_min(1e-6).unsqueeze(-1)), dim=-1)

    ep = env.episode_length_buf
    ema = getattr(env, "_mix_stall_v_ema", None)
    if ema is None or ema.shape[0] != env.num_envs:
        ema = cmd_speed.clone()
        env._mix_stall_v_ema = ema
    reset_mask = ep <= 1
    ema = torch.where(reset_mask, cmd_speed, (1.0 - float(ema_alpha)) * ema + float(ema_alpha) * v_proj)
    env._mix_stall_v_ema = ema

    return (ep > int(grace_steps)) & (cmd_speed >= 0.25) & (ema < float(min_speed))
