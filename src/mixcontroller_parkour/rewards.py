"""Principled reward terms for Go2 complex-terrain locomotion.

Synthesizes standard dense rewards from:
- Learning to Walk in Minutes (Rudin et al., 2022)
- DreamWaQ (Nahrendra et al., 2023)
- MARG (2025) & Unitree RL Lab
"""

from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from .observations import ground_height_at_feet, ground_height_under_base


def _body_ids(sel: SceneEntityCfg):
    ids = getattr(sel, "body_ids", None)
    return slice(None) if ids is None else ids


def _joint_ids(sel: SceneEntityCfg):
    ids = getattr(sel, "joint_ids", None)
    return slice(None) if ids is None else ids


def track_lin_vel_xy_exp(
    env,
    command_name: str = "base_velocity",
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``exp(-||v_cmd_xy - v_xy||^2 / std^2)`` in body frame."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    vel = asset.data.root_lin_vel_b.torch[:, :2]
    err = torch.sum(torch.square(cmd - vel), dim=-1)
    return torch.exp(-err / (float(std) ** 2))


def track_ang_vel_z_exp(
    env,
    command_name: str = "base_velocity",
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``exp(-(w_cmd_z - w_z)^2 / std^2)`` in body frame."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    vel = asset.data.root_ang_vel_b.torch[:, 2]
    return torch.exp(-torch.square(cmd - vel) / (float(std) ** 2))


def feet_air_time(
    env,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    threshold: float = 0.25,
) -> torch.Tensor:
    """Reward foot swing duration above ``threshold`` at touchdown, gated by non-zero command."""
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = _body_ids(sensor_cfg)
    first_contact = sensor.compute_first_contact(env.step_dt)[:, ids]
    last_air = sensor.data.last_air_time.torch[:, ids]
    rew = torch.sum((last_air - float(threshold)).clamp_min(0.0) * first_contact.to(last_air.dtype), dim=-1)
    cmd = env.command_manager.get_command(command_name)[:, :3]
    moving = (torch.linalg.norm(cmd[:, :2], dim=-1) + 0.5 * cmd[:, 2].abs()) > 0.1
    return rew * moving.to(rew.dtype)


def lin_vel_z_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.square(env.scene[asset_cfg.name].data.root_lin_vel_b.torch[:, 2])


def ang_vel_xy_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.sum(torch.square(env.scene[asset_cfg.name].data.root_ang_vel_b.torch[:, :2]), dim=-1)


def flat_orientation_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.sum(torch.square(env.scene[asset_cfg.name].data.projected_gravity_b.torch[:, :2]), dim=-1)


def base_height_l2(
    env,
    target_height: float = 0.30,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terrain-relative squared base height error."""
    asset = env.scene[asset_cfg.name]
    ground = ground_height_under_base(env, sensor_cfg)
    clearance = asset.data.root_pos_w.torch[:, 2] - ground
    return torch.square(clearance - float(target_height))


def dof_acc_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    acc = env.scene[asset_cfg.name].data.joint_acc.torch[:, _joint_ids(asset_cfg)]
    return torch.sum(torch.square(acc), dim=-1)


def dof_torques_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    tau = env.scene[asset_cfg.name].actuators.applied_effort.torch[:, _joint_ids(asset_cfg)]
    return torch.sum(torch.square(tau), dim=-1)


def dof_power_l1(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """DreamWaQ mechanical power penalty ``sum(|tau * qd|)``."""
    asset = env.scene[asset_cfg.name]
    jids = _joint_ids(asset_cfg)
    tau = asset.actuators.applied_effort.torch[:, jids]
    qd = asset.data.joint_vel.torch[:, jids]
    return torch.sum(torch.abs(tau * qd), dim=-1)


def action_rate_l2(env) -> torch.Tensor:
    diff = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(torch.square(diff), dim=-1)


def action_smoothness_l2(env) -> torch.Tensor:
    """Second-order action difference ``||a_t - 2 a_{t-1} + a_{t-2}||^2`` (DreamWaQ)."""
    action = env.action_manager.action
    prev = env.action_manager.prev_action
    hist = getattr(env, "_mix_action_prev2", None)
    if hist is None or hist.shape != action.shape:
        hist = prev.clone()
        env._mix_action_prev2 = hist
    elif bool((env.episode_length_buf <= 1).any()):
        fresh = (env.episode_length_buf <= 1).unsqueeze(-1)
        hist = torch.where(fresh, prev, hist)
        env._mix_action_prev2 = hist
    second = action - 2.0 * prev + hist
    hist.copy_(prev)
    return torch.sum(torch.square(second), dim=-1)


def feet_slide(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize horizontal foot velocity while in ground contact."""
    sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, _body_ids(sensor_cfg), :]
    in_contact = (torch.linalg.norm(forces, dim=-1) > float(threshold)).to(forces.dtype)
    foot_vel = asset.data.body_lin_vel_w.torch[:, _body_ids(asset_cfg), :2]
    return torch.sum(torch.linalg.norm(foot_vel, dim=-1) * in_contact, dim=-1)


def feet_stumble(
    env,
    sensor_cfg: SceneEntityCfg,
    ratio: float = 4.0,
    min_horiz_force: float = 5.0,
) -> torch.Tensor:
    """Penalize feet hitting vertical surfaces (horizontal force > ratio * vertical force)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, _body_ids(sensor_cfg), :]
    f_xy = torch.linalg.norm(forces[..., :2], dim=-1)
    f_z = forces[..., 2].abs()
    stumble = (f_xy > float(ratio) * f_z) & (f_xy > float(min_horiz_force))
    return stumble.any(dim=-1).to(forces.dtype)


def undesired_contacts(
    env,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Count of non-foot bodies experiencing contact force > threshold."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, _body_ids(sensor_cfg), :]
    return (torch.linalg.norm(forces, dim=-1) > float(threshold)).sum(dim=-1).to(forces.dtype)


def dof_pos_limits(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint positions exceeding soft joint limits."""
    asset = env.scene[asset_cfg.name]
    jids = _joint_ids(asset_cfg)
    q = asset.data.joint_pos.torch[:, jids]
    limits = asset.data.soft_joint_pos_limits.torch[:, jids, :]
    out_of_limits = -(q - limits[..., 0]).clamp_max(0.0) + (q - limits[..., 1]).clamp_min(0.0)
    return torch.sum(out_of_limits, dim=-1)


def joint_deviation_l1(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Light penalty on joint deviation from nominal standing pose (especially hip joints)."""
    asset = env.scene[asset_cfg.name]
    jids = _joint_ids(asset_cfg)
    diff = asset.data.joint_pos.torch[:, jids] - asset.data.default_joint_pos.torch[:, jids]
    return torch.sum(torch.abs(diff), dim=-1)


def feet_clearance(
    env,
    sensor_cfg: SceneEntityCfg,
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    command_name: str = "base_velocity",
    target_height: float = 0.11,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize low swing-foot clearance relative to local terrain when moving (cannot be reward-hacked)."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, _body_ids(sensor_cfg), :]
    in_swing = (torch.linalg.norm(forces, dim=-1) <= float(contact_threshold)).to(forces.dtype)

    foot_pos_w = asset.data.body_pos_w.torch[:, _body_ids(asset_cfg), :]
    foot_vel_xy = torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, _body_ids(asset_cfg), :2], dim=-1)
    ground_z = ground_height_at_feet(env, height_sensor_cfg, foot_pos_w)
    # Foot sphere radius is ~0.022 m; penalize shortfall below target_height during fast swing
    clearance = (foot_pos_w[..., 2] - ground_z - 0.022).clamp_min(0.0)
    shortfall = (float(target_height) - clearance).clamp_min(0.0)
    pen = torch.sum(torch.square(shortfall) * foot_vel_xy.clamp(0.0, 2.0) * in_swing, dim=-1)

    cmd = env.command_manager.get_command(command_name)[:, :3]
    moving = (torch.linalg.norm(cmd[:, :2], dim=-1) + 0.5 * cmd[:, 2].abs()) > 0.1
    return pen * moving.to(pen.dtype)


def foothold_on_stone(
    env,
    sensor_cfg: SceneEntityCfg,
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    command_name: str = "base_velocity",
    margin: float = 0.06,
) -> torch.Tensor:
    """Reward accurate touchdowns on top of stepping stones / support surfaces when moving."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, _body_ids(sensor_cfg)]
    foot_pos_w = asset.data.body_pos_w.torch[:, _body_ids(asset_cfg), :]
    support_z = ground_height_under_base(env, height_sensor_cfg).unsqueeze(-1)
    ground_z_foot = ground_height_at_feet(env, height_sensor_cfg, foot_pos_w)
    on_support = (foot_pos_w[..., 2] >= (support_z - float(margin))) & (
        ground_z_foot >= (support_z - float(margin) - 0.03)
    )
    rew = torch.sum(first_contact.to(foot_pos_w.dtype) * on_support.to(foot_pos_w.dtype), dim=-1)
    cmd = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.linalg.norm(cmd, dim=-1).clamp_min(1e-6)
    vel_xy = asset.data.root_lin_vel_b.torch[:, :2]
    # Require actual progress along commanded direction (>0.15 m/s) to allow careful stepping-stone gaits
    v_proj = torch.sum(vel_xy * (cmd / cmd_norm.unsqueeze(-1)), dim=-1)
    moving = (cmd_norm > 0.12) & (v_proj > 0.15)
    return rew * moving.to(rew.dtype)


def stone_foothold_dense(
    env,
    sensor_cfg: SceneEntityCfg,
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    pit_thresh: float = 0.032,
    margin_radius: float = 0.09,
) -> torch.Tensor:
    """BeamDojo-style multi-point foothold margin + smooth distance-to-nearest-stone penalty.

    - Zero penalty on flat/stairs/rough/stone-centers (all nearby rays >= support_z - pit_thresh).
    - Smoothly penalizes feet stepping on stone edges (partial safe fraction) or into pits
      (0 safe fraction + continuous XY distance to nearest safe stone ray).
    - Works identically in Stage 1 (soft -0.05m grooves) and Stage 2 (real -0.60m pits).
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    height_sensor = env.scene.sensors[height_sensor_cfg.name]

    forces = contact_sensor.data.net_forces_w.torch[:, _body_ids(sensor_cfg), :]
    in_contact = torch.linalg.norm(forces, dim=-1) > 1.0  # (N, 4)

    foot_pos_w = asset.data.body_pos_w.torch[:, _body_ids(asset_cfg), :]  # (N, 4, 3)
    support_z = ground_height_under_base(env, height_sensor_cfg).unsqueeze(-1)  # (N, 1)
    # CRITICAL: Never penalize swing legs flying over a gap!
    # Only penalize feet that are actually in contact OR have dropped below the stone top surface.
    low_or_contact = in_contact | (foot_pos_w[..., 2] < (support_z - 0.01))  # (N, 4)

    hits = height_sensor.data.ray_hits_w.torch  # (N, 187, 3)
    hit_z = hits[..., 2]
    valid_ray = torch.isfinite(hit_z)
    safe_ray = valid_ray & (hit_z >= (support_z - float(pit_thresh)))  # (N, 187)

    # Only apply on envs that actually have pit rays nearby (no GPU->CPU sync!)
    has_pit = (valid_ray & (~safe_ray)).any(dim=-1)  # (N,)

    # Fast squared XY distance via expanded dot product: ||a-b||^2 = |a|^2 + |b|^2 - 2 a.b
    f_xy = foot_pos_w[..., :2]  # (N, 4, 2)
    h_xy = hits[..., :2]  # (N, 187, 2)
    dist2 = (
        (f_xy * f_xy).sum(dim=-1, keepdim=True)
        + (h_xy * h_xy).sum(dim=-1).unsqueeze(1)
        - 2.0 * torch.bmm(f_xy, h_xy.transpose(1, 2))
    ).clamp_min(0.0)  # (N, 4, 187)

    # 1) Local safe support fraction within margin_radius around each foot (pushes feet toward stone center)
    r2 = float(margin_radius) * float(margin_radius)
    near_valid = valid_ray[:, None, :] & (dist2 <= r2)
    near_safe = safe_ray[:, None, :] & (dist2 <= r2)
    near_cnt = near_valid.sum(dim=-1).to(foot_pos_w.dtype)
    safe_frac = torch.where(
        near_cnt > 0.0,
        near_safe.sum(dim=-1).to(foot_pos_w.dtype) / near_cnt.clamp_min(1.0),
        torch.ones_like(near_cnt),
    )
    edge_or_pit_pen = (1.0 - safe_frac)  # 0 at center, ~0.5 on edge, 1.0 in pit

    # 2) Continuous XY distance to nearest safe stone ray when foot is over a pit
    safe_dist2 = dist2.masked_fill(~safe_ray[:, None, :], 1e4)
    min_safe_dist = torch.sqrt(safe_dist2.min(dim=-1).values.clamp_min(1e-8)).clamp_max(0.35)
    # Zero distance penalty if foot is already within 5cm of a safe ray
    dist_pen = (min_safe_dist - 0.05).clamp_min(0.0) * 3.0

    pen_per_foot = (edge_or_pit_pen + dist_pen) * low_or_contact.to(foot_pos_w.dtype)
    return torch.sum(pen_per_foot, dim=-1) * has_pit.to(foot_pos_w.dtype)


def feet_in_pit(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_calf"),
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_foot"),
    depth_margin: float = 0.03,
) -> torch.Tensor:
    """Strict contact-gated pit penalty (BeamDojo): 0 for airborne swing legs, strong penalty for landing in pit/groove."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    forces = contact_sensor.data.net_forces_w.torch[:, _body_ids(sensor_cfg), :]
    in_contact = torch.linalg.norm(forces, dim=-1) > 1.0  # (N, 4)

    support_z = ground_height_under_base(env, height_sensor_cfg).unsqueeze(-1)  # (N, 1)
    foot_pos_w = asset.data.body_pos_w.torch[:, _body_ids(asset_cfg), :]
    foot_z = foot_pos_w[..., 2]

    # 1) Foot physically dropped into a deep pit (Stage 2)
    drop = (support_z - float(depth_margin) - foot_z).clamp_min(0.0)
    # 2) Foot in STANCE CONTACT on a groove/pit cell (works identically in Stage 1 -0.05m & Stage 2 -0.60m!)
    ground_z_foot = ground_height_at_feet(env, height_sensor_cfg, foot_pos_w)
    landed_in_pit = (in_contact & (ground_z_foot < (support_z - 0.032))).to(foot_z.dtype)
    return torch.sum(landed_in_pit + 4.0 * drop, dim=-1)


def knee_height_penalty(
    env,
    min_height: float = 0.12,
    height_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    calf_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*_calf"),
) -> torch.Tensor:
    """Strongly penalize elbow/knee collapse onto ground without penalizing high-stepping swing legs."""
    asset = env.scene[calf_cfg.name]
    support_z = ground_height_under_base(env, height_sensor_cfg).unsqueeze(-1)
    calf_z = asset.data.body_pos_w.torch[:, _body_ids(calf_cfg), 2]
    shortfall = (float(min_height) - (calf_z - support_z)).clamp_min(0.0)
    return torch.sum(torch.square(shortfall), dim=-1)


def front_thigh_hyperextend(
    env,
    min_thigh: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["FL_thigh_joint", "FR_thigh_joint"]),
) -> torch.Tensor:
    """Penalize front thigh hyperextension forward (``q_thigh < min_thigh``) that causes elbow-walking."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch[:, _joint_ids(asset_cfg)]
    shortfall = (float(min_thigh) - q).clamp_min(0.0)
    return torch.sum(torch.square(shortfall), dim=-1)


def stand_still_joint_deviation(
    env,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint deviation when commanded to stand still and not actively recovering from a push."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    cmd_zero = (torch.linalg.norm(cmd[:, :2], dim=-1) + 0.5 * cmd[:, 2].abs()) < 0.05
    calm = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=-1) < 0.15
    jids = _joint_ids(asset_cfg)
    diff = asset.data.joint_pos.torch[:, jids] - asset.data.default_joint_pos.torch[:, jids]
    return torch.sum(torch.abs(diff), dim=-1) * (cmd_zero & calm).to(diff.dtype)
