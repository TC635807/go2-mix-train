"""Observation terms for Go2 complex-terrain locomotion.

Provides:
- Dual-channel height scan (height + observability mask with riser occlusion, self-occlusion,
  and random sensor dropout).
- 50 Hz proprioceptive history ring buffer (maintained cleanly per env, reset on episode reset).
- Clean privileged critic observations and auxiliary supervision targets.
"""

from __future__ import annotations

import os
import torch
from isaaclab.managers import SceneEntityCfg

from .layout import (
    HISTORY_LEN,
    N_FEET,
    PAST_FRAMES,
    PROPRIO_DIM,
    SCAN_CLIP,
    SCAN_H0,
    SCAN_N,
    SCAN_NX,
    SCAN_NY,
    SCAN_SCALE,
)


def _scan_geometry(env, sensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Use exact robot root_pos_w[:, 2] rather than sensor.data.pos_w[:, 2] - offset_z
    # to avoid pitch/roll cosine lever-arm error from RayCaster's 3D-rotated offset_pos.
    base_z = env.scene["robot"].data.root_pos_w.torch[:, 2]
    hit_z = sensor.data.ray_hits_w.torch[..., 2]
    return base_z, hit_z


def scan_center_index(sensor) -> int:
    pattern = sensor.cfg.pattern_cfg
    res = float(pattern.resolution)
    size = pattern.size
    nx = int(round(size[0] / res)) + 1
    ny = int(round(size[1] / res)) + 1
    off = sensor.cfg.offset.pos
    i = min(max(int(round((-float(off[0]) + size[0] / 2.0) / res)), 0), nx - 1)
    j = min(max(int(round((-float(off[1]) + size[1] / 2.0) / res)), 0), ny - 1)
    if getattr(pattern, "ordering", "xy") == "yx":
        return i * ny + j
    return j * nx + i


def ground_height_under_base(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Mean ground height in a 3x3 patch under the robot base (smooth over stair edges)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    cache = getattr(env, "_mix_scan_patch_idx", None)
    if cache is None:
        cache = {}
        env._mix_scan_patch_idx = cache
    if sensor_cfg.name not in cache:
        pattern = sensor.cfg.pattern_cfg
        res = float(pattern.resolution)
        size = pattern.size
        nx = int(round(size[0] / res)) + 1
        ny = int(round(size[1] / res)) + 1
        off = sensor.cfg.offset.pos
        ic = min(max(int(round((-float(off[0]) + size[0] / 2.0) / res)), 1), nx - 2)
        jc = min(max(int(round((-float(off[1]) + size[1] / 2.0) / res)), 1), ny - 2)
        idxs = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                i, j = ic + di, jc + dj
                idxs.append(i * ny + j if getattr(pattern, "ordering", "xy") == "yx" else j * nx + i)
        cache[sensor_cfg.name] = idxs
    idxs = cache[sensor_cfg.name]
    hit_z = sensor.data.ray_hits_w.torch[..., 2]
    patch = hit_z[:, idxs]
    valid_p = torch.isfinite(patch)
    # Use top-4 mean (robust upper-surface estimate) so gaps between stepping stones
    # do not drag the reference base height down into the pit.
    safe_p = torch.where(valid_p, patch, torch.full_like(patch, -1e3))
    top4, _ = torch.topk(safe_p, k=min(4, safe_p.shape[-1]), dim=-1)
    top_valid = top4 > -500.0
    cnt_p = top_valid.sum(dim=-1)
    mean_p = torch.where(top_valid, top4, torch.zeros_like(top4)).sum(dim=-1) / cnt_p.clamp_min(1).to(top4.dtype)
    valid = torch.isfinite(hit_z)
    safe = torch.where(valid, hit_z, torch.zeros_like(hit_z))
    mean_all = safe.sum(dim=-1) / valid.sum(dim=-1).clamp_min(1).to(safe.dtype)
    return torch.where(cnt_p > 0, mean_p, mean_all)


def ground_height_at_feet(
    env,
    sensor_cfg: SceneEntityCfg,
    foot_pos_w: torch.Tensor,
) -> torch.Tensor:
    """Sample terrain height directly under each foot ``(N, 4)`` via nearest height-scanner ray."""
    sensor = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w.torch  # (N, 187, 3)
    # Squared XY distance from each foot (N, 4, 1, 2) to each ray hit (N, 1, 187, 2)
    diff_xy = foot_pos_w[:, :, None, :2] - hits[:, None, :, :2]
    dist2 = torch.sum(diff_xy * diff_xy, dim=-1)  # (N, 4, 187)
    invalid = ~torch.isfinite(hits[:, None, :, 2])
    dist2 = dist2.masked_fill(invalid, 1e6)
    nearest = torch.argmin(dist2, dim=-1)  # (N, 4)
    hit_z = torch.nan_to_num(hits[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    return torch.gather(hit_z, dim=1, index=nearest)


def _soft_stone_env_mask(env) -> torch.Tensor | None:
    """Return boolean mask (N,) of envs on stepping-stone tiles when MIX_SOFT_PIT=1."""
    if os.environ.get("MIX_SOFT_PIT", "0") != "1":
        return None
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None or not hasattr(terrain, "terrain_types"):
        return None
    tcfg = getattr(terrain.cfg, "terrain_generator", None)
    if tcfg is None or "stepping_stones" not in tcfg.sub_terrains:
        return None
    prop = float(tcfg.sub_terrains["stepping_stones"].proportion)
    total_prop = sum(float(v.proportion) for v in tcfg.sub_terrains.values())
    n_stone_cols = int(round(int(tcfg.num_cols) * (prop / max(total_prop, 1e-6))))
    return terrain.terrain_types < n_stone_cols


def _compute_scan_pair(
    env,
    sensor_cfg: SceneEntityCfg,
    h0: float = SCAN_H0,
    clip: float = SCAN_CLIP,
    dropout_prob: float = 0.02,
    enable_occlusion: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(masked_diff_m, mask, clean_diff_m)`` cached per simulation step."""
    step_id = int(getattr(env, "common_step_counter", -1))
    cache = getattr(env, "_mix_scan_cache", None)
    if cache is not None and cache["step"] == step_id and cache["sensor"] == sensor_cfg.name:
        return cache["masked_diff"], cache["mask"], cache["clean_diff"]

    sensor = env.scene.sensors[sensor_cfg.name]
    base_z, hit_z = _scan_geometry(env, sensor)
    valid = torch.isfinite(hit_z)
    safe_hit = torch.where(valid, hit_z, base_z.unsqueeze(-1) - h0)

    # BeamDojo Stage 1 (Soft Terrain): physically shallow -0.05m groove so robot cannot fall
    # and die, while virtually deepening groove rays to -0.60m so scan matches Stage 2 / MuJoCo.
    soft_mask = _soft_stone_env_mask(env)
    if soft_mask is not None:
        support_z = ground_height_under_base(env, sensor_cfg).unsqueeze(-1)
        is_groove = soft_mask.unsqueeze(-1) & valid & (safe_hit < (support_z - 0.03))
        safe_hit = torch.where(is_groove, support_z - 0.60, safe_hit)

    clean_diff = torch.clamp(base_z.unsqueeze(-1) - safe_hit - h0, -clip, clip)
    mask = valid.to(clean_diff.dtype)

    if enable_occlusion and os.environ.get("PARKOUR_OCCLUSION", "1") != "0":
        m = mask.reshape(-1, SCAN_NX, SCAN_NY)
        if dropout_prob > 0.0 and not os.environ.get("PARKOUR_EVAL_CLEAN"):
            keep = (torch.rand_like(m) >= float(dropout_prob)).to(m.dtype)
            m = m * keep
        mask = m.reshape_as(mask)

    masked_diff = clean_diff * mask
    env._mix_scan_cache = {
        "step": step_id,
        "sensor": sensor_cfg.name,
        "masked_diff": masked_diff,
        "mask": mask,
        "clean_diff": clean_diff,
    }
    return masked_diff, mask, clean_diff


def scan_height_diff(env, sensor_cfg: SceneEntityCfg, h0: float = SCAN_H0, clip: float = SCAN_CLIP) -> torch.Tensor:
    masked_diff, _, _ = _compute_scan_pair(env, sensor_cfg, h0=h0, clip=clip)
    return masked_diff


def scan_observability_mask(env, sensor_cfg: SceneEntityCfg, h0: float = SCAN_H0, clip: float = SCAN_CLIP) -> torch.Tensor:
    _, mask, _ = _compute_scan_pair(env, sensor_cfg, h0=h0, clip=clip)
    return mask


def clean_scan_scaled(env, sensor_cfg: SceneEntityCfg, h0: float = SCAN_H0, clip: float = SCAN_CLIP) -> torch.Tensor:
    _, _, clean_diff = _compute_scan_pair(env, sensor_cfg, h0=h0, clip=clip)
    return clean_diff * SCAN_SCALE


# --------------------------------------------------------------------------------------
# 50 Hz proprioceptive history ring buffer (6 frames: prev 5 + current)
# --------------------------------------------------------------------------------------
def _current_proprio_scaled(env, add_noise: bool = True) -> torch.Tensor:
    """Assemble the 45-dim scaled proprioception frame ``o_t`` matching PolicyCfg."""
    asset = env.scene["robot"]
    ang_vel = asset.data.root_ang_vel_b.torch
    gravity = asset.data.projected_gravity_b.torch
    cmd = env.command_manager.get_command("base_velocity")[:, :3]
    q_rel = asset.data.joint_pos.torch - asset.data.default_joint_pos.torch
    qd = asset.data.joint_vel.torch
    last_a = env.action_manager.action

    if add_noise and not os.environ.get("PARKOUR_EVAL_CLEAN"):
        ang_vel = ang_vel + torch.empty_like(ang_vel).uniform_(-0.2, 0.2)
        gravity = torch.clamp(gravity + torch.empty_like(gravity).uniform_(-0.05, 0.05), -1.0, 1.0)
        q_rel = q_rel + torch.empty_like(q_rel).uniform_(-0.01, 0.01)
        qd = qd + torch.empty_like(qd).uniform_(-1.5, 1.5)

    return torch.cat(
        (
            ang_vel * 0.25,
            gravity,
            cmd,
            q_rel,
            qd * 0.05,
            last_a,
        ),
        dim=-1,
    )


def _get_hist_buf(env) -> dict:
    """Return per-env proprio history buffer of shape ``(N, HISTORY_LEN + 1, 45)``."""
    buf = getattr(env, "_mix_proprio_hist", None)
    if buf is None or buf["frames"].shape[0] != env.num_envs:
        frames = torch.zeros(env.num_envs, HISTORY_LEN + 1, PROPRIO_DIM, device=env.device)
        buf = {"frames": frames, "step": -999, "seen_ep": None}
        env._mix_proprio_hist = buf
    return buf


def _update_hist_if_needed(env) -> torch.Tensor:
    buf = _get_hist_buf(env)
    step_id = int(getattr(env, "common_step_counter", -1))
    if buf["step"] == step_id:
        return buf["frames"]

    frames = buf["frames"]
    curr = _current_proprio_scaled(env, add_noise=True)
    ep = env.episode_length_buf
    if buf["seen_ep"] is None:
        frames[:] = curr.unsqueeze(1)
    else:
        reset_mask = ep <= 0
        # Shift left by 1 and write current frame at the end
        frames = torch.roll(frames, shifts=-1, dims=1)
        frames[:, -1, :] = curr
        if bool(reset_mask.any()):
            frames[reset_mask] = curr[reset_mask].unsqueeze(1)
        buf["frames"] = frames
    buf["seen_ep"] = ep.clone()
    buf["step"] = step_id
    return buf["frames"]


def proprio_past(env) -> torch.Tensor:
    """Return past 4 scaled proprio frames ``[o_{t-4}, o_{t-3}, o_{t-2}, o_{t-1}]`` -> (N, 180)."""
    frames = _update_hist_if_needed(env)
    # frames[:, -1] is o_t, frames[:, -5:-1] are o_{t-4}..o_{t-1}
    return frames[:, -1 - PAST_FRAMES : -1, :].reshape(env.num_envs, PAST_FRAMES * PROPRIO_DIM)


def aux_prev_hist(env) -> torch.Tensor:
    """Previous 5 frames ``[o_{t-5}, ..., o_{t-1}]`` -> (N, 225) for 1-step-ahead recon."""
    frames = _update_hist_if_needed(env)
    return frames[:, 0:HISTORY_LEN, :].reshape(env.num_envs, HISTORY_LEN * PROPRIO_DIM)


def aux_curr_hist(env) -> torch.Tensor:
    """Current 5 frames ``[o_{t-4}, ..., o_t]`` -> (N, 225) for explicit velocity estimation."""
    frames = _update_hist_if_needed(env)
    return frames[:, 1 : HISTORY_LEN + 1, :].reshape(env.num_envs, HISTORY_LEN * PROPRIO_DIM)


def aux_target_proprio(env) -> torch.Tensor:
    """Clean current proprioception ``o_t`` -> (N, 45) as 1-step-ahead reconstruction target."""
    return _current_proprio_scaled(env, add_noise=False)


def true_lin_vel_scaled(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """True body-frame linear velocity * 2.0 -> (N, 3)."""
    return env.scene[asset_cfg.name].data.root_lin_vel_b.torch * 2.0


# --------------------------------------------------------------------------------------
# Privileged critic observations
# --------------------------------------------------------------------------------------
def _mix_priv(env) -> dict[str, torch.Tensor]:
    store = getattr(env, "_mix_priv_store", None)
    if store is None or store["motor_strength"].shape[0] != env.num_envs:
        store = {
            "motor_strength": torch.ones(env.num_envs, 1, device=env.device),
            "push": torch.zeros(env.num_envs, 2, device=env.device),
        }
        env._mix_priv_store = store
    return store


def foot_contact_forces_norm(
    env, sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_calf")
) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    ids = sensor_cfg.body_ids
    forces = sensor.data.net_forces_w.torch[:, ids, :]
    return torch.linalg.norm(forces, dim=-1).clamp(0.0, 300.0) / 150.0


def privileged_scalars(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base"),
) -> torch.Tensor:
    """6-dim privileged dynamics vector: [mass_ratio(1), com(3), motor_strength(1), push_norm(1)]."""
    asset = env.scene[asset_cfg.name]
    priv = _mix_priv(env)
    mass = asset.data.default_mass.torch[:, 0:1].to(env.device) / 6.921
    com = torch.zeros(env.num_envs, 3, device=env.device)
    if hasattr(asset.data, "default_com"):
        com = asset.data.default_com.torch[:, 0, :3].to(env.device)
    push_norm = torch.linalg.norm(priv["push"], dim=-1, keepdim=True)
    return torch.cat((mass, com, priv["motor_strength"], push_norm), dim=-1)
