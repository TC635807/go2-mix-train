"""Environment configurations for Unitree Go2 complex-terrain locomotion.

Tasks registered:
- ``Isaac-Velocity-Mix-Rough-UnitreeGo2``: 10-level curriculum over stairs up/down, discrete boxes,
  slopes, random rough/rubble, and flat reference.
- ``Isaac-Velocity-Mix-Flat-UnitreeGo2``: flat + gentle 0-8 deg slope (for fast sanity checks).

Physics alignment:
- Uses ``assets/go2_mjcf/go2/go2_robot_mirrored.usda`` (same mass, inertia, joint limits,
  armature=0.01, damping=0.1, frictionloss=0.2, foot mu=0.4 as ``mjx-go2-mujoco2ros2``).
- ``IdealPDActuatorCfg(kp=20, kd=1)`` matching the deployment PD loop.
- ``action_scale=0.25`` (``q_des = q_home + 0.25 * a``) with 0-2 step command delay and 0.9 soft-limit clamp.
- Foot spheres live on ``.*_calf`` bodies in the MJCF-derived asset; all contact sensors use ``.*_calf``.
"""

from __future__ import annotations

import math
import os
import torch

from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.managers import (
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import (
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfSteppingStonesTerrainCfg,
    MeshGapTerrainCfg,
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPlaneTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    MeshRandomGridTerrainCfg,
    SubTerrainBaseCfg,
    TerrainGeneratorCfg,
)
from isaaclab.terrains.height_field.utils import height_field_to_mesh
import numpy as np
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG
from isaaclab_tasks.core.velocity import mdp as velocity_mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from . import events as mix_events
from . import observations as mix_obs
from . import rewards as mix_rewards
from . import terminations as mix_terminations
from .actions import ParkourJointPositionActionCfg
from .layout import (
    ACTION_SCALE,
    CRITIC_DIM,
    MAX_DELAY_STEPS,
    PD_KD,
    PD_KP,
    POLICY_DIM,
    SCAN_ALIGNMENT,
    SCAN_CLIP,
    SCAN_H0,
    SCAN_MAX_DISTANCE,
    SCAN_OFFSET,
    SCAN_RES,
    SCAN_SCALE,
    SCAN_SIZE,
    check_layout,
    describe_layout,
)

TRUNK_BODY: str = "base"


@configclass
class MixObservationsCfg:
    """Asymmetric observations: ``policy`` (599), ``critic`` (245), ``aux`` (1059)."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=velocity_mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=velocity_mdp.projected_gravity,
            scale=1.0,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-1.0, 1.0),
        )
        velocity_command = ObsTerm(
            func=velocity_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            scale=1.0,
        )
        joint_pos = ObsTerm(func=velocity_mdp.joint_pos_rel, scale=1.0, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=velocity_mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=velocity_mdp.last_action, scale=1.0)
        scan_height = ObsTerm(
            func=mix_obs.scan_height_diff,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "h0": SCAN_H0, "clip": SCAN_CLIP},
            noise=Unoise(n_min=-0.015, n_max=0.015),
            clip=(-SCAN_CLIP, SCAN_CLIP),
            scale=SCAN_SCALE,
        )
        scan_mask = ObsTerm(
            func=mix_obs.scan_observability_mask,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "h0": SCAN_H0, "clip": SCAN_CLIP},
            scale=1.0,
            clip=(0.0, 1.0),
        )
        proprio_past = ObsTerm(func=mix_obs.proprio_past, scale=1.0)

        def __post_init__(self):
            self.enable_corruption = not bool(os.environ.get("PARKOUR_EVAL_CLEAN"))
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Clean privileged observation for low-variance value estimation (245 dims)."""

        base_ang_vel = ObsTerm(func=velocity_mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=velocity_mdp.projected_gravity, scale=1.0)
        velocity_command = ObsTerm(
            func=velocity_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            scale=1.0,
        )
        joint_pos = ObsTerm(func=velocity_mdp.joint_pos_rel, scale=1.0)
        joint_vel = ObsTerm(func=velocity_mdp.joint_vel_rel, scale=0.05)
        actions = ObsTerm(func=velocity_mdp.last_action, scale=1.0)
        v_true = ObsTerm(func=mix_obs.true_lin_vel_scaled)
        clean_scan = ObsTerm(
            func=mix_obs.clean_scan_scaled,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "h0": SCAN_H0, "clip": SCAN_CLIP},
        )
        foot_contacts = ObsTerm(
            func=mix_obs.foot_contact_forces_norm,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf")},
        )
        priv_scalars = ObsTerm(
            func=mix_obs.privileged_scalars,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=TRUNK_BODY)},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class AuxCfg(ObsGroup):
        """Training-only supervision targets for CENet and Scan Inpainting."""

        prev_hist = ObsTerm(func=mix_obs.aux_prev_hist)
        curr_hist = ObsTerm(func=mix_obs.aux_curr_hist)
        target_prop = ObsTerm(func=mix_obs.aux_target_proprio)
        v_true = ObsTerm(func=mix_obs.true_lin_vel_scaled)
        scan_h = ObsTerm(
            func=mix_obs.scan_height_diff,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "h0": SCAN_H0, "clip": SCAN_CLIP},
            noise=Unoise(n_min=-0.015, n_max=0.015),
            clip=(-SCAN_CLIP, SCAN_CLIP),
            scale=SCAN_SCALE,
        )
        scan_m = ObsTerm(
            func=mix_obs.scan_observability_mask,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "h0": SCAN_H0, "clip": SCAN_CLIP},
        )
        clean_scan = ObsTerm(
            func=mix_obs.clean_scan_scaled,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "h0": SCAN_H0, "clip": SCAN_CLIP},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    aux: AuxCfg = AuxCfg()


@configclass
class MixRewardsCfg:
    """Clean, standard general-terrain locomotion reward suite (no stepping-stone hacks)."""

    # -- Positive task rewards (balanced v2_2/v2_3 standard ratios)
    track_lin_vel_xy = RewTerm(
        func=mix_rewards.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": float(os.environ.get("MIX_VEL_STD", "0.25"))},
    )
    track_ang_vel_z = RewTerm(
        func=mix_rewards.track_ang_vel_z_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": float(os.environ.get("MIX_VEL_STD", "0.25"))},
    )
    feet_air_time = RewTerm(
        func=mix_rewards.feet_air_time,
        weight=0.6,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"),
            "command_name": "base_velocity",
            "threshold": 0.20,
        },
    )
    feet_clearance = RewTerm(
        func=mix_rewards.feet_clearance,
        weight=-4.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "command_name": "base_velocity",
            "target_height": 0.09,
        },
    )
    # -- Stability & posture (standard compliant weights)
    lin_vel_z = RewTerm(func=mix_rewards.lin_vel_z_l2, weight=-0.5)
    ang_vel_xy = RewTerm(func=mix_rewards.ang_vel_xy_l2, weight=-0.05)
    flat_orientation = RewTerm(func=mix_rewards.flat_orientation_l2, weight=-0.5)
    base_height = RewTerm(
        func=mix_rewards.base_height_l2,
        weight=-2.0,
        params={"target_height": 0.30, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    # -- Smoothness & energy (standard v2_2/v2_3 damping so stride stays natural and agile)
    dof_acc = RewTerm(func=mix_rewards.dof_acc_l2, weight=-2.5e-7)
    dof_torques = RewTerm(func=mix_rewards.dof_torques_l2, weight=-2.0e-4)
    dof_power = RewTerm(func=mix_rewards.dof_power_l1, weight=-2.0e-5)
    action_rate = RewTerm(func=mix_rewards.action_rate_l2, weight=-0.008)
    action_smoothness = RewTerm(func=mix_rewards.action_smoothness_l2, weight=-0.004)
    hip_deviation = RewTerm(
        func=mix_rewards.joint_deviation_l1,
        weight=-0.08,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])},
    )
    stand_still = RewTerm(
        func=mix_rewards.stand_still_joint_deviation,
        weight=-0.25,
        params={"command_name": "base_velocity"},
    )
    # -- Minimal anti-elbow-walking floor guard (< 7.5 cm only; 0 during normal gait)
    knee_height = RewTerm(
        func=mix_rewards.knee_height_penalty,
        weight=-2.0,
        params={
            "min_height": 0.075,
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "calf_cfg": SceneEntityCfg("robot", body_names=".*_calf"),
        },
    )
    feet_slide = RewTerm(
        func=mix_rewards.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    feet_stumble = RewTerm(
        func=mix_rewards.feet_stumble,
        weight=-1.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf")},
    )
    undesired_contacts = RewTerm(
        func=mix_rewards.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_hip"])},
    )
    dof_pos_limits = RewTerm(func=mix_rewards.dof_pos_limits, weight=-2.0)


@configclass
class MixStonesRewardsCfg(MixRewardsCfg):
    """BeamDojo strict-payoff 30x30 stepping-stone suite (swing-leg free, stall-terminated)."""

    track_lin_vel_xy = RewTerm(
        func=mix_rewards.track_lin_vel_xy_exp,
        weight=4.0,
        params={"command_name": "base_velocity", "std": float(os.environ.get("MIX_VEL_STD", "0.25"))},
    )
    track_ang_vel_z = RewTerm(
        func=mix_rewards.track_ang_vel_z_exp,
        weight=float(os.environ.get("MIX_ANG_VEL_W", "2.2")),
        params={"command_name": "base_velocity", "std": float(os.environ.get("MIX_ANG_VEL_STD", "0.18"))},
    )
    hip_deviation = RewTerm(
        func=mix_rewards.joint_deviation_l1,
        weight=-0.01,  # allow free lateral hip abduction/adduction for staggered 30x30 stones
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])},
    )
    stone_foothold_dense = RewTerm(
        func=mix_rewards.stone_foothold_dense,
        weight=float(os.environ.get("MIX_STONE_DENSE_W", "-1.5")),
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "pit_thresh": 0.032,
            "margin_radius": 0.035,
        },
    )
    feet_in_pit = RewTerm(
        func=mix_rewards.feet_in_pit,
        weight=float(os.environ.get("MIX_PIT_PENALTY", "-5.0")),
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "depth_margin": 0.03,
        },
    )


@configclass
class MixActionsCfg:
    joint_pos = ParkourJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=ACTION_SCALE,
        use_default_offset=True,
        max_delay_steps=MAX_DELAY_STEPS,
        clamp_to_soft_limits=True,
    )


@configclass
class MixCommandsCfg:
    base_velocity = velocity_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.08,
        rel_heading_envs=0.65,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=False,
        ranges=velocity_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.4, 1.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.0, 1.0),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class MixTerminationsCfg:
    time_out = DoneTerm(func=velocity_mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=velocity_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=TRUNK_BODY), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(
        func=mix_terminations.bad_orientation,
        params={"limit_angle": 1.2},
    )
    base_too_low = DoneTerm(
        func=mix_terminations.root_height_below_terrain,
        params={"minimum_height": 0.16, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )


@configclass
class MixEventsCfg:
    foot_friction = EventTerm(
        func=velocity_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_calf"),
            "static_friction_range": (0.2, 1.2),
            "dynamic_friction_range": (0.2, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=velocity_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TRUNK_BODY),
            "mass_distribution_params": (-1.0, 2.0),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    base_com = EventTerm(
        func=velocity_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=TRUNK_BODY),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.02, 0.02)},
        },
    )
    actuator_gains = EventTerm(
        func=velocity_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    motor_strength = EventTerm(
        func=mix_events.randomize_motor_strength,
        mode="startup",
        params={"strength_range": (0.9, 1.1), "asset_cfg": SceneEntityCfg("robot")},
    )
    reset_base = EventTerm(
        func=velocity_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.12, 0.12), "y": (-0.12, 0.12), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.3, 0.3),
                "y": (-0.3, 0.3),
                "z": (-0.2, 0.2),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.3, 0.3),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=velocity_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.8, 1.2), "velocity_range": (0.0, 0.0)},
    )
    push_robot = EventTerm(
        func=mix_events.push_robot,
        mode="interval",
        interval_range_s=(4.0, 7.0),
        params={"velocity_range": {"x": (-0.9, 0.9), "y": (-0.9, 0.9)}, "asset_cfg": SceneEntityCfg("robot")},
    )
    assert_obs_contract = EventTerm(
        func=mix_events.assert_obs_contract,
        mode="startup",
        params={"expected_actor": POLICY_DIM, "expected_critic": CRITIC_DIM},
    )


def terrain_levels_mix(
    env,
    env_ids,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Curriculum that advances once robot traverses 35% of tile size and never demotes standing envs."""
    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    cmd_speed = torch.linalg.norm(command[env_ids, :2], dim=1)
    distance = torch.linalg.norm(
        asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
    )
    move_up = distance > (terrain.cfg.terrain_generator.size[0] * 0.30)
    move_down = (distance < cmd_speed * env.max_episode_length_s * 0.15) & (cmd_speed >= 0.15)
    move_down = move_down & (~move_up)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


@configclass
class MixCurriculumCfg:
    terrain_levels = CurrTerm(func=terrain_levels_mix, params={})


def _complex_terrain_generator() -> TerrainGeneratorCfg:
    """10-level pure general complex-terrain curriculum (stairs, boxes, rough, slopes, flat)."""
    return TerrainGeneratorCfg(
        seed=42,
        curriculum=True,
        size=(8.0, 8.0),
        border_width=10.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        sub_terrains={
            # Inverted pyramid = center pit -> walking outward climbs UP stairs
            "pyramid_stairs_uphill": MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.30,
                step_height_range=(0.04, 0.17),
                step_width=0.30,
                platform_width=2.0,
                border_width=0.5,
                holes=False,
            ),
            # Standard pyramid = center plateau -> walking outward descends DOWN stairs
            "pyramid_stairs_downhill": MeshPyramidStairsTerrainCfg(
                proportion=0.20,
                step_height_range=(0.04, 0.17),
                step_width=0.30,
                platform_width=2.0,
                border_width=0.5,
                holes=False,
            ),
            "boxes": MeshRandomGridTerrainCfg(
                proportion=0.20,
                grid_width=0.45,
                grid_height_range=(0.03, 0.14),
                platform_width=2.0,
            ),
            "random_rough": HfRandomUniformTerrainCfg(
                proportion=0.15,
                noise_range=(0.01, 0.08),
                noise_step=0.01,
                border_width=0.25,
            ),
            "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
                proportion=0.05,
                slope_range=(0.0, 0.35),
                platform_width=2.0,
                border_width=0.25,
            ),
            "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
                proportion=0.05,
                slope_range=(0.0, 0.35),
                platform_width=2.0,
                border_width=0.25,
                inverted=True,
            ),
            "flat": MeshPlaneTerrainCfg(proportion=0.05),
        },
    )


@height_field_to_mesh
def _staggered_stones_hf(difficulty: float, cfg: "HfStaggeredStonesTerrainCfg") -> np.ndarray:
    """True 2D staggered 30x30cm pillar grid matching MuJoCo ``stepping_stones_hard``."""
    w_px = int(round(cfg.size[0] / cfg.horizontal_scale))
    l_px = int(round(cfg.size[1] / cfg.horizontal_scale))
    stone_m = cfg.stone_width_range[1] - difficulty * (cfg.stone_width_range[1] - cfg.stone_width_range[0])
    gap_x_m = cfg.gap_x_range[0] + difficulty * (cfg.gap_x_range[1] - cfg.gap_x_range[0])
    gap_y_m = cfg.gap_y_range[0] + difficulty * (cfg.gap_y_range[1] - cfg.gap_y_range[0])

    s_px = max(2, int(round(stone_m / cfg.horizontal_scale)))
    gx_px = max(1, int(round(gap_x_m / cfg.horizontal_scale)))
    gy_px = max(1, int(round(gap_y_m / cfg.horizontal_scale)))
    pitch_x = s_px + gx_px
    pitch_y = s_px + gy_px

    h_max = max(1, int(round(cfg.stone_height_max / cfg.vertical_scale)))
    pit_h = int(round(cfg.holes_depth / cfg.vertical_scale))
    hf = np.full((w_px, l_px), pit_h, dtype=np.int16)

    row_idx = 0
    x = 0
    while x < w_px:
        x_end = min(w_px, x + s_px)
        y_off = (pitch_y // 2) if (row_idx % 2 == 1) else 0
        y = -y_off
        while y < l_px:
            y0 = max(0, y)
            y1 = min(l_px, y + s_px)
            if y1 > y0:
                hf[x:x_end, y0:y1] = int(np.random.randint(-h_max, h_max + 1))
            y += pitch_y
        x += pitch_x
        row_idx += 1

    plat_px = int(round(cfg.platform_width / cfg.horizontal_scale))
    cx0 = (w_px - plat_px) // 2
    cy0 = (l_px - plat_px) // 2
    hf[cx0 : cx0 + plat_px, cy0 : cy0 + plat_px] = 0
    origin = np.array([cfg.size[0] * 0.5, cfg.size[1] * 0.5, 0.0], dtype=np.float64)
    return hf, origin


@configclass
class HfStaggeredStonesTerrainCfg(SubTerrainBaseCfg):
    """Configuration for 2D staggered 30x30cm stepping-stone pillars."""

    function = _staggered_stones_hf
    horizontal_scale: float = 0.04
    vertical_scale: float = 0.005
    slope_threshold: float = 0.75
    border_width: float = 0.25
    stone_width_range: tuple[float, float] = (0.28, 0.34)
    gap_x_range: tuple[float, float] = (0.06, 0.16)
    gap_y_range: tuple[float, float] = (0.10, 0.14)
    stone_height_max: float = 0.03
    holes_depth: float = -0.60
    platform_width: float = 0.65


def _stones_terrain_generator() -> TerrainGeneratorCfg:
    """10-level dedicated 30x30 stepping-stones curriculum (50% staggered 2D + 40% random + 10% flat)."""
    soft_pit = os.environ.get("MIX_SOFT_PIT", "0") == "1"
    pit_depth = -0.05 if soft_pit else float(os.environ.get("MIX_PIT_DEPTH", "-0.60"))
    return TerrainGeneratorCfg(
        seed=43,
        curriculum=True,
        size=(8.0, 8.0),
        border_width=10.0,
        num_rows=10,
        num_cols=10,
        horizontal_scale=0.04,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        sub_terrains={
            # 50% exact 2D staggered 30x30cm pillars matching MuJoCo stepping_stones_hard
            "staggered_stones": HfStaggeredStonesTerrainCfg(
                proportion=0.50,
                stone_width_range=(0.28, 0.34),
                gap_x_range=(0.06, 0.16),
                gap_y_range=(0.10, 0.14),
                stone_height_max=0.03,
                holes_depth=pit_depth,
                platform_width=0.65,
                border_width=0.25,
            ),
            # 40% random-offset stepping stones for multi-directional generalization
            "stepping_stones": HfSteppingStonesTerrainCfg(
                proportion=0.40,
                stone_height_max=0.04,
                stone_width_range=(0.28, 0.36),
                stone_distance_range=(0.06, 0.16),
                holes_depth=pit_depth,
                platform_width=0.65,
                border_width=0.25,
            ),
            "flat": MeshPlaneTerrainCfg(proportion=0.10),
        },
    )


@configclass
class MixGo2RoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Main complex-terrain locomotion task for Unitree Go2."""

    observations: MixObservationsCfg = MixObservationsCfg()
    actions: MixActionsCfg = MixActionsCfg()
    commands: MixCommandsCfg = MixCommandsCfg()
    rewards: MixRewardsCfg = MixRewardsCfg()
    terminations: MixTerminationsCfg = MixTerminationsCfg()
    events: MixEventsCfg = MixEventsCfg()
    curriculum: MixCurriculumCfg = MixCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        check_layout()
        print(describe_layout())

        # Physics & timing: 5 ms physics, 50 Hz control (matches MuJoCo deployment control_dt=0.02)
        self.sim.dt = 0.005
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.use_newton_actuators = True
        _newton_steel = getattr(self.sim.physics, "newton_steel", None)
        if _newton_steel is not None:
            _newton_steel.solver_cfg.joint_limit_activation_gap = 0.4

        self.scene.num_envs = 1024

        # Official MJCF-derived Go2 asset (exact mass, inertia, armature, friction, foot spheres)
        robot_cfg = replace(UNITREE_GO2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        official_usd = os.environ.get("PARKOUR_ROBOT_USD") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "assets",
            "go2_mjcf",
            "go2",
            "go2_robot.usda",
        )
        if not os.path.isfile(official_usd):
            raise FileNotFoundError(f"Missing aligned Go2 asset: {official_usd}")
        robot_cfg.spawn = replace(robot_cfg.spawn, usd_path=official_usd)
        robot_cfg.actuators = {
            "base_legs": IdealPDActuatorCfg(
                joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
                actuator_effort_limit={
                    ".*_hip_joint": 23.7,
                    ".*_thigh_joint": 23.7,
                    ".*_calf_joint": 45.43,
                },
                actuator_velocity_limit={
                    ".*_hip_joint": 30.1,
                    ".*_thigh_joint": 30.1,
                    ".*_calf_joint": 15.70,
                },
                stiffness=PD_KP,
                damping=PD_KD,
                armature=None,
                friction=None,
                viscous_friction=None,
            ),
        }
        self.scene.robot = robot_cfg
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"

        # Height scanner: 17x11 @ 0.1 m, ordering="yx", offset=(0.4, 0, 0)
        self.scene.height_scanner.prim_path = f"{{ENV_REGEX_NS}}/Robot/{TRUNK_BODY}"
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(
            resolution=SCAN_RES, size=SCAN_SIZE, ordering="yx"
        )
        self.scene.height_scanner.offset = RayCasterCfg.OffsetCfg(pos=SCAN_OFFSET)
        self.scene.height_scanner.ray_alignment = SCAN_ALIGNMENT
        self.scene.height_scanner.max_distance = SCAN_MAX_DISTANCE
        self.scene.height_scanner.global_world_only = True
        self.scene.height_scanner.debug_vis = False
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # Complex terrain curriculum (MIX_INIT_LEVEL=2 for cold start, 5 for deep-pit stage)
        self.scene.terrain.debug_vis = False
        self.scene.terrain.max_init_terrain_level = int(os.environ.get("MIX_INIT_LEVEL", "2"))
        self.scene.terrain.terrain_generator = _complex_terrain_generator()
        self.curriculum.terrain_levels = CurrTerm(func=terrain_levels_mix, params={})

        if os.environ.get("PARKOUR_EVAL_CLEAN"):
            self.events.foot_friction = None
            self.events.add_base_mass = None
            self.events.base_com = None
            self.events.actuator_gains = None
            self.events.motor_strength = None
            self.events.push_robot = None
            self.actions.joint_pos.max_delay_steps = 0


@configclass
class MixStonesTerminationsCfg(MixTerminationsCfg):
    """Terminates cliff-edge braking / stalling so PPO must cross the 30x30 stones."""

    stalled = DoneTerm(
        func=mix_terminations.stalled_on_terrain,
        params={"command_name": "base_velocity", "min_speed": 0.16, "grace_steps": 100},
    )


@configclass
class MixGo2StonesEnvCfg(MixGo2RoughEnvCfg):
    """Dedicated stepping-stones expert task (BeamDojo Soft->Hard, isolated from general rough)."""

    rewards: MixStonesRewardsCfg = MixStonesRewardsCfg()
    terminations: MixStonesTerminationsCfg = MixStonesTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = int(os.environ.get("MIX_INIT_LEVEL", "5"))
        self.scene.terrain.terrain_generator = _stones_terrain_generator()
        # Stepping-stone specific commands: forward-focused + symmetric direct wz tracking
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.35, 0.85)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.4, 0.4)
        # Gentle disturbance only (violent 0.9 m/s pushes over -0.60m pits cause curriculum collapse)
        if self.events.push_robot is not None:
            self.events.push_robot.params["velocity_range"] = {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}
        # Allow slightly wider stride clearance over 16cm gaps
        self.rewards.feet_clearance.params["target_height"] = 0.11


@configclass
class MixGo2FlatEnvCfg(MixGo2RoughEnvCfg):
    """Flat + gentle 0-8 deg slope environment for rapid sanity checks."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=42,
            curriculum=False,
            size=(8.0, 8.0),
            border_width=5.0,
            num_rows=4,
            num_cols=8,
            sub_terrains={
                "flat": MeshPlaneTerrainCfg(proportion=0.5),
                "slope": HfPyramidSlopedTerrainCfg(
                    proportion=0.5,
                    slope_range=(0.0, math.tan(math.radians(8.0))),
                    platform_width=2.0,
                    border_width=0.25,
                ),
            },
        )
        self.curriculum.terrain_levels = None
