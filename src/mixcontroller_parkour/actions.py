"""Action terms for the Go2 parkour task package.

Design §4.5 fixes the action semantics: ``q_des = q_home + a`` (no scaling), the policy samples
``a`` unclipped, and only the *environment* clips the target (``0.9 * q_range``). Design §9 adds
an actuation delay of 0-3 control steps, which is where :class:`ParkourJointPositionAction` comes
in: it buffers the raw action per environment and executes an older sample.

Why here and not inside the actuator
------------------------------------
Isaac Lab's ``DelayedPDActuator`` delays in *physics* steps and is a different actuator model.
The design wants a DC motor (``stiffness=20``, ``damping=1.0``, torque-speed saturation) *and* a
0-3 control-step command delay. Buffering the command in the action term keeps the DC motor intact
and puts the delay exactly where the deployment stack has it (the ``/lowcmd`` queue).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass


@configclass
class ParkourJointPositionActionCfg(JointPositionActionCfg):
    """Joint-position action with a per-environment command delay."""

    class_type: type | str = "{DIR}.actions:ParkourJointPositionAction"

    max_delay_steps: int = 0
    """Maximum command delay in control steps. Each environment draws an integer in
    ``[0, max_delay_steps]`` at reset and keeps it for the episode (design §9: 0-3 control steps)."""

    clamp_to_soft_limits: bool = True
    """Clip the position target to the articulation's soft joint limits (``0.9 * q_range``,
    design §4.5 "环境侧裁剪"). Only the state transition is affected; PPO keeps the raw action."""


class ParkourJointPositionAction(JointPositionAction):
    """``JointPositionAction`` + per-environment raw-action delay + soft-limit clamping."""

    cfg: ParkourJointPositionActionCfg

    def __init__(self, cfg: ParkourJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._max_delay = int(cfg.max_delay_steps)
        # ring buffer of raw actions, oldest first; the last column is the newest sample
        self._action_history = torch.zeros(self.num_envs, self._max_delay + 1, self.action_dim, device=self.device)
        self._delays = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env_ids = torch.arange(self.num_envs, device=self.device)
        self._soft_limits = self._read_soft_limits() if cfg.clamp_to_soft_limits else None

    def _read_soft_limits(self) -> torch.Tensor | None:
        limits = self._asset.data.soft_joint_pos_limits.torch
        if isinstance(self._joint_ids, slice):
            return limits
        return limits[:, self._joint_ids]

    def process_actions(self, actions: torch.Tensor):
        # store the raw (unclipped) actions; the ``last_action`` observation reads this buffer
        self._raw_actions[:] = actions
        if self._max_delay == 0:
            executed = self._raw_actions
        else:
            self._action_history = torch.cat((self._action_history[:, 1:], actions.unsqueeze(1)), dim=1)
            # delay d in [0, max_delay]: index (max_delay - d), so d = 0 is the newest sample
            executed = self._action_history[self._env_ids, self._max_delay - self._delays]
        # affine transformation, same arithmetic as ``JointAction.process_actions``
        self._processed_actions[:] = executed * self._scale
        self._processed_actions.add_(self._offset)
        if self._soft_limits is not None:
            self._processed_actions.clamp_(min=self._soft_limits[..., 0], max=self._soft_limits[..., 1])
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        if self._max_delay > 0:
            n = self.num_envs if isinstance(env_ids, slice) else int(len(env_ids))
            self._delays[env_ids] = torch.randint(0, self._max_delay + 1, (n,), device=self.device)
            self._action_history[env_ids] = 0.0
        if self._soft_limits is None and self.cfg.clamp_to_soft_limits:
            self._soft_limits = self._read_soft_limits()



__all__ = ["ParkourJointPositionAction", "ParkourJointPositionActionCfg"]
