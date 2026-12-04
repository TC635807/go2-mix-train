"""Networks for Go2 complex-terrain locomotion.

Combines proven mechanisms from mainstream quadruped locomotion papers:
- **DreamWaQ (arXiv:2301.10602)**: 50 Hz Context Estimator Network (CENet) over a 5-frame
  proprioceptive history -> explicit body velocity estimate ``v_hat(3)`` + implicit beta-VAE
  latent ``z(16)`` trained with 1-step-ahead proprioception reconstruction ``o_{t+1}``.
- **PIE (arXiv:2408.13740) / START (arXiv:2512.13153)**: Dual-channel 17x11 height-scan CNN
  (height + observability mask) with a clean-scan inpainting auxiliary head so the encoder
  learns to reconstruct occluded/noisy terrain cells.
- **Single-stage Asymmetric Actor-Critic**: Actor runs entirely on deployable observations;
  Critic receives clean privileged state (true velocity, unoccluded scan, contacts, dynamics).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_class

from .layout import (
    AUX_DIM,
    HISTORY_LEN,
    N_LATENT_Z,
    PAST_DIM,
    POLICY_DIM,
    PROPRIO_DIM,
    SCAN_N,
    SCAN_NX,
    SCAN_NY,
    SCAN_OFFSET,
    SCAN_SIZE,
)

# Go2 analytic FK constants in Isaac leg order (FL, FR, RL, RR)
_Q_HOME_ISAAC = (0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5)
_HIP_OFF_X = (0.1934, 0.1934, -0.1934, -0.1934)
_HIP_OFF_Y = (0.0465, -0.0465, 0.0465, -0.0465)
_HIP_LINK_Y = (0.0955, -0.0955, 0.0955, -0.0955)
_FOOT_PATCH_DX = (-0.05, 0.00, 0.05, 0.10, 0.15)
_FOOT_PATCH_DY = (-0.10, -0.05, 0.00, 0.05, 0.10)
FOOT_PATCH_N: int = 25
FOOT_FEAT_DIM: int = 24  # per leg -> 96 total across 4 legs

# Auxiliary loss weights (well-conditioned since all inputs are O(1))
AUX_W_VEL: float = 1.0
AUX_W_KL: float = 0.05     # beta-VAE KL weight
AUX_W_RECON: float = 0.5   # 1-step-ahead proprioception reconstruction MSE
AUX_W_INPAINT: float = 0.5 # clean height-scan inpainting L1


class CENet(nn.Module):
    """50 Hz Context Estimator Network (DreamWaQ-style MLP beta-VAE)."""

    def __init__(self, in_dim: int = HISTORY_LEN * PROPRIO_DIM, z_dim: int = N_LATENT_Z):
        super().__init__()
        self.in_dim = int(in_dim)
        self.z_dim = int(z_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.in_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
        )
        self.v_head = nn.Linear(128, 3)
        self.mu_head = nn.Linear(128, self.z_dim)
        self.logvar_head = nn.Linear(128, self.z_dim)
        # Training-only decoder: reconstructs next-step proprioception from z (and v_hat)
        self.decoder = nn.Sequential(
            nn.Linear(self.z_dim + 3, 128),
            nn.ELU(),
            nn.Linear(128, PROPRIO_DIM),
        )

    def encode(self, hist_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(hist_flat)
        v_hat = self.v_head(h)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(-6.0, 2.0)
        return v_hat, mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor, v_hat: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat((z, v_hat), dim=-1))


class ScanEncoder(nn.Module):
    """Fast 2D CNN for dual-channel 25x17 scan [height, mask] -> feat_dim (global terrain context)."""

    def __init__(self, scan_nx: int = SCAN_NX, scan_ny: int = SCAN_NY, feat_dim: int = 64):
        super().__init__()
        self.scan_nx = int(scan_nx)
        self.scan_ny = int(scan_ny)
        self.feat_dim = int(feat_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 2, self.scan_nx, self.scan_ny)
            flat_dim = int(self.conv(dummy).numel())
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, self.feat_dim),
            nn.ELU(),
        )
        # Training-only inpainting head: predicts clean unoccluded height scan
        self.inpaint_head = nn.Sequential(
            nn.Linear(self.feat_dim, 128),
            nn.ELU(),
            nn.Linear(128, self.scan_nx * self.scan_ny),
        )

    def forward(self, scan_2ch: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(scan_2ch))

    def inpaint(self, feat: torch.Tensor) -> torch.Tensor:
        return self.inpaint_head(feat)


class FootPatchEncoder(nn.Module):
    """Analytic Go2 FK + per-foot 5x5 @ 5cm local height-patch sampler & shared leg MLP.

    Directly samples the 25x17 height map around each foot's exact body-frame (x, y)
    coordinate via bilinear interpolation (dx in [-0.05, +0.15] m, dy in [-0.10, +0.10] m),
    giving each leg centimeter-accurate stone/pit visibility without spatial smearing.
    """

    def __init__(self, feat_per_leg: int = FOOT_FEAT_DIM):
        super().__init__()
        self.feat_per_leg = int(feat_per_leg)
        self.register_buffer("_q_home", torch.tensor(_Q_HOME_ISAAC, dtype=torch.float32), persistent=False)
        self.register_buffer("_hip_ox", torch.tensor(_HIP_OFF_X, dtype=torch.float32), persistent=False)
        self.register_buffer("_hip_oy", torch.tensor(_HIP_OFF_Y, dtype=torch.float32), persistent=False)
        self.register_buffer("_hip_ly", torch.tensor(_HIP_LINK_Y, dtype=torch.float32), persistent=False)
        dx = torch.tensor(_FOOT_PATCH_DX, dtype=torch.float32)
        dy = torch.tensor(_FOOT_PATCH_DY, dtype=torch.float32)
        gx, gy = torch.meshgrid(dx, dy, indexing="ij")
        self.register_buffer("_patch_dx", gx.reshape(1, 1, FOOT_PATCH_N), persistent=False)
        self.register_buffer("_patch_dy", gy.reshape(1, 1, FOOT_PATCH_N), persistent=False)
        self._x_min = float(SCAN_OFFSET[0] - SCAN_SIZE[0] * 0.5)
        self._x_max = float(SCAN_OFFSET[0] + SCAN_SIZE[0] * 0.5)
        self._y_min = float(SCAN_OFFSET[1] - SCAN_SIZE[1] * 0.5)
        self._y_max = float(SCAN_OFFSET[1] + SCAN_SIZE[1] * 0.5)

        # Shared per-leg encoder: [25 local heights + 3 foot_pos_b] = 28 -> 32 -> feat_per_leg
        self.mlp = nn.Sequential(
            nn.Linear(FOOT_PATCH_N + 3, 32),
            nn.ELU(),
            nn.Linear(32, self.feat_per_leg),
            nn.ELU(),
        )

    def foot_positions_b(self, q_rel_isaac: torch.Tensor) -> torch.Tensor:
        """Analytic Go2 FK: ``q_rel_isaac (B, 12)`` -> ``foot_pos_b (B, 4, 3)`` (<2mm error)."""
        q = (q_rel_isaac + self._q_home).reshape(-1, 4, 3)
        qh, qt, qc = q[..., 0], q[..., 1], q[..., 2]
        l1, l2 = 0.213, 0.213
        xl = -l1 * torch.sin(qt) - l2 * torch.sin(qt + qc)
        zl = -l1 * torch.cos(qt) - l2 * torch.cos(qt + qc)
        xb = self._hip_ox + xl
        yb = self._hip_oy + self._hip_ly * torch.cos(qh) - zl * torch.sin(qh)
        zb = self._hip_ly * torch.sin(qh) + zl * torch.cos(qh)
        return torch.stack((xb, yb, zb), dim=-1)

    def forward(self, q_rel_isaac: torch.Tensor, scan_2ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(foot_feat (B, 4*feat_per_leg), foot_pos_flat (B, 12))``."""
        foot_pos = self.foot_positions_b(q_rel_isaac)  # (B, 4, 3)
        # Sample heights (channel 0 of scan_2ch, shape (B, 1, NX, NY)) at (fx + dx, fy + dy)
        qx = foot_pos[..., 0:1] + self._patch_dx  # (B, 4, 25)
        qy = foot_pos[..., 1:2] + self._patch_dy  # (B, 4, 25)
        # grid_sample expects grid[..., 0] = W (y-axis), grid[..., 1] = H (x-axis) in [-1, 1]
        gx = 2.0 * (qx - self._x_min) / (self._x_max - self._x_min) - 1.0
        gy = 2.0 * (qy - self._y_min) / (self._y_max - self._y_min) - 1.0
        grid = torch.stack((gy, gx), dim=-1)  # (B, 4, 25, 2)
        patches = F.grid_sample(
            scan_2ch[:, 0:1, :, :],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1)  # (B, 4, 25)
        leg_in = torch.cat((patches, foot_pos), dim=-1)  # (B, 4, 28)
        foot_feat = self.mlp(leg_in).reshape(q_rel_isaac.shape[0], -1)  # (B, 96)
        return foot_feat, foot_pos.reshape(q_rel_isaac.shape[0], -1)


class MixActorModel(nn.Module):
    """Unified Actor: 50 Hz CENet + Dual-Channel Scan CNN + Trunk MLP."""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        scan_feat_dim: int = 64,
    ) -> None:
        super().__init__()
        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)
        if self.obs_dim != POLICY_DIM:
            raise ValueError(f"MixActorModel expects {POLICY_DIM} policy dims, got {self.obs_dim}")
        self.obs_normalization = False
        self.obs_normalizer = nn.Identity()

        if distribution_cfg is not None:
            dist_class, dist_cfg = resolve_class(distribution_cfg)
            self.distribution = dist_class(output_dim, **dist_cfg)
            head_dim = self.distribution.input_dim
        else:
            self.distribution = None
            head_dim = output_dim

        self.cenet = CENet(in_dim=HISTORY_LEN * PROPRIO_DIM, z_dim=N_LATENT_Z)
        self.scan_enc = ScanEncoder(SCAN_NX, SCAN_NY, feat_dim=int(scan_feat_dim))
        self.foot_enc = FootPatchEncoder(feat_per_leg=FOOT_FEAT_DIM)

        # Trunk input: proprio (45) + v_hat (3) + z (16) + scan_feat (64) + foot_feat (96) + foot_pos_b (12) = 236
        trunk_in = PROPRIO_DIM + 3 + N_LATENT_Z + int(scan_feat_dim) + 4 * FOOT_FEAT_DIM + 12
        self.trunk = MLP(trunk_in, head_dim, list(hidden_dims), str(activation))
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.trunk)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str):
        groups = list(obs_groups[obs_set])
        dim = 0
        for g in groups:
            if len(obs[g].shape) != 2:
                raise ValueError(f"only flat observation groups supported, got {obs[g].shape} for '{g}'")
            dim += obs[g].shape[-1]
        return groups, dim

    def _split(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split 599-dim policy obs into (curr_proprio, hist_5x45_flat, scan_2x17x11)."""
        n = flat.shape[0]
        curr = flat[:, 0:PROPRIO_DIM]
        scan_h = flat[:, PROPRIO_DIM : PROPRIO_DIM + SCAN_N]
        scan_m = flat[:, PROPRIO_DIM + SCAN_N : PROPRIO_DIM + 2 * SCAN_N]
        past = flat[:, PROPRIO_DIM + 2 * SCAN_N : PROPRIO_DIM + 2 * SCAN_N + PAST_DIM]
        # Concatenate [past 4 frames, current frame] -> 5 frames = 225 dims
        hist_flat = torch.cat((past, curr), dim=-1)
        scan = torch.stack((scan_h, scan_m), dim=1).reshape(n, 2, SCAN_NX, SCAN_NY)
        return curr, hist_flat, scan

    def _encode_policy(self, flat: torch.Tensor, sample_z: bool) -> torch.Tensor:
        curr, hist_flat, scan = self._split(flat)
        v_hat, mu, logvar = self.cenet.encode(hist_flat)
        z = self.cenet.reparameterize(mu, logvar) if sample_z else mu
        scan_feat = self.scan_enc(scan)
        foot_feat, foot_pos = self.foot_enc(curr[:, 9:21], scan)
        # Detach v_hat into trunk so PPO gradients do not distort the physical velocity estimator;
        # z, scan_feat, and foot_feat receive PPO gradients directly.
        return torch.cat((curr, v_hat.detach(), z, scan_feat, foot_feat, foot_pos), dim=-1)

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        flat = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        return self._encode_policy(flat, sample_z=False)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state=None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        flat = torch.cat([obs[g] for g in self.obs_groups], dim=-1)
        latent = self._encode_policy(flat, sample_z=stochastic_output)
        out = self.trunk(latent)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample()
            return self.distribution.deterministic_output(out)
        return out

    def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
        pass

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        pass

    @property
    def output_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def output_std(self) -> torch.Tensor:
        return self.distribution.std

    @property
    def output_entropy(self) -> torch.Tensor:
        return self.distribution.entropy

    @property
    def output_distribution_params(self):
        return self.distribution.params

    def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(self, old_params, new_params) -> torch.Tensor:
        return self.distribution.kl_divergence(old_params, new_params)

    def update_normalization(self, obs: TensorDict) -> None:
        pass

    def as_jit(self) -> nn.Module:
        return _ExportMixActor(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _ExportMixActor(self)

    def aux_losses(self, aux: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute CENet (velocity + KL + 1-step-ahead recon) and Scan Inpainting losses."""
        hdim = HISTORY_LEN * PROPRIO_DIM
        o = 0
        prev_hist = aux[..., o : o + hdim]; o += hdim
        curr_hist = aux[..., o : o + hdim]; o += hdim
        target_prop = aux[..., o : o + PROPRIO_DIM]; o += PROPRIO_DIM
        v_true = aux[..., o : o + 3]; o += 3
        scan_h = aux[..., o : o + SCAN_N]; o += SCAN_N
        scan_m = aux[..., o : o + SCAN_N]; o += SCAN_N
        clean_scan = aux[..., o : o + SCAN_N]; o += SCAN_N
        if o != aux.shape[-1]:
            raise RuntimeError(f"aux obs mismatch: consumed {o} of {aux.shape[-1]} (expected {AUX_DIM})")

        # 1. Explicit velocity estimation on current 5-frame history
        v_hat_curr, mu_curr, logvar_curr = self.cenet.encode(curr_hist)
        v_loss = F.mse_loss(v_hat_curr, v_true)
        kl_loss = -0.5 * torch.mean(1.0 + logvar_curr - mu_curr.pow(2) - logvar_curr.exp())

        # 2. 1-step-ahead proprioception reconstruction from previous 5-frame history
        v_hat_prev, mu_prev, logvar_prev = self.cenet.encode(prev_hist)
        z_prev = self.cenet.reparameterize(mu_prev, logvar_prev)
        recon_pred = self.cenet.decode(z_prev, v_hat_prev.detach())
        recon_loss = F.mse_loss(recon_pred, target_prop)

        # 3. Clean height-scan inpainting from noisy/occluded 2-channel scan
        scan_2ch = torch.stack((scan_h, scan_m), dim=1).reshape(-1, 2, SCAN_NX, SCAN_NY)
        scan_feat = self.scan_enc(scan_2ch)
        inpaint_pred = self.scan_enc.inpaint(scan_feat)
        inpaint_loss = F.smooth_l1_loss(inpaint_pred, clean_scan)

        total = (
            AUX_W_VEL * v_loss
            + AUX_W_KL * kl_loss
            + AUX_W_RECON * recon_loss
            + AUX_W_INPAINT * inpaint_loss
        )
        return total, {
            "aux_vel": float(v_loss.detach()),
            "aux_kl": float(kl_loss.detach()),
            "aux_recon": float(recon_loss.detach()),
            "aux_inpaint": float(inpaint_loss.detach()),
        }


class _ExportMixActor(nn.Module):
    def __init__(self, model: MixActorModel):
        super().__init__()
        self.cenet = copy.deepcopy(model.cenet)
        self.scan_enc = copy.deepcopy(model.scan_enc)
        self.trunk = copy.deepcopy(model.trunk)
        self.input_size = model.obs_dim
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        n = flat.shape[0]
        curr = flat[:, 0:PROPRIO_DIM]
        scan_h = flat[:, PROPRIO_DIM : PROPRIO_DIM + SCAN_N]
        scan_m = flat[:, PROPRIO_DIM + SCAN_N : PROPRIO_DIM + 2 * SCAN_N]
        past = flat[:, PROPRIO_DIM + 2 * SCAN_N : PROPRIO_DIM + 2 * SCAN_N + PAST_DIM]
        hist_flat = torch.cat((past, curr), dim=-1)
        scan = torch.stack((scan_h, scan_m), dim=1).reshape(n, 2, SCAN_NX, SCAN_NY)
        v_hat, mu, _ = self.cenet.encode(hist_flat)
        scan_feat = self.scan_enc(scan)
        latent = torch.cat((curr, v_hat, mu, scan_feat), dim=-1)
        return self.deterministic_output(self.trunk(latent))

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self):
        return ["obs"]

    @property
    def output_names(self):
        return ["actions"]


class MixPPO(PPO):
    """rsl_rl PPO + single-stage joint auxiliary losses (CENet + Scan Inpainting)."""

    def __init__(self, *args, aux_coef: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.aux_coef = float(aux_coef)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_aux = 0.0
        aux_acc: dict[str, float] = {}

        generator = (
            self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
            if (self.actor.is_recurrent or self.critic.is_recurrent)
            else self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        )

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            with torch.amp.autocast(
                device_type=torch.device(self.device).type,
                enabled=self.use_mixed_precision,
                dtype=torch.bfloat16,
            ):
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                actions_log_prob = self.actor.get_output_log_prob(batch.actions)
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:original_batch_size]

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                        kl_mean = torch.mean(kl)
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                            kl_mean /= self.gpu_world_size
                        if self.gpu_global_rank == 0:
                            if kl_mean > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
                surrogate = -torch.squeeze(batch.advantages) * ratio
                surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                aux_loss = torch.zeros((), device=self.device)
                if "aux" in batch.observations.keys() and hasattr(self.actor, "aux_losses"):
                    aux_loss, aux_stats = self.actor.aux_losses(batch.observations["aux"])
                    loss = loss + self.aux_coef * aux_loss
                    for k, v in aux_stats.items():
                        aux_acc[k] = aux_acc.get(k, 0.0) + float(v)

                if self.symmetry and self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * self.symmetry.compute_loss(
                        self.actor, batch, original_batch_size
                    )

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy.mean().item())
            mean_aux += float(aux_loss.item())

        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)

        num_updates = self.num_learning_epochs * self.num_mini_batches
        out = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
        if mean_aux != 0.0:
            out["aux"] = mean_aux / num_updates
            for k, v in aux_acc.items():
                out[k] = v / num_updates
        self.storage.clear()
        return out


__all__ = ["CENet", "ScanEncoder", "MixActorModel", "MixPPO"]
