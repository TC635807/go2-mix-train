"""rsl_rl PPO runner configuration for Go2 complex-terrain locomotion."""

from __future__ import annotations

import os

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class MixActorModelCfg(RslRlMLPModelCfg):
    class_name: str = "mixcontroller_parkour.nets:MixActorModel"
    hidden_dims: list[int] = [256, 128]
    activation: str = "elu"
    obs_normalization: bool = False
    scan_feat_dim: int = 64
    distribution_cfg: RslRlMLPModelCfg.DistributionCfg = RslRlMLPModelCfg.GaussianDistributionCfg(
        init_std=1.0,  # 1.0 in scaled action space = 0.25 rad in joint space
        std_type="scalar",
        std_range=(0.05, 2.0),
    )


@configclass
class MixPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "mixcontroller_parkour.nets:MixPPO"
    aux_coef: float = float(os.environ.get("MIX_AUX_COEF", "0.5"))
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.01
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0


@configclass
class MixPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "go2_mix"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = MixActorModelCfg()
    critic = RslRlMLPModelCfg(
        class_name="MLPModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = MixPPOAlgorithmCfg()

    def __post_init__(self):
        super().__post_init__()
        self.clip_actions = None
