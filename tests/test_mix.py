"""Unit tests for MixController v2 layout, actor forward, and auxiliary losses."""

from __future__ import annotations

import os
import sys

import torch
from tensordict import TensorDict

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "src"))

from mixcontroller_parkour.layout import AUX_DIM, CRITIC_DIM, POLICY_DIM, check_layout
from mixcontroller_parkour.nets import MixActorModel


def test_layout():
    check_layout()
    assert POLICY_DIM == 1075
    assert CRITIC_DIM == 483
    assert AUX_DIM == 1773
    print("[OK] layout contract")


def test_actor_and_aux():
    B = 8
    obs = TensorDict(
        {
            "policy": torch.randn(B, POLICY_DIM),
            "critic": torch.randn(B, CRITIC_DIM),
            "aux": torch.randn(B, AUX_DIM),
        },
        batch_size=[B],
    )
    model = MixActorModel(
        obs=obs,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=12,
    )
    act_det = model(obs, stochastic_output=False)
    assert act_det.shape == (B, 12)
    assert torch.isfinite(act_det).all()

    loss, stats = model.aux_losses(obs["aux"])
    loss.backward()
    assert torch.isfinite(loss)
    assert all(k in stats for k in ("aux_vel", "aux_kl", "aux_recon", "aux_inpaint"))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[OK] MixActorModel forward + aux backward ({n_params} params, stats={stats})")


if __name__ == "__main__":
    test_layout()
    test_actor_and_aux()
    print("ALL TESTS PASSED")
