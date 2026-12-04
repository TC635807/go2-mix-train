#!/usr/bin/env python3
"""Verify bit-level parity between PyTorch MixActorModel and numpy MixPolicyV2."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from tensordict import TensorDict

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "src"))
sys.path.insert(0, "/home/tc63/mujoco/mjx-go2-mujoco2ros2")

from mixcontroller_parkour.layout import POLICY_DIM
from mixcontroller_parkour.nets import MixActorModel
from ros2_controller.mix_v2 import MixPolicyV2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="rsl_rl model_XXXX.pt")
    ap.add_argument("npz", help="exported go2_mix_policy.npz")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    B = 8
    rng = np.random.default_rng(0)
    obs_np = rng.standard_normal((B, POLICY_DIM)).astype(np.float32)
    obs_td = TensorDict({"policy": torch.from_numpy(obs_np)}, batch_size=[B])

    model = MixActorModel(obs=obs_td, obs_groups={"actor": ["policy"]}, obs_set="actor", output_dim=12)
    model.load_state_dict(ck["actor_state_dict"], strict=False)
    model.eval()
    with torch.no_grad():
        act_t = model(obs_td, stochastic_output=False).numpy()

    pol_np = MixPolicyV2.from_npz(args.npz)
    act_n, v_hat, mu = pol_np.forward_batch(obs_np)

    diff = float(np.max(np.abs(act_t - act_n)))
    print(f"torch vs numpy max_abs_diff = {diff:.3e}")
    if diff > 1e-5:
        print("FAIL: parity diff exceeds 1e-5", file=sys.stderr)
        return 1
    print("OK: torch and numpy MixController v2 match within 1e-5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
