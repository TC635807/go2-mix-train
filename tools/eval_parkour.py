#!/usr/bin/env python3
"""Deterministic evaluation of a parkour checkpoint (no PPO, no exploration noise).

    cd "/home/tc63/Issac Lab/IsaacLab-3.0"
    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="/home/tc63/Issac Lab/go2-mix-train/src" \
      .venv/bin/python "/home/tc63/Issac Lab/go2-mix-train/tools/eval_parkour.py" \
      --task Isaac-Velocity-Parkour-UnitreeGo2 \
      --checkpoint logs/rsl_rl/go2_parkour/<run>/model_249.pt \
      --num_envs 64 --steps 1000

Reports: mean episode length, termination breakdown, velocity-tracking error, clearance
percentiles, action magnitude/clip ratio and the fraction of steps with a valid scan mask.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys

import torch
from tensordict import TensorDict

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(WORKSPACE, "src"), WORKSPACE):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("ISAACSIM_ASSET_ROOT", "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2")

import gymnasium as gym  # noqa: E402

import mixcontroller_parkour  # noqa: E402,F401
from mixcontroller_parkour.nets import ParkourActorModel  # noqa: E402
from mixcontroller_parkour.observations import ground_height_under_base  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402


def build_actor(checkpoint: str, device: str, distribution_cfg: dict | None):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    dummy = TensorDict({"policy": torch.zeros(1, 460)}, batch_size=[1])
    model = ParkourActorModel(
        dummy,
        {"actor": ["policy"]},
        "actor",
        12,
        hidden_dims=(256, 128),
        activation="elu",
        obs_normalization=False,
        distribution_cfg=distribution_cfg,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return model, ck, missing, unexpected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=mixcontroller_parkour.PARKOUR_TASK_ID)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num_envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    entry = gym.spec(args.task).kwargs["env_cfg_entry_point"]
    module_name, cls_name = entry.split(":")
    cfg = getattr(importlib.import_module(module_name), cls_name)()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.sim.physics = cfg.sim.physics.default
    cfg.seed = args.seed
    env = gym.make(args.task, cfg=cfg)
    env.unwrapped.episode_length_buf[:] = 0

    dist_cfg = {
        "class_name": "GaussianDistribution",
        "init_std": 0.25,
        "std_type": "scalar",
        "std_range": (0.02, 1.0e6),
    }
    actor, ck, missing, unexpected = build_actor(args.checkpoint, args.device, dist_cfg)
    print(f"[eval] checkpoint iter={ck.get('iter')} missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("[eval] missing keys:", missing[:8])

    obs, _ = env.reset()
    n = args.num_envs
    dev = env.unwrapped.device
    term_count = {"time_out": 0.0, "base_contact": 0.0, "low_base": 0.0}
    episodes = 0
    ep_returns, ep_lengths = [], []
    running_ret = torch.zeros(n, device=dev)
    running_len = torch.zeros(n, device=dev)
    vel_err, yaw_err = [], []
    clear_all, action_abs, mask_mean = [], [], []

    for _ in range(args.steps):
        td = TensorDict({k: v.to(dev) for k, v in obs.items()}, batch_size=[n])
        with torch.no_grad():
            actions = actor(td, stochastic_output=False)
        obs, rew, terminated, truncated, _ = env.step(actions)
        running_ret += rew
        running_len += 1
        robot = env.unwrapped.scene["robot"]
        clearance = robot.data.root_pos_w.torch[:, 2] - ground_height_under_base(
            env.unwrapped, SceneEntityCfg("height_scanner")
        )
        clear_all.append(clearance.cpu())
        action_abs.append(actions.abs().cpu())
        bank = env.unwrapped.parkour_bank
        mask_mean.append(bank.scan_m.mean(dim=-1).cpu())
        cmd = env.unwrapped.command_manager.get_command("base_velocity")
        v = robot.data.root_lin_vel_b.torch
        vel_err.append((v[:, :2] - cmd[:, :2]).norm(dim=-1).cpu())
        yaw_err.append((v[:, 2] - cmd[:, 2]).abs().cpu())

        done = (terminated | truncated).cpu()
        if done.any():
            ids = done.nonzero().squeeze(-1)
            episodes += int(len(ids))
            ep_returns.append(running_ret.cpu()[ids])
            ep_lengths.append(running_len.cpu()[ids])
            # termination manager flags are per-env on the current step
            for name in term_count:
                term = env.unwrapped.termination_manager.get_term(name)
                if term is not None:
                    term_count[name] += float(term.cpu()[ids].float().sum())
            running_ret[ids.to(dev)] = 0
            running_len[ids.to(dev)] = 0

    clear = torch.cat(clear_all)
    err = torch.cat(vel_err)
    yaw = torch.cat(yaw_err)
    act = torch.cat(action_abs)
    mask = torch.cat(mask_mean)
    if ep_lengths:
        lengths = torch.cat(ep_lengths).float()
        rets = torch.cat(ep_returns).float()
        print(f"[eval] episodes={episodes} mean_len={lengths.mean():.1f} p10={lengths.quantile(0.1):.0f} p90={lengths.quantile(0.9):.0f}")
        print(f"[eval] mean_return={rets.mean():.2f}")
    print(f"[eval] clearance mean={clear.mean():.3f} p10={clear.quantile(0.1):.3f} min={clear.min():.3f}")
    print(f"[eval] |v_xy_err| mean={err.mean():.3f} p90={err.quantile(0.9):.3f}")
    print(f"[eval] |yaw_err| mean={yaw.mean():.3f}")
    print(f"[eval] |action| mean={act.mean():.3f} p99={act.quantile(0.99):.3f} frac>1.2={float((act > 1.2).float().mean()):.4f}")
    print(f"[eval] scan mask mean={mask.mean():.3f}")
    print("[eval] terminations:", {k: round(v / max(episodes, 1), 3) for k, v in term_count.items()})
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
