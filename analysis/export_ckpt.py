#!/usr/bin/env python3
"""Export an rsl_rl MixActorModel checkpoint to a self-describing deployment .npz bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUT = os.path.join(WS, "contract", "layout.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="Path to rsl_rl model_XXXX.pt checkpoint")
    ap.add_argument("--out", default=os.path.join(WS, "runs", "go2_mix_policy.npz"))
    ap.add_argument("--layout", default=LAYOUT)
    ap.add_argument("--joint-names", nargs=12, default=None, help="Override live Isaac joint_names order")
    args = ap.parse_args()

    raw = open(args.layout, "rb").read()
    layout = json.loads(raw)
    if args.joint_names is not None:
        layout["joint"]["isaac_order"] = list(args.joint_names)
        raw = json.dumps(layout, indent=2).encode("utf-8")
    layout_sha = hashlib.sha256(raw).hexdigest()
    obs_dim = int(layout["obs_dim"])

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("actor_state_dict") or {}
    if not sd:
        print(f"FAIL: {args.ckpt} has no actor_state_dict", file=sys.stderr)
        return 2

    weights = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items() if hasattr(v, "detach")}
    # Sanity checks
    required = [
        "cenet.encoder.0.weight",
        "cenet.v_head.weight",
        "cenet.mu_head.weight",
        "scan_enc.conv.0.weight",
        "scan_enc.fc.1.weight",
        "trunk.0.weight",
    ]
    missing = [k for k in required if k not in weights]
    if missing:
        print(f"FAIL: missing weights {missing}", file=sys.stderr)
        return 3
    if weights["cenet.encoder.0.weight"].shape[1] != 225:
        print(f"FAIL: CENet input dim {weights['cenet.encoder.0.weight'].shape[1]} != 225", file=sys.stderr)
        return 3
    if weights["scan_enc.conv.0.weight"].shape[1] not in (2, 4):
        print(f"FAIL: ScanEncoder channels {weights['scan_enc.conv.0.weight'].shape[1]} not in (2, 4)", file=sys.stderr)
        return 3

    meta = {
        "schema_version": 2,
        "actor_arch": "mix_cenet_cnn_v2",
        "layout_sha256": layout_sha,
        "obs_dim": obs_dim,
        "action_dim": 12,
        "action_scale": float(layout["action"]["action_scale"]),
        "iter": int(ck.get("iter", -1)),
        "isaac_joint_order": list(layout["joint"]["isaac_order"]),
        "deploy_joint_order": list(layout["joint"]["deploy_order"]),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        obs_layout=np.frombuffer(raw, dtype=np.uint8),
        obs_layout_sha256=np.array(layout_sha),
        meta=np.array(json.dumps(meta)),
        **weights,
    )
    size = os.path.getsize(args.out)
    n_params = sum(w.size for w in weights.values())
    print(f"OK: wrote {args.out} ({size/1e6:.2f} MB, {len(weights)} tensors, {n_params} params, iter={meta['iter']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
