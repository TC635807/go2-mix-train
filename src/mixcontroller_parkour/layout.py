"""Single-source layout constants derived from ``contract/layout.json``."""

from __future__ import annotations

import json
import os

_CONTRACT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "contract",
    "layout.json",
)

with open(_CONTRACT_PATH, "r", encoding="utf-8") as _f:
    CONTRACT: dict = json.load(_f)

N_JOINTS: int = int(CONTRACT["joint"]["n"])
N_FEET: int = 4

PROPRIO_DIM: int = int(CONTRACT["history"]["frame_dim"])  # 45
HISTORY_LEN: int = int(CONTRACT["history"]["len"])        # 5
PAST_FRAMES: int = int(CONTRACT["history"]["past_frames"])  # 4
PAST_DIM: int = PAST_FRAMES * PROPRIO_DIM                 # 180

SCAN_NX: int = int(CONTRACT["scan"]["nx"])                # 17
SCAN_NY: int = int(CONTRACT["scan"]["ny"])                # 11
SCAN_N: int = int(CONTRACT["scan"]["n"])                  # 187
SCAN_RES: float = float(CONTRACT["scan"]["spacing_m"])    # 0.1
SCAN_SIZE: tuple[float, float] = (
    round((SCAN_NX - 1) * SCAN_RES, 4),
    round((SCAN_NY - 1) * SCAN_RES, 4),
)
SCAN_OFFSET: tuple[float, float, float] = tuple(float(v) for v in CONTRACT["scan"]["offset"])
SCAN_H0: float = float(CONTRACT["scan"]["h0"])            # 0.268
SCAN_CLIP: float = float(CONTRACT["scan"]["raw_clip_m"])  # 0.35
SCAN_SCALE: float = float(CONTRACT["scan"]["scale"])      # 5.0
SCAN_MAX_DISTANCE: float = float(CONTRACT["scan"]["max_distance"])
SCAN_ALIGNMENT: str = "yaw"

ACTION_SCALE: float = float(CONTRACT["action"]["action_scale"])  # 0.25
MAX_DELAY_STEPS: int = int(CONTRACT["action"]["max_delay_steps"])  # 2
PD_KP: float = float(CONTRACT["action"]["pd_gain"]["kp"])
PD_KD: float = float(CONTRACT["action"]["pd_gain"]["kd"])

N_LATENT_Z: int = 16
POLICY_DIM: int = int(CONTRACT["obs_dim"])  # 599
# Critic: proprio(45) + v_true(3) + clean_scan(187) + foot_contacts(4) + priv_scalars(6) = 245
CRITIC_DIM: int = PROPRIO_DIM + 3 + SCAN_N + N_FEET + 6
# Aux: prev_hist(5*45=225) + curr_hist(5*45=225) + target_proprio(45) + v_true(3) + scan_h(187) + scan_m(187) + clean_scan(187)
AUX_DIM: int = (HISTORY_LEN * PROPRIO_DIM) * 2 + PROPRIO_DIM + 3 + SCAN_N * 3

SEGMENTS: dict[str, dict] = {s["name"]: s for s in CONTRACT["segments"]}


def check_layout() -> None:
    expected = PROPRIO_DIM + 2 * SCAN_N + PAST_DIM
    if POLICY_DIM != expected:
        raise AssertionError(f"layout obs_dim={POLICY_DIM} != expected {expected}")
    cursor = 0
    for seg in CONTRACT["segments"]:
        if int(seg["start"]) != cursor:
            raise AssertionError(f"segment {seg['name']} start={seg['start']} != {cursor}")
        cursor += int(seg["len"])
    if cursor != POLICY_DIM:
        raise AssertionError(f"segment sum {cursor} != obs_dim {POLICY_DIM}")


def describe_layout() -> str:
    return (
        f"[mix-go2] policy={POLICY_DIM} (proprio={PROPRIO_DIM}, scan=2x{SCAN_NX}x{SCAN_NY}, "
        f"past={PAST_FRAMES}x{PROPRIO_DIM}), critic={CRITIC_DIM}, aux={AUX_DIM}, "
        f"action_scale={ACTION_SCALE}, delay=0..{MAX_DELAY_STEPS}"
    )
