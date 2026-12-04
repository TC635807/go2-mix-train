# MixController v2 for Unitree Go2 —— 有限条件地形感知与本体输入复杂地形运动控制

本项目融合主流四足运动控制论文的核心机制，在 **Isaac Lab 3.0 (`newton_mjwarp`)** 上为 Unitree Go2 训练统一复杂地形运动控制策略，并通过自描述 `.npz` 契约零样本部署至 **MuJoCo / ROS 2 (`go2-mix-deploy`)**。

## 论文机制融合

| 模块 | 参考论文 | 实现要点 |
|---|---|---|
| **50 Hz 显隐式状态估计 (CENet)** | DreamWaQ (arXiv:2301.10602), HIMLoco (arXiv:2312.11460) | 5 帧 50 Hz 本体历史 `(5×45=225)` 经 MLP $\beta$-VAE 输出显式机体系线速度 $\hat{v}_t \in \mathbb{R}^3$ 与 16 维隐式地形/动力学上下文 $z_t$，辅以一步超前本体预测重建 $o_{t+1}$；消除腿式里程计漂移与 10 Hz 滞后 |
| **有限地形感知与遮挡补全** | PIE (arXiv:2408.13740), START (arXiv:2512.13153), MARG (arXiv:2509.20036) | 双通道 `17×11` 高度扫描 `[scan_height, scan_mask]`（含台阶立面遮挡、机身自遮挡、随机丢点与 ±3 cm 噪声）经 3 层步长卷积 CNN 编码为 64 维特征，并由训练期辅助头做无遮挡高度图补全（Smooth L1） |
| **非对称 Actor-Critic** | DreamWaQ, Unitree RL Lab | Actor 仅使用可部署 599 维观测（248.5k 参数，纯 numpy 推理 < 0.3 ms）；Critic 使用 245 维无噪特权观测（真值速度、无遮挡扫描、四足接触力、质量/质心/电机强度/外推扰动） |
| **动作空间与物理对齐** | Learning to Walk in Minutes (arXiv:2109.11978), Unitree RL Lab | `q_des = clip(q_home + 0.25 * a_t, 0.9 * q_range)`，训练期 0–2 拍动作延迟；使用与部署 MJCF 同源的 `assets/go2_mjcf/go2/go2_robot.usda`（精确质量、惯量、armature=0.01、damping=0.1、frictionloss=0.2、足端摩擦 0.4、`kp=20/kd=1`） |
| **10 级复杂地形课程与稠密奖励** | Learning to Walk in Minutes, DreamWaQ, MARG | `terrain_levels_vel` 自动课程覆盖上下金字塔楼梯（3→16 cm）、离散竖面方块（3→14 cm）、±18° 斜坡、随机粗糙/碎石（1→7 cm）与平地；17 项加性稠密奖励（速度跟踪、腾空时间、姿态/站高、关节加速度/力矩/功率、一/二阶动作平滑、防打滑/防绊脚/防非足碰撞） |

## 仓库结构

- `contract/layout.json` — 观测维度、缩放、动作语义与关节顺序单一权威契约（`obs_dim=599`）
- `src/mixcontroller_parkour/` — Isaac Lab 任务包（注册 `Isaac-Velocity-Mix-Rough-UnitreeGo2` 与 `Isaac-Velocity-Mix-Flat-UnitreeGo2`）
- `tools/train_parkour.py` — 训练入口
- `analysis/export_ckpt.py` — 导出自描述部署 `.npz`（含权重 + `obs_layout` + 关节顺序映射）
- `analysis/verify_numpy_parity.py` — PyTorch vs 部署侧 numpy 前向逐位对账（`max_abs_diff < 1e-5`）
- `tests/test_mix.py` — 布局与网络前向/反向单元测试
- `runs/go2_mix_v2.npz` — 最终导出策略（0.93 MB，iter 799，19.66M 步）

## 复现命令

```bash
# 1. 单元测试
cd "/home/tc63/Issac Lab/IsaacLab-3.0"
PYTHONPATH="/home/tc63/Issac Lab/go2-mix-train/src" .venv/bin/python \
  "/home/tc63/Issac Lab/go2-mix-train/tests/test_mix.py"

# 2. 复杂地形训练（RTX 5060 8GB: ~13,000 steps/s，800 iter ≈ 23.5 分钟）
OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH="/home/tc63/Issac Lab/go2-mix-train/src" .venv/bin/python \
  "/home/tc63/Issac Lab/go2-mix-train/tools/train_parkour.py" \
  --rl_library rsl_rl --task Isaac-Velocity-Mix-Rough-UnitreeGo2 \
  --num_envs 1024 --max_iterations 800 --seed 42 --run_name go2_mix_v2

# 3. 导出与 PyTorch/numpy 精度对账
.venv/bin/python "/home/tc63/Issac Lab/go2-mix-train/analysis/export_ckpt.py" \
  "<log_dir>/model_799.pt" --out "/home/tc63/Issac Lab/go2-mix-train/runs/go2_mix_v2.npz"
.venv/bin/python "/home/tc63/Issac Lab/go2-mix-train/analysis/verify_numpy_parity.py" \
  "<log_dir>/model_799.pt" "/home/tc63/Issac Lab/go2-mix-train/runs/go2_mix_v2.npz"

# 4. MuJoCo 零样本多地形评测（部署仓）
cd /home/tc63/mujoco/go2-mix-deploy
.venv/bin/python scripts/eval_mix_v2.py --policy ros2_controller/policies/go2_mix_v2.npz --seeds 3 --duration 10

# 5. ROS 2 / UDP 闭环控制器运行
.venv/bin/python ros2_controller/run_controller.py --controller policy --policy-profile go2_mix_v2 --target sim_udp
```

## 零样本 MuJoCo 评测结果（`go2_mix_v2.npz`, v3.2b iter 3596, `25×17` @ 5 cm 高清扫描, delay=1）

### 从底往上连续上楼梯实测（`x = -4.2 m` 平地起步，`vx = 0.6 m/s`, 14 s）
- **5 cm × 6 级 (`wide_h050`)**：**100% 登顶 + 下楼全通**（`dx = +7.19 m`, `tilt = 23.2°`）
- **8 cm × 6 级 (`wide_h080`)**：**100% 登顶 + 下楼全通**（`dx = +7.06 m`, 爬升 `+0.46 m`, `tilt = 27.1°`）
- **11 cm × 6 级 (`wide_h110`)**：**100% 登顶 + 下楼全通**（`dx = +5.97 m`, 爬升 **`+0.65 m`**, `tilt = 25.2°`）
- **10 cm 阶梯 (`stairs1`)**：**100% 全通**（`dx = +5.57 m`, `tilt = 38.1°`）

### 三级梅花桩实测（`x = 0.0` 平地起步，14 s）
- `stepping_stones`（40 cm 桩 / 10 cm 缝）：`vx = 0.4 / 0.6` **100% 存活**（`dx = +1.26 m`）
- `stepping_stones_hard`（30 cm 桩 / 16 cm 缝）：`vx = 0.4 / 0.6 / 0.8` **100% 存活**（`dx = +1.27 m`）
- `stepping_stones_10cm`（10×10 cm 小桩 / 12 cm 缝）：`vx = 0.4 / 0.6 / 0.8` **100% 存活**（最大推进 `dx = +1.41 m` 后卡缝；进一步连续穿越需改造 `ScanEncoder` 下采样瓶颈或引入四足局部高程补丁）

### 多地形与压力测试
- **100% 存活地形**：`flat`、`slope_only`、`rough_only`、`rubble`、`boxes_only`、`stairs_only`、`mix_hard`、`hyb2`、`hyb3`

### 压力测试（`scripts/eval_mix_v2.py --stress`）
- **0 速度抗扰动站立**：平地 40 / 60 / 80 / **100 N**（0.2 s 脉冲）**全 100% 存活**（最大倾角 5.3° / 9.8° / 14.8° / 22.7°）；粗糙与斜坡 + 50 N **100% 存活**（`tilt ≤ 9.9°`）
- **全向速度跟踪**：`vx = 0.3 / 0.6 / 0.9` → `0.36 / 0.66 / 0.94 m/s`；倒退 `-0.4 → -0.26`、横移 `±0.35 → +0.29 / -0.34`、原地转向 `+0.7 → +0.47`、转弯 `(0.5,-0.6) → (0.59,-0.36)`
- **行走态抗外力**：平地 40 / 60 / **80 N** 外推 **100% 存活**（`tilt ≤ 19.9°`）；粗糙地面 + 60 N 外推 **100% 存活**（`tilt 10.7°`）
- **陌生路面与 OOD 泛化**：摩擦 `mu = 0.15 / 0.25 / 0.40 / 0.80 / 1.20` **全 100%**；`+4 kg` 重载、±20% `kp` 失配、`delay = 0–3` 拍（60 ms）均 **100% 存活**
