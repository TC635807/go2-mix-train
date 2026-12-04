<div align="center">

# `go2-mix-train`

**Unitree Go2 复杂地形与 30×30 cm 交错梅花桩 —— 解耦双专家强化学习训练框架**

[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0%20newton__mjwarp-76B900?style=flat-square&logo=nvidia)](https://isaac-sim.github.io/IsaacLab/)
[![Robot](https://img.shields.io/badge/Robot-Unitree%20Go2-2563EB?style=flat-square)](https://www.unitree.com/go2)
[![Policy](https://img.shields.io/badge/Actor-1075--dim%20%7C%20349K%20params-059669?style=flat-square)](#2-统一观测契约与网络结构)
[![Deploy](https://img.shields.io/badge/Deploy%20Repo-go2--mix--deploy-EA580C?style=flat-square)](https://github.com/TC635807/go2-mix-deploy)

*单卡 8 GB GPU · 1075 维统一观测契约 · 零样本迁移至 MuJoCo / ROS 2*

</div>

---

## 1 项目亮点与系统架构

本项目面向 **Unitree Go2** 四足机器人，在 **Isaac Lab 3.0 (`newton_mjwarp`)** 上训练可零样本部署到 MuJoCo 与 ROS 2 真机栈（配套部署仓：[TC635807/go2-mix-deploy](https://github.com/TC635807/go2-mix-deploy)）的复杂地形运动控制策略。

针对“单一策略混合通用地形与稀疏梅花桩易互相污染”的工程痛点，本项目采用 **解耦双专家 + 地形-动作技能路由 + 目标点导航层** 四层闭环架构：

<p align="center">
  <img src="docs/figs/12_v3_dual_expert_router.svg" alt="MixController v3 完整闭环架构" width="94%"/>
</p>

- **Expert 1（通用复杂地形专家）**：纯净 19 项标准物理奖励、0% 梅花桩污染，专精 11 cm 上下楼梯、离散方盒、随机崎岖、斜坡与 60 N 突发侧推抗扰。
- **Expert 2（30×30 cm 梅花桩专用专家）**：BeamDojo Soft→Hard 两阶段课程 + 真 2D 交错 30×30 cm 桩阵生成器 + 严格接触门控落足惩罚 + 停滞终止 (`stalled_on_terrain`) + 强化航向微调，彻底根治边缘抱团与转向掉头冲突。
- **零样本无缝部署**：双专家共享完全同构的 `1075` 维观测与自描述 `1.31 MB` `.npz` 权重，部署侧纯 NumPy 推理 `< 0.3 ms/拍`。

---

## 2 统一观测契约与网络结构

所有专家策略严格遵循 [`contract/layout.json`](contract/layout.json)：

| 模块 | 规格 | 说明 |
| :--- | :--- | :--- |
| **Actor 观测 (`policy`)** | **1075 维** | `proprio(45)` + `scan_height(425)` + `scan_mask(425)` + `past_4(180)` |
| **高程图 (`height_scanner`)** | **`25 × 17 @ 0.05 m`** | 覆盖机身前向 `1.2 m × 0.8 m`（`offset=(0.4, 0, 0)`，`yaw` 对齐） |
| **Critic 特权观测 (`critic`)** | **483 维** | `proprio(45)` + `v_true(3)` + `clean_scan(425)` + `foot_contacts(4)` + `priv(6)` |
| **辅助监督 (`aux`)** | **1773 维** | DreamWaQ CENet $\beta$-VAE 速度估计与一步预测重建 + 高程图 Inpainting |
| **Actor 网络 (`MixActorModel`)** | **349,561 参数 (1.31 MB)** | `CENet` + `ScanEncoder(2D CNN)` + `FootPatchEncoder(FK 4×25)` + `Trunk MLP(256→128→12)` |
| **物理与执行器对齐** | `50 Hz` 控制 / `5 ms` 物理 | `IdealPD(kp=20, kd=1)`、`action_scale=0.25`、0–2 拍动作延迟随机化 |

---

## 3 真实 MuJoCo 零样本实测结果

### 3.1 Expert 1 — 通用复杂地形（7 场景严格步态体检）

<p align="center">
  <img src="docs/figs/14_expert1_terrain_scenes.png" alt="Expert 1 MuJoCo 四场景实测" width="94%"/>
</p>

| 测试场景 | 8s 存活 | `dx / dz` | 速度跟踪 `vx%` | 卡死 `stuck%` | 腾空 `air%` / 步频 | 关节顶限位 `lim%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `flat_walk` (`0.8 m/s`) | ✅ | `6.12 m / +0.07 m` | **99.0%** | 0.0% | 46.6% / 2.17 Hz | **1.2%** |
| `flat_push60N` (60 N 侧推) | ✅ | `4.48 m / +0.08 m` | **95.9%** | 0.0% | 43.7% / 2.07 Hz | **6.0%** |
| `wide_h110` (11 cm 高梯) | ✅ | **4.49 m / +0.74 m** | **96.1%** | 0.0% | 46.7% / 1.90 Hz | **10.0%** |
| `hyb2` (混合复杂地形) | ✅ | **4.36 m / +0.23 m** | **94.0%** | 0.0% | 44.5% / 2.53 Hz | **7.0%** |
| `rough_only` (随机崎岖) | ✅ | **4.30 m / +0.11 m** | **92.2%** | 0.0% | 42.2% / 1.87 Hz | **6.8%** |

### 3.2 Expert 2 + 技能路由 + 导航层 — 30×30 cm 困难梅花桩全长通关

在 `stepping_stones_hard`（15 排 30×30 cm 交错桩、16 cm 间隙、±6 cm 错落）上设目标点于对面绿色平台 `(8.80, 0.0)`：**27.54 s 零摔倒精准抵达（`dist = 0.14 m`, `y = +0.01 m`），路由完成 `ROUGH → STONES → ROUGH` 无缝闭环切换**。

<p align="center">
  <img src="docs/figs/15_stones_full_clear_frames.png" alt="30x30cm 困难梅花桩平台到平台全程通关" width="94%"/>
</p>

---

## 4 快速开始

### 环境要求
- Ubuntu (WSL2 / Native) + NVIDIA GPU（实测 RTX 5060 Laptop 8 GB 可流畅跑 1024 并行环境）
- [Isaac Lab 3.0 (`newton_mjwarp`)](https://isaac-sim.github.io/IsaacLab/)

### 常用命令
```bash
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES
PY="/path/to/IsaacLab-3.0/.venv/bin/python"

# 1. 运行契约与网络单元测试
"$PY" tests/test_mix.py

# 2. 训练 Expert 1（通用复杂地形）
MIX_SOFT_PIT=0 MIX_INIT_LEVEL=2 \
"$PY" tools/train_parkour.py \
  --task Isaac-Velocity-Mix-Rough-UnitreeGo2 \
  --num_envs 1024 --max_iterations 1500 --run_name go2_expert_rough_v1

# 3. 训练 / 续训 Expert 2（30x30cm 梅花桩；续训需传 --resume --checkpoint 绝对路径）
MIX_PIT_DEPTH=-0.60 MIX_INIT_LEVEL=6 \
"$PY" tools/train_parkour.py \
  --task Isaac-Velocity-Mix-Stones-UnitreeGo2 \
  --num_envs 1024 --max_iterations 1000 --run_name go2_expert_stones_v6 \
  --resume --checkpoint "/abs/path/to/model_XXXX.pt"

# 4. 导出自描述部署权重 (.npz, 1.31 MB)
"$PY" analysis/export_ckpt.py \
  "/abs/path/to/model_XXXX.pt" --out runs/go2_expert_stones.npz
```

---

## 5 目录结构与技术文档

```text
go2-mix-train/
├── src/mixcontroller_parkour/   # 环境、奖励、终止、2D 交错桩生成器与 CENet/Scan 网络
├── contract/                    # 1075 维观测/动作统一契约 (layout.json)
├── tools/                       # 训练/评测入口 (train_parkour.py / eval_parkour.py / play_parkour.py)
├── analysis/                    # 权重导出 (export_ckpt.py) 与 NumPy 数值一致性校验
├── assets/go2_mjcf/             # 与 MuJoCo 物理逐项对齐的 Go2 USD 资产
├── runs/                        # 导出的轻量部署 .npz 策略权重
├── tests/                       # 契约与前向/反向传播单元测试
└── docs/                        # 完整设计文档、图表与排版优化 PDF
```

| 技术文档 | Markdown | 图文 PDF |
| :--- | :---: | :---: |
| **系统设计**（架构、感知、接口契约） | [系统设计.md](docs/系统设计.md) | [系统设计.pdf](docs/系统设计.pdf) |
| **训练方案**（课程、奖励、超参配方） | [训练方案.md](docs/训练方案.md) | [训练方案.pdf](docs/训练方案.pdf) |
| **实验记录与架构演进**（v2→v3 完整实测） | [实验记录与架构演进.md](docs/实验记录与架构演进.md) | [实验记录与架构演进.pdf](docs/实验记录与架构演进.pdf) |
| **参考文献索引** | [bibliography.md](docs/bibliography.md) | — |
