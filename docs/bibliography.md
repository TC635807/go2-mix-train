# 参考文献清单（[P01]–[P33]）

编号与 `docs/research/02_web_survey.md` 一一对应。arXiv 字段（标题、一作、提交日期、comment）于 2026-11-19 经 arXiv API 批量校核；代码仓库/项目页以 arXiv comment 字段与页面抓取为准，抓不到的写"无"或"未核实"。会议字段若无 arXiv comment 佐证，一律写 arXiv 号并在括号里标"待核实"。

统计：32 条 arXiv 论文（2021-09 至 2025-12）+ 1 个代码库（legged_gym）。每条"实测能力"里的真机平台见正文对应小节。

---

**[P01]** Robot Parkour Learning / 一作 Ziwen Zhuang（共 7 人）/ 2023 / CoRL 2023 Oral，arXiv:2309.05665 / 代码 https://github.com/ZiwenZhuang/parkour ｜ 项目页 https://robot-parkour.github.io / 一句话：五个技能 teacher 蒸馏成单目深度 parkour 策略，爬 0.40 m、跨 0.60 m，无深度则基本全废。

**[P02]** Extreme Parkour with Legged Robots / 一作 Xuxin Cheng（共 4 人）/ 2023 / arXiv:2309.14341（会议字段待核实）/ 项目页 https://extreme-parkour.github.io/ / 一句话：深度图直出高动态跑酷，跳上 2× 身高、跳远 2× 体长、前腿倒立。

**[P03]** ANYmal Parkour: Learning Agile Navigation for Quadrupedal Robots / 一作 David Hoeller（共 4 人）/ 2023 / arXiv:2306.14874 / 代码 无 / 一句话：走/跳/爬上/爬下/蹲五技能 + 高层选择器 + 遮挡深度重建，ANYmal 真机。

**[P04]** PIE: Parkour with Implicit-Explicit Learning Framework for Legged Robots / 一作 Shixin Luo（共 6 人）/ 2024 / RA-L 2024，arXiv:2408.13740 / 代码 无 / 一句话：单阶段端到端 + 隐式/显式双支路，跨障相对尺寸超同期 SOTA ≥50%，真机 25 cm 台阶与 1 m 缺口。

**[P05]** Parkour in the Wild: Learning a General and Extensible Agile Locomotion Policy Using Multi-expert Distillation and RL Fine-tuning / 一作 Nikita Rudin（共 4 人）/ 2025 / arXiv:2505.11164 / 代码 无 / 一句话：9 专家 → DAgger 蒸馏 → RL 微调（含真实扫描地形），微调后平均 +3.1%。

**[P06]** Acrobotics: A Generalist Approach to Quadrupedal Robots' Parkour / 一作 Guillaume Gagné-Labelle（共 3 人）/ 2025 / arXiv:2509.02727 / 代码 无（补充材料为 Google Drive 链接）/ 一句话：单 generalist 策略、25% 并行 agent 数即媲美 MoE，Barkour 难度 ~70%，可过约 75 cm 障碍。

**[P07]** Visual Whole-Body Control for Legged Loco-Manipulation / 一作 Minghuan Liu（共 7 人）/ 2024 / CoRL 2024 Oral，arXiv:2403.16967 / 项目页 https://wholebody-b1.github.io / 一句话：视觉 loco-manipulation 端到端策略与真机零样本部署细节。

**[P08]** Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots / 一作 Simon Chamorro（共 5 人）/ 2024 / arXiv:2402.06143 / 视频 https://youtu.be/Ec6ar8BVJh4 / 一句话：位置式任务表述 + 爬楼模式开关 + 特权抬脚反射，Ascento 真机爬 15 cm 台阶。

**[P09]** PolygMap: A Perceptive Locomotion Framework for Humanoid Robot Stair Climbing / 一作 Bingquan Li（共 5 人）/ 2025 / ICRA 2026 接收，arXiv:2510.12346 / 代码 无 / 一句话：LiDAR + RGB-D 多边形地图 → 落脚候选 → footstep + WBC，人形连爬 4 级（13 cm 阶高 / 28 cm 踏面）。

**[P10]** Real-Time Polygonal Semantic Mapping for Humanoid Robot Stair Climbing / 一作 Teng Bin（共 4 人）/ 2024 / IEEE-RAS Humanoids 2024，arXiv:2411.01919 / 代码 https://github.com/BTFrontier/polygon_mapping / 一句话：楼梯多边形语义实时建图，P09 的前身。

**[P11]** PGTT: Phase-Guided Terrain Traversal for Perceptive Legged Locomotion / 一作 Alexandros Ntagkas（共 3 人）/ 2025 / IROS 2026 接收，arXiv:2510.18348 / 代码 无 / 一句话：相位奖励（Hermite 摆动 + 地形驱动）不约束动作空间，Go2 sim2real，扰动下成功率中位 +7.5%。

**[P12]** Terrain-Aware Quadrupedal Locomotion via Reinforcement Learning / 一作 Haojie Shi（共 6 人）/ 2023 / arXiv:2310.04675 / 代码 无 / 一句话：foot terrain reward + 抬脚高度奖励，仿真台阶 15 cm / 踏石缺口 25 cm / 杆 10–15 cm，真机踏石缺口 25 cm。

**[P13]** Walking with Terrain Reconstruction: Learning to Traverse Risky Sparse Footholds / 一作 Ruiqi Yu（共 6 人）/ 2024 / arXiv:2409.15692 / 代码 无 / 一句话：深度重建机器人中心高度图 + 渐进课程，踏石/梁/缺口四类真机通过。

**[P14]** START: Traversing Sparse Footholds with Terrain Reconstruction / 一作 Ruiqi Yu（共 7 人）/ 2025 / arXiv:2512.13153 / 代码 无 / 一句话：TR-Net + 按奖励变异系数自适应采样真值地形 + 边缘惩罚，踏石稀疏度至 76.3%。

**[P15]** BeamDojo: Learning Agile Humanoid Locomotion on Sparse Footholds / 一作 Huayi Wang（共 7 人）/ 2025 / RSS 2025，arXiv:2502.10363 / 项目页 https://why618188.github.io/beamdojo / 一句话：多边形脚采样式落脚奖励 + double critic + 两阶段训练，G1 零样本 sim2real 80%。

**[P16]** Learning Agile Locomotion on Risky Terrains / 一作 Chong Zhang（共 4 人）/ 2023 / IROS 2024，arXiv:2311.10484 / 代码 无 / 一句话：把运动表述成 navigation + 好奇心内在奖励 + 对称增强，ANYmal-D 踏石与窄梁真机。

**[P17]** High-speed control and navigation for quadrupedal robots on complex and discrete terrain / 一作 Hyeongjun Kim（共 8 人）/ 2025 / arXiv:2506.02835 / 代码 无 / 一句话：Raibo 踏石 4 m/s、跑墙、连续跳斜垫；地图高度误差 15 cm 仍 5/5 落地。

**[P18]** SF-TIM: A Simple Framework for Enhancing Quadrupedal Robot Jumping Agility by Combining Terrain Imagination and Measurement / 一作 Ze Wang（共 10 人）/ 2024 / IROS 2025，arXiv:2408.00486 / 演示页 https://flysoaryun.github.io/SF-TIM / 一句话：地形想象 + 实测融合，提升跳跃前沿感知与敏捷性。

**[P19]** MARG: MAstering Risky Gap Terrains for Legged Robots with Elevation Mapping / 一作 Yinzhao Dong（共 5 人）/ 2025 / arXiv:2509.20036 / 代码 无 / 一句话：elevation map + 三个脚部奖励 + 游戏式课程，Go1/Go2 真机过 65 cm 缝隙、18 cm 单板、9 cm 平衡梁。

**[P20]** Agile Continuous Jumping in Discontinuous Terrains / 一作 Yuxiang Yang（共 11 人）/ 2024 / arXiv:2409.10923 / 项目页 https://yxyang.github.io/jumping_cod/ / 一句话：规划落脚 + RL 跟踪 + 高度图平移增强，Go1 连续跳 14 级楼梯 4.5 s，单跳 80 cm 水平 / 60 cm 垂直。

**[P21]** Integrating Trajectory Optimization and Reinforcement Learning for Quadrupedal Jumping with Terrain-Adaptive Landing / 一作 Renjie Wang（共 5 人）/ 2025 / IROS 2025，arXiv:2509.12776 / 代码 无 / 一句话：TO 参考轨迹 + 落地阶段奖励松弛，实现不平地形柔顺着陆。

**[P22]** Guided Reinforcement Learning for Omnidirectional 3D Jumping in Quadruped Robots / 一作 Riccardo Bussola（共 5 人）/ 2025 / arXiv:2507.16481 / 代码 无 / 一句话：引导式 RL 做全向三维跳跃（方向不限的落点控制）。

**[P23]** Olympus: A Jumping Quadruped for Planetary Exploration Utilizing Reinforcement Learning for In-Flight Attitude Control / 一作 Jørgen Anker Olsen（共 3 人）/ 2025 / ICRA 2025，arXiv:2503.03574 / 代码 无 / 一句话：低重力跳跃 + 飞行相姿态控制；1 g 场景不可直接照搬。

**[P24]** Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning / 一作 Nikita Rudin（共 4 人）/ 2021 / CoRL 2021，arXiv:2109.11978 / 项目页 https://leggedrobotics.github.io/legged_gym/ / 一句话：大规模并行 PPO + 高度采样 + 地形课程，分钟级训练与零样本迁移的开山工作（具体时长待核实）。

**[P25]** DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination / 一作 I Made Aswin Nahrendra（共 3 人）/ 2023 / ICRA 2023，arXiv:2301.10602 / 代码 无 / 一句话：VAE 隐式地形表征 + context 估计器，纯本体复杂地形行走。

**[P26]** Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response / 一作 Junfeng Long（共 6 人）/ 2023 / ICLR 2024（仓库标注），arXiv:2312.11460 / 代码 https://github.com/InternRobotics/HIMLoco（原 OpenRobotLab/HIMLoco，含 `him_ppo.py`）/ 一句话：HIMLoco，用"模拟机器人响应"做内部模型，1 小时级训练。

**[P27]** Legged Locomotion in Challenging Terrains using Egocentric Vision / 一作 Ananye Agarwal（共 4 人）/ 2022 / CoRL 2022 Oral，arXiv:2211.07638 / 项目页 https://vision-locomotion.github.io / 一句话：特权 teacher → 单目深度 student 的两阶段蒸馏，视觉跑酷路线起点之一。

**[P28]** Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning / 一作 NVIDIA（Mittal、Roth 等，共 107 人）/ 2025 / arXiv:2511.04831 / 代码 https://github.com/isaac-sim/IsaacLab / 一句话：多后端 GPU 仿真框架；本项目用本地 3.0.0，关键 API 已在仓库核实。

**[P29]** MuJoCo Playground / 一作 Kevin Zakka（共 13 人）/ 2025 / arXiv:2502.08844 / 代码 https://github.com/google-deepmind/mujoco_playground / 一句话：MJX 上的环境与真机工作流（含 Go2）；平台决策已排除，仅作对照。

**[P30]** legged_gym / 作者 Nikita Rudin 等（代码库，无 arXiv 编号）/ 2021 起 / 代码 https://github.com/leggedrobotics/legged_gym / 一句话：Isaac Gym 四足地形脚手架，height scan/课程/域随机化的原始实现，官方已迁 Isaac Lab。

**[P31]** Humanoid Parkour Learning / 一作 Ziwen Zhuang（共 3 人）/ 2024 / CoRL 2024，arXiv:2406.10759 / 代码 无（项目页未核实）/ 一句话：10 技能 + 自动课程 + 推荐落脚点；仿真台阶上行 100%、跨栏 100%、跳远 80%、跳上 90%。

**[P32]** Barkour: Benchmarking Animal-level Agility with Quadruped Robots / 一作 Ken Caluwaerts（共 44 人）/ 2023 / arXiv:2305.14654 / 代码 无 / 一句话：动物级敏捷障碍赛道与评分，给跑酷一个可比较的验收口径。

**[P33]** LocoMuJoCo: A Comprehensive Imitation Learning Benchmark for Locomotion / 一作 Firas Al-Hafez（共 4 人）/ 2023 / arXiv:2311.02496 / 代码 https://github.com/robfiras/loco-mujoco / 一句话：多机器人模仿学习基准；地形难度不足以当跑酷 benchmark。

**[P34]** Benchmarking Model Predictive Control and Reinforcement Learning Based Control for Legged Robot Locomotion in MuJoCo Simulation / 一作 Shivayogi Akki（共 2 人）/ 2025 / arXiv:2501.16590 / 代码 无 / 一句话：Go1 上 MPC 与 RL 的统一标准对比，RL 抗扰与能效优、MPC 大扰动恢复优。

**[P35]** DTC: Deep Tracking Control — Model-based RL for Quadruped Locomotion on Challenging Terrains / 一作 Fabian Jenelten（ETH RSL）/ 2024 / *Science Robotics* 2024 / 代码 无 / 一句话：将离散落足点选择（模型规划）与柔顺足端跟踪（RL 策略）解耦，在稀疏梅花桩与碎石上实现高鲁棒性零样本迁移。

**[P36]** MCP: Multiplicative Compositional Policies for Learning Transferable Motor Skills / 一作 Xue Bin Peng（共 5 人）/ 2019 / *ACM TOG (SIGGRAPH 2019)*，arXiv:1906.03693 / 一句话：冻结多个已训好的低层专家策略，由轻量高层 Gating 网络在线输出混合权重，实现多技能组合与无缝路由。

---

## 编号与主题速查

- 跑酷/翻越：P01、P02、P03、P04、P05、P06、P07、P31
- 上下楼：P08、P09、P10、P11、P12、P20、P31
- 梅花桩/稀疏落足：P12、P13、P14、P15、P16、P17、P19、P35
- 多专家与技能路由：P03、P05、P36
- 跨缝/跳跃：P02、P04、P18、P19、P20、P21、P22、P23
- 感知路线与生态：P24（height scan）、P25/P26（本体隐式）、P27（深度端到端）、P28（Isaac Lab）、P29（MJX，排除）、P30（legged_gym）
- 基准与对照：P32（Barkour）、P33（LocoMuJoCo）、P34（MPC vs RL）、P28（框架层）
