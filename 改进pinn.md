**目标**
- 基于当前仓库的实现，给出针对 PINN 状态估计的系统性改进方案，明确问题定位、改进优先级、代码落点与实施步骤，保证可落地、可验证、可回滚。
- 对比策略：仅与传统方法进行对比（如 EKF、紧耦合 PVT），不与以往/旧版 PINN 或其他学习型模型进行横向对比。

**论文贡献与实验设计（草稿）**
- 贡献声明
  - 提出面向 LEO 的自适应物理信息轨道/接收机增强模型：联合“物理残差 + 未建模加速度”PINN，并引入能量/角动量等不变量软约束与自适应损失权重/采样机制；在稀疏观测下显著降低 OD/导航误差，同时输出状态与 a_unknown 的不确定度。
  - 提出带异方差不确定度的时空注意伪观测生成方法：CNN‑LSTM‑Attention 同时输出 [μ, σ²]，将 σ² 动态注入滤波测量协方差 R，并以 NIS/NEES 门控与残差门控实现一致性与伪观测自适应启停。
  - 提出双模块闭环协同与在线切换机制：模块一提升的星历作为高质量监督反哺模块二；中断期由模块二维持稳态并在恢复期加速收敛，验证协同优于任一单模块。
- 方法要点
  - PINN：L = L_data + λ·L_phys，a = a_model + a_unknown；λ 基于不确定度/梯度均衡自适应；沿轨道相位与动态区段自适应采样 collocation；对能量/角动量/轨道根数加软约束；采用 MC‑Dropout/深度集合给出不确定度。
  - 伪观测：CNN 提特征 → LSTM 时序 → Attention 聚焦 → 多头输出 [μ, σ²]；以 σ² 动态更新 EKF/UKF 的测量协方差 R；基于 NIS/NEES 与残差门控拒判；支持中断长度自适应与轻量化部署（星上可选 INT8 量化）。
- 实验设计
  - 数据与场景：公开/仿真 LEO 轨道与观测，覆盖遮挡/噪声/未建模力；中断时长 30/60/120/300s，动态强度分层。
  - 基线：SGP4/高阶力 + EKF/UKF；纯 PINN‑OD（无自适应/不变量）；LSTM 伪观测（无不确定度/门控）；单模块方案。
  - 指标：OD 位置/速度 RMSE；中断期位置/速度漂移率；NIS/NEES 一致性；恢复收敛时间；鲁棒性（噪声/遮挡扰动）；计算时延与资源占用。
  - 消融：去自适应权重、去不变量、固定 R、去门控、去协同训练，量化退化幅度。
  - 统计：多轨道段/多随机种子重复，显著性检验（如 Wilcoxon）。
- 交付物与通过标准
  - 曲线与表格：RMSE/漂移率/NIS/NEES、一致性门控命中率、收敛时间；
  - 代码与配置：可复现实验脚本、固定随机种子、数据版本；
  - 结论：协同框架相对最佳单模块在关键指标上达成统计显著提升（p<0.05）。

**当前实现速览**
- 模型与训练
  - `leo_nav_pinn/src/pinn_models/pinn_estimator.py`
    - 结构：`SiLU + LayerNorm` 的前端特征网络，若干残差块；分头输出 `position(3) + velocity(3) + quaternion(4)`；另有未使用的 `uncertainty` 头。
    - 物理损失：`compute_physics_loss` 支持 INS 动力学、几何测距、连续性、速度平滑（轨道动力学禁用）。通过对时间 `t` 求偏导得到 `dpos/dt`、`dvel/dt`。
    - 训练器：`PINNTrainer` 使用 `AdamW + CosineAnnealingLR + Huber`；梯度裁剪；当前仅在批上训练点态，不显式利用序列上下文。
  - `leo_nav_pinn/src/pinn_models/physics_constraints.py`
    - INS 残差：强制 `dpos/dt = v`，`dvel/dt = a_n + g`，其中比力 `f_b` 由 IMU，经四元数旋转到导航系；重力为常数 `g0`；未考虑地球自转与更精细重力模型；未约束四元数随角速度的动力学。
    - 几何残差：基于伪距与 Sagnac 简化项；未接入对流层/电离层模型（但 `physics_utils` 已提供）。
    - 连续性/平滑性：端点位置预测、速度差分正则；`dt` 当前在计算处固定为 1.0。
  - `leo_nav_pinn/src/pinn_models/meta_pinn.py`
    - 元学习/课程学习雏形，未接入主训练流水线（可作为后续增强）。
- 数据与工具
  - `leo_nav_pinn/src/utils/improved_data_generator.py`：生成固定 18 维观测（伪距10 + IMU3+3 + 时间1 + 噪声1），并打包 `ground_truth(位置/速度/四元数)`、`timestamps`、`imu_data`；提供 `satellite_positions` 但未在打包的顶层字段中展开。
  - `leo_nav_pinn/tests/test_pinn_fixes.py`：调用 `PINNTrainer` 训练，dataloader 传入 `observations(18)`、`timestamp(1)`、`imu_data(6)`；未传入 `sat_pos/pseudorange/state_prev`，因此训练阶段的物理损失主要只包含 INS 残差。
  - `leo_nav_pinn/src/utils/coordinate_systems.py`：提供 ECEF/LLA/ENU 转换；未纳入训练主流程。
  - `leo_nav_pinn/src/utils/physics_utils.py`：包含 `J2` 重力、Sagnac、对流层/电离层、二体/阻力等模型，可复用到物理残差。

**关键问题与影响**
- 物理约束使用不充分
  - 几何测距残差未在训练中生效：`PINNTrainer.train_step` 未提供 `sat_pos/pseudorange`，导致 `geometry_residual` 恒为 0。
  - INS 残差简化：未建模地球自转（Coriolis 等）、未使用 `physics_utils.GravityModel` 的 `J2` 或 `ENU` 重力变化；缺失四元数动力学约束（`q̇ = 0.5·Ω(ω)·q`）。
  - 连续性 `dt` 写死 1.0，与真实 `timestamps` 不一致，削弱约束有效性。
- 表达与训练细节
  - 时间输入重复：观测中已有时间列（第 16 列），训练时又额外拼接 `t`，可能引入冗余/共线性。
  - `uncertainty` 头未用于异方差建模，数据损失未做不确定性加权。
  - 多任务权重固定，物理/数据损失难平衡，易欠拟合或过拟合。
  - 仅点态训练，`state_prev`/序列上下文缺失，`smoothness/continuity` 难发挥作用。
- 数值与尺度
  - 训练在 ECEF 全局尺度（或全局标准化）上进行，条件数偏大；未统一使用局部 ENU 与无量纲化策略。

**优先级改进清单（由快到深）**
1) 启用几何测距残差，接入卫星位置/伪距并补齐大气改正
2) 完善 INS 约束：加入四元数动力学与地球自转项，使用可变 `dt`
3) 坐标与尺度：训练在局部 ENU + 统一无量纲化，减少病态
4) 异方差数据项与自适应多任务权重（Uncertainty/GradNorm/SoftAdapt）
5) 时间表示与多尺度：为时间添加 Fourier features；分段多射（multi-shooting）/窗口课程
6) 观测扩展：加入伪距率/Doppler 残差（若可得）与弱形式（积分残差）
7) 优化调度：AdamW 预热 + L-BFGS 精修，RAR/困难样本挖掘

**详细设计与代码落点**
- 启用几何测距残差
  - 数据管道
    - 在 `ImprovedDataGenerator._package_training_data` 增加字段：
      - `pseudoranges`: 从每个轨迹的观测前 10 维抽取并级联。
      - `sat_positions`: 将每条轨迹选取的 10 颗卫星位置按时间堆叠为 `(N, 10, 3)`（必要时在生成时固定卫星选择顺序）。
    - 在 `tests/test_pinn_fixes.py::_create_dataloader` 中：把上述两个字段装入 batch，键名建议 `sat_pos`、`pseudorange`。
  - 训练
    - 在 `PINNTrainer.train_step` 调用 `compute_physics_loss` 时，传入 `sat_pos` 与 `pseudorange`（从 batch 取出）。
  - 物理模型
    - 在 `physics_constraints.geometry_residual` 中引入 `physics_utils.SagnacEffect`、`AtmosphericCorrection` 的对流层/电离层项（可开关）。

- 完善 INS 约束与时间步
  - 在 `physics_constraints`：
    - 新增 `quaternion_dynamics_residual(quat, quat_dot, gyro)`，实现 `q̇ = 0.5 * Ω(ω_b) * q` 约束；`Ω(ω)` 为角速度构造矩阵。
    - 在 `ins_dynamics_residual` 中：
      - 使用 `EarthRotation.skew_symmetric` 与 `PhysicsConstants.OMEGA_E` 加入地球自转相关项（如科里奥利/离心，在地面导航中影响有限但可作为弱约束）。
      - 重力：支持从 `physics_utils.GravityModel.gravity_ecef` 或简化 `gravity_enu` 选择；基于用户位置/纬度自适应，而非固定 `g0`。
  - 在 `PINNStateEstimator.compute_physics_loss`：
    - 接收 `dt` 或 `timestamps`，用相邻样本差得到逐样本 `dt`；连续性约束用真实 `dt` 替换写死值。
    - 若 batch 以序列形式提供，传入 `state_prev` 使连续性/平滑性生效（见“序列批处理”）。

- 坐标与尺度（局部 ENU + 无量纲化）
  - 训练数据改为在轨迹参考点的 ENU 下表示（位置/速度），并统一尺度：位置除以 `R0`（如 1 km），速度除以 `V0`（如 50 m/s）。
  - 在 `tests/test_pinn_fixes.py` 的数据准备中：用 `ENUCoordinateSystem` 对 `positions` 批量转换；在打包的 `normalization` 中记录尺度常数以便推理反归一化。

- 异方差数据项与自适应权重
  - 在 `PINNStateEstimator.forward` 已有 `uncertainty` 输出。建议在 `PINNTrainer.train_step` 中改用负对数似然（NLL）：
    - `L_data = 0.5 * ((y_pred - y_true)^2 / sigma^2 + log sigma^2)`（对位置/速度/姿态可分头加权）。
  - 多任务权重自动平衡：实现一种（即可）
    - 不确定性加权（对每个损失项引入可学习的 `log σ_i^2`）。
    - 或使用 `GradNorm/SoftAdapt` 动态调整 `lambda_*`（每若干步更新）。

- 时间表示与多尺度
  - 时间特征：在 `PINNStateEstimator` 输入端为 `t` 添加 Fourier features（如 6–16 个频率），增强周期/多尺度表达；避免在 `observations` 中重复时间列，保留“单一来源”的时间特征。
  - 序列批处理与多射：
    - Dataloader 以窗口（如 16/32 步）组成序列 batch，模型一次性前向得到 `state[:, seq, :]`，并将 `state_prev = state[:, :-1]` 注入连续性/速度平滑约束。
    - 长时段采用多射：将序列分段，段间对端点施加连续性软约束（已具雏形）。

- 观测扩展与弱形式（可选）
  - 若可获取卫星速度，加入伪距率/Doppler 残差，约束 `ρ̇ ≈ (v_sat - v_user)·u_LOS`。
  - 弱形式：以时间积分残差替代/增强点态残差，提升噪声鲁棒性（参考 VPINN/加权残差）。

- 优化与采样
  - 优化：保持 `AdamW` 预热，收敛后切换 `L-BFGS` 精修（仅网络权重，不更新 BatchNorm 统计）。
  - 采样：引入 RAR（Residual-based Adaptive Refinement）/困难样本挖掘，对高残差时间点加权或加密采样。

**实施步骤（建议顺序）**
1) 数据与接口
  - `improved_data_generator.py`：打包 `pseudoranges (N,10)`、`sat_positions (N,10,3)`。
  - `tests/test_pinn_fixes.py::_create_dataloader`：新增 batch 字段 `sat_pos`、`pseudorange`；支持序列窗口与 `state_prev`/`dt`。
  - 去重时间输入：从 18 维观测中移除“时间”列，改由独立 `t` + Fourier features 提供。
2) 物理约束增强
  - `physics_constraints.py`：
    - 新增 `quaternion_dynamics_residual`；
    - `ins_dynamics_residual`：可选地球自转项、位置相关重力；
    - `geometry_residual`：串入 `AtmosphericCorrection`；接口改用 batch 张量（支持 `(B, S, 3)`）。
3) 训练器与模型
  - `pinn_estimator.py`：
    - `compute_physics_loss` 接收 `sat_pos/pseudorange/state_prev/dt`；
    - 连续性用真实 `dt`；
    - `train_step` 改为 NLL（异方差）并加入多任务权重自适应（任选一种）；
    - 加入 Fourier time features；提供开关以回滚。
4) ENU 与无量纲化
  - 在测试/训练脚本中统一 ENU 表示与尺度常数；评估时反归一化。
5) 优化策略与采样
  - 训练后期切换 L-BFGS；
  - 加入基于残差的再采样或损失重加权。

**配置变更建议**
- `leo_nav_pinn/config/pinn_config.yaml`
  - `architecture.activation: "silu"`（与实现一致）
  - `loss_weights`：仅设初值，允许训练时自适应更新；新增 `use_uncertainty_weighting: true`、`use_gradnorm: false`。
  - `training`：新增 `use_lfbgs_refine: true`、`sequence_len: 32`、`window_overlap: 8`、`use_fourier_time: true`、`fourier_k: 8`。
  - `physics`：新增 `use_earth_rotation: true`、`gravity_model: "ecef_j2"|"enu_simple"`、`use_tropo: true`、`use_iono: true`。

**评测方案与验收指标**
- 对比对象（唯一）
  - 传统方法：EKF、紧耦合 PVT/误差状态卡尔曼（根据场景选择其一或二者）。
- 误差指标
  - 位置/速度 MAE/RMSE（米 / 米每秒）
  - 连续性违约率（端点误差超阈比率）
  - 伪距/伪距率残差分布
- 物理一致性
  - `dpos/dt` 与 `v` 一致性；`dvel/dt` 与 `a_n + g` 一致性
  - 四元数单位范数约束、姿态动力学残差
- 稳定性与泛化
  - 不同尺度（100m/500m/2km/5km）的误差曲线
  - GNSS outage/多路径场景的鲁棒性
- 训练行为
  - 各损失项的权重/梯度范数演化（验证自适应加权是否稳定）
  - RAR 抽样的残差热力图

**与参考工作的衔接**
- 2403.19736v1：
  - 使用可微 ODE 的做法在本系统中体现为对 `t` 的偏导与物理残差；可进一步采用“序列窗口 + 多射”降低长时漂移。
  - 两阶段路线：先用快速算子（可选 FNO/Orbit1d）或传统 EKF 给初值，再由 PINN 物理一致性细化（作为训练策略，不做与学习型模型的横向对比）。
- NeurIPS ML4PS 2023_233：
  - 时间域算子（如 FNO）的思路可用于生成先验/蒸馏教师信号，加强长窗口预测；不与其作为模型进行对比，仅作为辅助。

**里程碑与风险**
- 里程碑
  - M1（几何/INS/ENU）：启用几何残差、完善 INS、ENU 化与真实 `dt`，预计 2–3 天；
  - M2（异方差/自适应/四ier）：异方差数据项、自适应权重、Fourier 时间特征与序列 batch，预计 3–5 天；
  - M3（优化/采样/弱形式）：L-BFGS 精修、RAR、可选弱形式与 Doppler，预计 3–5 天。
- 风险与规避
  - 权重自适应不稳定：加入上下限与缓启，必要时回退到固定权重。
  - 几何残差噪声大：优先使用鲁棒损失（Huber/Student-t）并逐步增权（curriculum）。
  - 序列 batch 显存压力：采用分块/梯度累积，或将 `smoothness/continuity` 仅用于子采样点。

注：全流程仅与传统 EKF/紧耦合方法进行对比评估，不与以往模型（旧版 PINN、其他学习模型）进行比对或展示。

**快速对照（需改动的关键位置）**
- `src/pinn_models/pinn_estimator.py`
  - `forward`：添加 Fourier time features，避免重复时间输入；
  - `compute_physics_loss`：新增参数 `sat_pos, pseudorange, state_prev, dt`；连续性使用真实 `dt`；调用新增的姿态动力学约束；
  - `PINNTrainer.train_step`：改用 NLL（异方差）与自适应多任务权重；传入几何相关张量。
- `src/pinn_models/physics_constraints.py`
  - 新增 `quaternion_dynamics_residual`；
  - `ins_dynamics_residual`：引入地球自转项/重力模型选择；
  - `geometry_residual`：集成对流层/电离层改正与鲁棒损失。
- `src/utils/improved_data_generator.py`
  - 打包 `pseudoranges`、`sat_positions` 顶层字段；固定 10 颗卫星选择顺序。
- `tests/test_pinn_fixes.py`
  - `_create_dataloader`：加入 `sat_pos/pseudorange/state_prev/dt`；支持序列窗口化 batch；统一 ENU 与尺度。

如需，我可以按以上顺序逐步提交实现补丁与最小可复现实验脚本，并在 `results/` 下生成对比曲线与验证报告。
