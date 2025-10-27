# PINN完整流程脚本使用说明

## 概述

`pinn_full_pipeline.py` 是一个完整的PINN（Physics-Informed Neural Networks）LEO卫星导航系统，从数据生成到训练到推理的端到端实现。

## 功能特点

### 核心功能
- **数据生成**: 自动生成仿真的LEO卫星导航数据（GNSS观测、IMU数据、卫星位置）
- **模型训练**: 基于ODE-PINN的残差加速度学习，支持多窗口训练策略
- **推理评估**: 轨迹预测、精度分析和不确定度估计
- **结果可视化**: 训练过程、轨迹对比、误差分析的图表展示

### 技术特性
- **物理约束**: 基于动力学方程的物理损失函数
- **多窗口策略**: 滑动窗口训练提高时序建模能力
- **不确定度量化**: 预测方差估计，提供置信度信息
- **几何损失**: 基于伪距观测的鲁棒Huber损失

## 使用方法

### 基本运行
```bash
# 进入项目目录
cd /Users/mac/leo2

# 运行完整流程
python pinn_full_pipeline.py
```

### 自定义配置运行
```python
from pinn_full_pipeline import PINNPipeline

# 自定义配置
custom_config = {
    'device': 'cuda',  # 或 'cpu'
    'data': {
        'num_trajectories': 5,      # 轨迹数量
        'duration_hours': 1.0,      # 每条轨迹时长
        'gnss_rate': 1.0,          # GNSS采样率
        'noise_level': 0.05,       # 降低噪声
    },
    'training': {
        'epochs': 30,              # 增加训练轮次
        'learning_rate': 5e-4,     # 调整学习率
        'window_size': 20,         # 更大窗口
    }
}

# 创建并运行流程
pipeline = PINNPipeline(custom_config)
results = pipeline.run_full_pipeline()
```

## 脚本结构详解

### 1. 数据准备阶段 (`step1_data_preparation`)

**功能说明**:
- 生成多条仿真轨迹数据
- 创建GNSS伪距观测和IMU测量
- 模拟LEO卫星轨道位置

**关键代码**:
```python
# 数据生成器配置
generator = SimulationDataGenerator({
    'sampling_rate_gnss': 1.0,    # GNSS 1Hz采样
    'sampling_rate_imu': 100.0,   # IMU 100Hz采样
    'duration_hours': 0.5,        # 30分钟轨迹
    'noise_level': 0.1,           # 10%噪声水平
})

# 生成轨迹
traj_data = generator.generate_trajectory()
```

**输出数据格式**:
- `time_gnss`: GNSS时间戳 [T]
- `positions`: ECEF位置 [T, 3]
- `imu_data`: IMU数据 [T_imu, 6] (加速度+角速度)
- `observations`: 伪距观测 [T, num_sats]
- `sat_positions_seq`: 卫星位置 [T, num_sats, 3]

### 2. 模型初始化 (`step2_model_initialization`)

**功能说明**:
- 创建ODE-PINN神经网络模型
- 配置残差加速度网络架构
- 初始化训练器和优化器

**关键参数**:
```python
pinn_config = {
    'fourier_k': 4,               # Fourier时间特征维度
    'hidden_dim': 64,             # 隐藏层神经元数量
    'predict_var_head': False,    # 是否预测不确定度
    'geometry_delta': 50.0,       # Huber损失鲁棒参数
}
```

**网络架构**:
- 输入: 时间Fourier特征 + 几何上下文 (2k+7维)
- 隐藏层: 64维全连接层 + SiLU激活
- 输出: 3维残差加速度 (ENU坐标)

### 3. 模型训练 (`step3_model_training`)

**功能说明**:
- 多窗口滑动训练策略
- 内外循环优化机制
- 可选的LBFGS二阶优化

**训练流程**:
1. **外循环**: 更新神经网络参数
2. **内循环**: 优化每个窗口的初始状态
3. **损失函数**: 几何损失 + 连续性损失 + 正则化

**核心损失函数**:
```python
# 主要损失：伪距几何残差
loss_data = model.pseudorange_loss(r_pred, b_pred, sat_w, pr_w)

# 连续性损失：窗口间状态连续
loss_cont = F.mse_loss(r_pred[0], prev_end_r)

# 总损失
loss = loss_data + continuity_weight * loss_cont + bd_reg_weight * loss_bd
```

### 4. 推理评估 (`step4_inference_and_evaluation`)

**功能说明**:
- 轨迹预测和精度评估
- 残差加速度推理
- 不确定度量化

**评估指标**:
- **RMSE**: 均方根误差
- **MAE**: 平均绝对误差
- **最大误差**: 单点最大偏差

**推理过程**:
```python
# 轨迹预测（多窗口平均）
pred_positions = trainer.predict_trajectory(traj)

# 残差加速度推理（含不确定度）
pred_accel, pred_var = trainer.predict_residual_acc_with_var(traj)

# 精度计算
position_errors = np.linalg.norm(pred_positions - true_positions, axis=1)
rmse = np.sqrt(np.mean(position_errors**2))
```

### 5. 结果可视化 (`step5_visualization`)

**功能说明**:
- 训练损失曲线
- 轨迹对比图
- 误差时间序列
- 误差分布直方图

## 配置参数详解

### 数据配置 (`config['data']`)
```python
'data': {
    'num_trajectories': 3,        # 生成轨迹数量
    'gnss_rate': 1.0,            # GNSS采样率(Hz)
    'imu_rate': 100.0,           # IMU采样率(Hz)
    'duration_hours': 0.5,       # 轨迹时长(小时)
    'noise_level': 0.1,          # 传感器噪声水平
}
```

### 模型配置 (`config['model']`)
```python
'model': {
    'fourier_k': 4,              # Fourier特征数量
    'hidden_dim': 64,            # 隐藏层维度
    'predict_var_head': False,   # 是否预测方差
    'geometry_delta': 50.0,      # Huber损失参数(米)
    'geometry_scale': 1.0,       # 几何损失缩放
    'use_sagnac': False,         # Sagnac效应改正
    'rate_weight': 0.0,          # 伪距率损失权重
}
```

### 训练配置 (`config['training']`)
```python
'training': {
    'epochs': 15,                # 训练轮次
    'learning_rate': 1e-3,       # Adam学习率
    'window_size': 16,           # 滑动窗口大小
    'inner_steps': 3,            # 内循环优化步数
    'inner_lr': 1e-2,            # 内循环学习率
    'continuity_weight': 1.0,    # 连续性损失权重
    'bd_reg_weight': 1e-4,       # 钟差漂移正则化
    'use_pdop_weights': True,    # PDOP加权
    'use_lbfgs_refine': True,    # LBFGS精调
    'lbfgs_iters': 10,           # LBFGS迭代次数
}
```

## 输出结果

### 文件输出
```
output/pinn_demo_results/
├── raw_trajectories.json        # 原始轨迹数据信息
├── training_history.json        # 训练历史记录
├── pinn_model.pth              # 训练好的模型
├── inference_results.json      # 推理结果和精度指标
└── results_visualization.png   # 可视化图表
```

### 控制台输出示例
```
步骤1：数据准备和预处理
✓ 数据准备完成，共生成 3 条轨迹
  - GNSS采样率: 1.0 Hz
  - IMU采样率: 100.0 Hz
  - 轨迹时长: 0.5 小时

步骤2：PINN模型初始化
✓ PINN模型创建完成
  - 网络架构: 隐藏层维度 64
  - 总参数数量: 4,867
  - 可训练参数: 4,867

步骤3：模型训练
✓ 训练完成！
  - 总训练时间: 45.32 秒
  - 最终损失: 0.001234

步骤4：推理和结果评估
✓ 推理评估完成
  - 平均RMSE: 12.34 米
  - RMSE范围: 8.92 - 15.67 米
```

## 高级用法

### 1. 自定义物理模型
```python
# 启用Sagnac效应改正
config['model']['use_sagnac'] = True

# 添加伪距率约束
config['model']['rate_weight'] = 0.1
```

### 2. 调优训练策略
```python
# 更大窗口用于长期依赖
config['training']['window_size'] = 32

# 更多内循环步数提高精度
config['training']['inner_steps'] = 5

# 调整损失权重平衡
config['training']['continuity_weight'] = 2.0
```

### 3. 分步骤执行
```python
pipeline = PINNPipeline(config)

# 只执行特定步骤
trajectories = pipeline.step1_data_preparation()
pipeline.step2_model_initialization()
pipeline.step3_model_training(trajectories)
results = pipeline.step4_inference_and_evaluation(trajectories)
```

## 注意事项

1. **内存使用**: 大窗口和高采样率会增加内存需求
2. **训练时间**: GPU加速可显著提升训练速度
3. **数值稳定性**: 脚本已包含梯度裁剪和数值保护
4. **随机性**: 设置随机种子确保结果可重现

## 故障排除

### 常见问题
1. **CUDA内存不足**: 减小`window_size`或`batch_size`
2. **训练不收敛**: 降低学习率或增加训练轮次
3. **精度不理想**: 调整损失权重或增加网络容量

### 调试模式
```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

# 减小数据规模快速测试
config['data']['duration_hours'] = 0.1
config['training']['epochs'] = 5
```