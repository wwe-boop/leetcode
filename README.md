# PINN LEO卫星导航系统

基于物理信息神经网络（Physics-Informed Neural Networks, PINN）的LEO卫星导航定位系统，专为低轨卫星（如Starlink）导航应用设计。

## 🚀 快速开始

### 1. 快速测试（推荐先运行）
```bash
python pinn_quick_test.py
```
- 轻量级测试，运行时间 2-5 分钟
- 验证环境配置和基本功能
- 生成简单的结果可视化

### 2. 完整流程演示
```bash
python pinn_full_pipeline.py
```
- 完整的端到端流程
- 包含数据生成、训练、推理、评估
- 运行时间 5-15 分钟

### 3. 配置驱动运行（推荐）
```bash
# 使用默认配置
python pinn_main.py

# 使用自定义配置
python pinn_main.py --config config_pinn.json

# 特定场景测试
python pinn_main.py --scenario urban_canyon

# 快速测试模式
python pinn_main.py --quick-test
```

## 📁 文件结构

```
leo2/
├── pinn_full_pipeline.py      # 完整PINN流程脚本
├── pinn_quick_test.py          # 快速测试脚本
├── pinn_main.py                # 配置驱动主程序
├── config_pinn.json            # 配置文件模板
├── PINN_使用说明.md            # 详细使用说明
└── leo_nav_pinn/              # PINN核心模块
    ├── src/
    │   ├── pinn_models/        # PINN模型定义
    │   │   └── ode_pinn.py     # ODE-PINN核心实现
    │   └── utils/              # 工具模块
    │       ├── data_loader.py  # 数据加载器
    │       ├── coordinate_systems.py  # 坐标转换
    │       └── physics_utils.py       # 物理模型
    └── config/
        └── training_config.py  # 训练配置
```

## 🔧 系统特性

### 核心技术
- **ODE-PINN架构**: 基于常微分方程的物理约束神经网络
- **残差加速度学习**: 学习IMU测量中的未建模误差
- **多窗口训练**: 滑动窗口策略提高时序建模能力
- **几何损失函数**: 基于伪距观测的鲁棒Huber损失

### 物理约束
- **动力学方程**: r' = v, v' = a_meas - g + a_res(t)
- **观测方程**: 伪距 = ||r_sat - r_user|| + 钟差
- **Sagnac改正**: 相对论效应补偿（可选）
- **重力建模**: WGS84重力场模型

### 不确定度量化
- **预测方差**: 神经网络输出置信度估计
- **PDOP权重**: 基于几何稀释精度的时间权重
- **鲁棒训练**: Huber损失减少野值影响

## 📊 性能指标

### 测试结果（典型场景）
- **开阔环境**: RMSE < 5 米
- **城市峡谷**: RMSE < 15 米
- **GNSS中断**: 30秒内精度保持 < 20 米

### 计算性能
- **训练时间**: 15-50 轮次，5-20 分钟（GPU）
- **推理速度**: 实时处理 1Hz GNSS + 100Hz IMU
- **内存需求**: < 2GB（典型配置）

## ⚙️ 配置选项

### 数据配置
```json
"data": {
    "num_trajectories": 5,      // 训练轨迹数量
    "duration_hours": 1.0,      // 每条轨迹时长
    "gnss_rate": 1.0,          // GNSS采样率(Hz)
    "noise_level": 0.08        // 噪声水平
}
```

### 模型配置
```json
"model": {
    "fourier_k": 6,            // Fourier时间特征
    "hidden_dim": 128,         // 网络隐藏层维度
    "use_sagnac": true,        // Sagnac效应改正
    "predict_var_head": true   // 不确定度预测
}
```

### 训练配置
```json
"training": {
    "epochs": 50,              // 训练轮次
    "learning_rate": 1e-3,     // 学习率
    "window_size": 20,         // 滑动窗口大小
    "use_lbfgs_refine": true   // LBFGS精调
}
```

## 🎯 应用场景

### 预设场景
1. **urban_canyon**: 城市峡谷环境，多路径和遮挡
2. **open_sky**: 开阔天空，理想GNSS条件
3. **indoor_transition**: 室内外过渡，频繁GNSS中断

### 自定义场景
用户可在`config_pinn.json`中定义自己的测试场景，包括：
- GNSS可用性概率
- 多路径误差水平
- 传感器噪声特性
- 中断模式设置

## 📈 结果输出

### 自动生成文件
```
output/
├── training_history.json      # 训练过程记录
├── pinn_model.pth            # 训练完成的模型
├── inference_results.json    # 推理结果和精度
├── enhanced_evaluation_results.json  # 详细评估
└── results_visualization.png # 可视化图表
```

## 📊 增强可视化功能

系统现在提供四大类共16种图表类型，全面展示PINN训练和推理结果：

### 基础分析图表 (`basic_analysis.png`)
- **训练损失收敛曲线**: 包含趋势线分析
- **轨迹预测对比**: ENU坐标系下的起点/终点标注
- **位置误差时间序列**: 带±1σ置信区间
- **误差分布统计**: 包含RMSE、MAE、95%分位数线

### 高级分析图表 (`advanced_analysis.png`)
- **3D轨迹可视化**: 立体空间中的轨迹对比
- **残差加速度分析**: PINN学习的三轴残差加速度
- **误差累积分布函数**: 50%和95%分位数标注
- **不确定度分析**: PINN预测的置信度评估
- **轨迹间误差对比**: 多轨迹RMSE对比柱状图
- **速度误差分析**: 基于数值微分的速度精度

### 统计分析图表 (`statistical_analysis.png`)
- **误差箱线图**: 各轨迹误差分布的四分位数
- **误差热力图**: 时间窗口内的统计量变化
- **Q-Q图**: 误差正态性检验
- **自相关分析**: 误差的时间相关性
- **训练收敛性分析**: 移动平均和收敛趋势
- **精度指标雷达图**: 多维度归一化性能评估

### 专业分析图表 (`professional_analysis.png`)
- **伪距残差分析**: 各卫星的观测残差时间序列
- **卫星几何质量分析**: PDOP值变化和平均水平
- **收敛性分析**: 收敛时间和收敛率统计
- **频谱分析**: 位置误差的功率谱密度
- **模型复杂度分析**: 神经网络各层参数分布
- **性能指标总结**: RMSE、MAE、最大误差的均值±标准差

### 快速测试增强版 (`pinn_quick_test_enhanced_results.png`)
快速测试也升级为12合1的综合图表，包含：
- 训练损失曲线、轨迹对比、误差时间序列、误差分布
- 3D轨迹、累积分布、速度误差、收敛性分析
- 自相关分析、收敛趋势、雷达图、性能总结

## 🔍 故障排除

### 常见问题
1. **导入错误**: 确保在leo2目录下运行
2. **CUDA内存不足**: 减小window_size或使用CPU
3. **精度不理想**: 增加训练轮次或调整网络容量
4. **收敛问题**: 降低学习率或调整损失权重

### 调试建议
```bash
# 运行快速测试诊断问题
python pinn_quick_test.py

# 启用详细日志
python pinn_main.py --config config_pinn.json --verbose

# 使用最小配置测试
python pinn_main.py --quick-test
```

## 📚 技术文档

详细的技术说明请参考：
- `PINN_使用说明.md` - 完整使用指南
- `leo_nav_pinn/src/pinn_models/ode_pinn.py` - 核心算法实现
- `config_pinn.json` - 配置参数说明

## 🚗 开发路线图

### 已实现功能
- ✅ ODE-PINN核心算法
- ✅ 多窗口训练策略
- ✅ 不确定度量化
- ✅ 配置文件系统
- ✅ 可视化分析

### 计划功能
- 🔲 实时数据流处理
- 🔲 多传感器融合扩展
- 🔲 分布式训练支持
- 🔲 Web界面监控

## 📞 支持与反馈

如果您遇到问题或有改进建议，请：
1. 首先运行快速测试验证环境
2. 查阅使用说明文档
3. 检查配置文件设置
4. 提交详细的错误报告

---

**PINN LEO Navigation System** - 基于深度学习的下一代卫星导航技术