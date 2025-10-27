"""
PINN训练配置文件
用户可以修改此文件来自定义训练参数
"""

import os
from pathlib import Path

# 项目根目录
project_root = Path(__file__).parent.parent.parent

def get_training_config():
    """获取训练配置"""
    return {
        # 基础设置
        'device': 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu',
        'seed': int(os.environ.get('SEED', 42)),
        'output_dir': str(project_root / 'results'),

        # 数据生成配置
        'data': {
            'train_trajectories_per_scale': 6,  # 每个尺度的训练轨迹数
            'val_trajectories_per_scale': 2,    # 每个尺度的验证轨迹数
            'train_scales': [300, 700],         # 训练尺度范围(米)
            'val_scales': [400, 900],           # 验证尺度范围(米)
            'train_duration': 90,               # 训练轨迹时长(秒)
            'val_duration': 60,                 # 验证轨迹时长(秒)
            'min_satellites': 4                 # 最少卫星数
        },

        # 模型架构配置
        'model': {
            'input_dim': 48,        # 输入维度: 18观测 + 30卫星位置
            'hidden_dim': 64,       # 隐藏层维度
            'output_dim': 10,       # 输出维度: 3位置 + 3速度 + 4四元数
            'num_layers': 3,        # 网络层数
            'dropout_rate': 0.15,   # Dropout比率

            # 损失函数权重 (关键参数，需要仔细调节)
            'lambda_data': 1.0,           # 数据损失权重
            'lambda_physics': 0.01,       # 物理损失权重(降低避免不稳定)
            'lambda_geometry': 0.005,     # 几何约束权重(降低避免不稳定)
            'lambda_ins': 0.0,            # 惯导约束权重(暂时关闭)
            'lambda_continuity': 0.002,   # 连续性约束权重
            'lambda_smoothness': 0.001,   # 平滑性约束权重

            # 物理约束配置
            'physics': {
                'use_tropo': False,             # 对流层延迟修正
                'use_iono': False,              # 电离层延迟修正
                'use_sagnac': False,            # 萨格纳克效应修正
                'use_robust_geometry': True,    # 鲁棒几何约束
                'geometry_delta': 5.0,          # 几何Huber损失阈值
                'geometry_scale': 1e6           # 几何约束缩放因子
            }
        },

        # 优化器配置
        'optimizer': {
            'learning_rate': 3e-5,      # 学习率(较保守)
            'weight_decay': 1e-4,       # 权重衰减
            'betas': (0.9, 0.999),      # Adam参数
            'eps': 1e-8                 # 数值稳定性参数
        },

        # 训练配置
        'max_epochs': 150,              # 最大训练轮数
        'batch_size': 6,                # 批大小(较小避免内存问题)
        'patience': 15,                 # 早停patience
        'use_amp': True,                # 混合精度训练
        'grad_clip_norm': 1.0,          # 梯度裁剪阈值

        # 学习率调度器配置
        'scheduler': {
            'mode': 'min',              # 监控验证损失最小值
            'factor': 0.7,              # 学习率衰减因子
            'patience': 5,              # 调度器patience
            'min_lr': 1e-7              # 最小学习率
        }
    }

def get_debug_config():
    """获取调试配置(快速测试用)"""
    config = get_training_config()

    # 调试时使用更小的数据集和更少的epoch
    config['data'].update({
        'train_trajectories_per_scale': 2,
        'val_trajectories_per_scale': 1,
        'train_duration': 30,
        'val_duration': 20
    })

    config.update({
        'max_epochs': 20,
        'batch_size': 4
    })

    return config

def get_large_scale_config():
    """获取大规模训练配置"""
    config = get_training_config()

    # 大规模训练配置
    config['data'].update({
        'train_trajectories_per_scale': 12,
        'val_trajectories_per_scale': 4,
        'train_scales': [200, 500, 1000],   # 多尺度训练
        'val_scales': [300, 700, 1200],
        'train_duration': 150,
        'val_duration': 90
    })

    config['model'].update({
        'hidden_dim': 128,          # 更大的网络
        'num_layers': 4
    })

    config.update({
        'max_epochs': 300,
        'batch_size': 12,
        'patience': 25
    })

    return config

# 环境变量控制配置选择
def get_config():
    """根据环境变量选择配置"""
    config_type = os.environ.get('TRAIN_CONFIG', 'default')

    if config_type == 'debug':
        return get_debug_config()
    elif config_type == 'large':
        return get_large_scale_config()
    else:
        return get_training_config()