#!/usr/bin/env python3
"""
PINN训练启动脚本
简化训练流程，提供多种启动选项
"""

import sys
import os
import argparse
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from leo_nav_pinn.config.training_config import get_config, get_debug_config, get_large_scale_config
from leo_nav_pinn.scripts.train_pinn_improved import ImprovedPINNTrainer


def main():
    parser = argparse.ArgumentParser(description='PINN模型训练')

    parser.add_argument('--config', type=str, default='default',
                       choices=['default', 'debug', 'large'],
                       help='训练配置类型')

    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')

    parser.add_argument('--epochs', type=int, default=None,
                       help='最大训练轮数(覆盖配置文件)')

    parser.add_argument('--batch-size', type=int, default=None,
                       help='批大小(覆盖配置文件)')

    parser.add_argument('--lr', type=float, default=None,
                       help='学习率(覆盖配置文件)')

    parser.add_argument('--output-dir', type=str, default=None,
                       help='输出目录(覆盖配置文件)')

    parser.add_argument('--gpu', type=str, default=None,
                       help='指定GPU设备(如: 0,1)')

    args = parser.parse_args()

    # 设置GPU
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # 获取配置
    if args.config == 'debug':
        config = get_debug_config()
    elif args.config == 'large':
        config = get_large_scale_config()
    else:
        config = get_config()

    # 覆盖命令行参数
    if args.epochs is not None:
        config['max_epochs'] = args.epochs

    if args.batch_size is not None:
        config['batch_size'] = args.batch_size

    if args.lr is not None:
        config['optimizer']['learning_rate'] = args.lr

    if args.output_dir is not None:
        config['output_dir'] = args.output_dir

    # 打印配置信息
    print("=" * 60)
    print("PINN模型训练")
    print("=" * 60)
    print(f"配置类型: {args.config}")
    print(f"设备: {config.get('device', 'auto')}")
    print(f"最大epochs: {config['max_epochs']}")
    print(f"批大小: {config['batch_size']}")
    print(f"学习率: {config['optimizer']['learning_rate']}")
    print(f"输出目录: {config['output_dir']}")
    if args.resume:
        print(f"恢复训练: {args.resume}")
    print("=" * 60)

    # 创建训练器并开始训练
    try:
        trainer = ImprovedPINNTrainer(config)
        results = trainer.train(resume_from=args.resume)

        print("\n" + "=" * 60)
        print("训练完成!")
        print(f"最佳验证误差: {results['best_val_error']:.2f}m")
        print(f"最佳epoch: {results['best_epoch']}")
        print(f"输出目录: {config['output_dir']}")
        print("=" * 60)

        return results

    except KeyboardInterrupt:
        print("\n训练被用户中断!")
        return None

    except Exception as e:
        print(f"\n训练失败: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()