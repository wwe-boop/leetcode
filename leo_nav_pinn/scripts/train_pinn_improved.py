#!/usr/bin/env python3
"""
改进的PINN训练脚本
修复训练不稳定问题，添加完整的训练监控和模型保存功能
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import json
import time
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 导入模块
from leo_nav_pinn.src.pinn_models.pinn_estimator import PINNStateEstimator
from leo_nav_pinn.src.utils.improved_data_generator import ImprovedDataGenerator
from leo_nav_pinn.src.utils.coordinate_systems import ENUCoordinateSystem


class ImprovedPINNTrainer:
    """改进的PINN训练器"""

    def __init__(self, config: Dict):
        """
        初始化训练器

        Args:
            config: 训练配置字典
        """
        self.config = config
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')

        # 设置随机种子
        seed = config.get('seed', 42)
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # 设置日志
        self._setup_logging()

        # 训练历史记录
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'val_position_error': [],
            'data_loss': [],
            'physics_loss': [],
            'geometry_loss': [],
            'learning_rate': [],
            'grad_norm': [],
            'epoch_time': []
        }

        # 最佳模型追踪
        self.best_val_error = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0

        # 输出目录
        self.output_dir = Path(config.get('output_dir', project_root / 'results'))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"训练器初始化完成，使用设备: {self.device}")
        self.logger.info(f"输出目录: {self.output_dir}")

    def _setup_logging(self):
        """设置日志系统"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.output_dir / f"training_{timestamp}.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def generate_training_data(self) -> Tuple[Dict, Dict]:
        """
        生成训练和验证数据

        Returns:
            训练数据, 验证数据
        """
        self.logger.info("开始生成训练数据...")

        # 配置数据生成参数
        data_config = self.config.get('data', {})

        # 训练数据
        train_generator = ImprovedDataGenerator()
        np.random.seed(42)  # 固定种子确保可重复

        train_data = train_generator.generate_multi_scale_training_data(
            num_trajectories_per_scale=data_config.get('train_trajectories_per_scale', 8),
            scales=data_config.get('train_scales', [300, 800]),  # 较小的训练尺度
            duration=data_config.get('train_duration', 90),
            min_satellites=data_config.get('min_satellites', 4)
        )

        # 验证数据
        val_generator = ImprovedDataGenerator()
        np.random.seed(123)  # 不同种子确保数据独立

        val_data = val_generator.generate_multi_scale_training_data(
            num_trajectories_per_scale=data_config.get('val_trajectories_per_scale', 3),
            scales=data_config.get('val_scales', [400, 1000]),
            duration=data_config.get('val_duration', 60),
            min_satellites=data_config.get('min_satellites', 4)
        )

        # 应用训练数据的归一化参数到验证数据
        val_data = self._apply_normalization_to_validation(val_data, train_data['normalization'])

        self.logger.info(f"训练数据: {len(train_data['observations'])} 样本")
        self.logger.info(f"验证数据: {len(val_data['observations'])} 样本")

        return train_data, val_data

    def _apply_normalization_to_validation(self, val_data: Dict, train_normalization: Dict) -> Dict:
        """将训练数据的归一化参数应用到验证数据"""
        # 观测数据归一化
        obs_mean = train_normalization['obs_mean']
        obs_std = train_normalization['obs_std']
        val_data['observations'] = (val_data['observations'] - obs_mean) / obs_std

        # 位置数据归一化
        pos_mean = train_normalization['pos_mean']
        pos_std = train_normalization['pos_std']
        positions_gt = val_data['ground_truth'][:, 0:3]
        val_data['ground_truth'][:, 0:3] = (positions_gt - pos_mean) / pos_std

        # 速度归一化
        vel_std = train_normalization['vel_std']
        velocities_gt = val_data['ground_truth'][:, 3:6]
        val_data['ground_truth'][:, 3:6] = velocities_gt / (vel_std * 10)

        # 保存归一化参数
        val_data['normalization'] = train_normalization

        return val_data

    def create_model(self, train_data: Dict) -> nn.Module:
        """
        创建PINN模型

        Args:
            train_data: 训练数据，用于获取归一化参数

        Returns:
            PINN模型
        """
        self.logger.info("创建PINN模型...")

        # 模型配置
        model_config = self.config.get('model', {})
        model_config.update({
            'device': self.device,
            'normalization': train_data['normalization']  # 传入归一化参数
        })

        # 创建模型
        model = PINNStateEstimator(model_config).to(self.device)

        # 打印模型信息
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        self.logger.info(f"模型参数总数: {total_params:,}")
        self.logger.info(f"可训练参数: {trainable_params:,}")

        return model

    def create_dataloader(self, data: Dict, batch_size: int, shuffle: bool = True) -> List[Dict]:
        """
        创建数据加载器

        Args:
            data: 数据字典
            batch_size: 批大小
            shuffle: 是否打乱数据

        Returns:
            批次数据列表
        """
        dataset = []
        num_samples = len(data['observations'])

        for i in range(num_samples):
            # 观测数据（18维 + 30维卫星位置展平）
            obs18 = data['observations'][i]  # 18维观测

            # 卫星位置处理
            sat_pos = data.get('sat_positions', None)
            if sat_pos is not None and len(sat_pos) > i:
                sat_flat = sat_pos[i].reshape(-1) / 1e7  # 归一化卫星位置
            else:
                sat_flat = np.zeros(30)  # 占位符

            # 合并观测数据
            full_obs = np.concatenate([obs18, sat_flat], axis=0)

            dataset.append({
                'observations': torch.tensor(full_obs, dtype=torch.float32),
                'ground_truth': torch.tensor(data['ground_truth'][i], dtype=torch.float32),
                'timestamp': torch.tensor(data['timestamps'][i], dtype=torch.float32),
                'imu_data': torch.tensor(data['imu_data'][i], dtype=torch.float32),
                'pseudorange': torch.tensor(
                    data.get('pseudoranges', np.zeros((num_samples, 10)))[i],
                    dtype=torch.float32
                ),
                'sat_pos': torch.tensor(
                    data.get('sat_positions', np.zeros((num_samples, 10, 3)))[i],
                    dtype=torch.float32
                )
            })

        # 打乱数据
        if shuffle:
            indices = np.random.permutation(len(dataset))
            dataset = [dataset[i] for i in indices]

        # 创建批次
        batches = []
        for i in range(0, len(dataset), batch_size):
            batch_items = dataset[i:i+batch_size]

            batch = {
                'observations': torch.stack([item['observations'] for item in batch_items]),
                'ground_truth': torch.stack([item['ground_truth'] for item in batch_items]),
                'timestamp': torch.stack([item['timestamp'] for item in batch_items]),
                'imu_data': torch.stack([item['imu_data'] for item in batch_items]),
                'pseudorange': torch.stack([item['pseudorange'] for item in batch_items]),
                'sat_pos': torch.stack([item['sat_pos'] for item in batch_items])
            }

            batches.append(batch)

        return batches

    def compute_loss(self, model: nn.Module, batch: Dict) -> Dict:
        """
        计算损失函数

        Args:
            model: PINN模型
            batch: 批次数据

        Returns:
            损失字典
        """
        observations = batch['observations'].to(self.device)
        ground_truth = batch['ground_truth'].to(self.device)
        timestamps = batch['timestamp'].to(self.device)

        # 前向传播
        state_pred, uncertainty = model(observations, timestamps)

        # 数据损失（Huber损失，更鲁棒）
        data_loss = nn.SmoothL1Loss()(state_pred, ground_truth)

        # 物理损失（降低权重，避免数值不稳定）
        physics_loss = torch.tensor(0.0, device=self.device)
        geometry_loss = torch.tensor(0.0, device=self.device)

        try:
            # 几何约束损失
            if hasattr(model, 'physics') and model.lambda_geometry > 0:
                pseudorange = batch['pseudorange'].to(self.device)
                sat_pos = batch['sat_pos'].to(self.device)

                # 提取位置预测（前3维）
                pos_pred = state_pred[:, :3]

                # 计算几何约束损失（使用较小的权重）
                geometry_loss = model.physics.geometry_constraint_loss(
                    pos_pred, pseudorange, sat_pos
                ) * 0.001  # 大幅降低几何损失权重

        except Exception as e:
            self.logger.warning(f"物理损失计算失败: {e}")
            geometry_loss = torch.tensor(0.0, device=self.device)

        # 总损失
        total_loss = (
            model.lambda_data * data_loss +
            model.lambda_geometry * geometry_loss
        )

        # 检查损失有效性
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            self.logger.warning("检测到无效损失值，使用纯数据损失")
            total_loss = data_loss
            geometry_loss = torch.tensor(0.0, device=self.device)

        return {
            'total_loss': total_loss,
            'data_loss': data_loss,
            'physics_loss': physics_loss,
            'geometry_loss': geometry_loss
        }

    def train_epoch(self, model: nn.Module, optimizer: optim.Optimizer,
                   train_loader: List[Dict], scaler: Optional = None) -> Dict:
        """
        训练一个epoch

        Args:
            model: PINN模型
            optimizer: 优化器
            train_loader: 训练数据加载器
            scaler: 混合精度训练的缩放器

        Returns:
            训练指标字典
        """
        model.train()
        total_losses = {
            'total_loss': 0.0,
            'data_loss': 0.0,
            'physics_loss': 0.0,
            'geometry_loss': 0.0
        }

        num_batches = len(train_loader)
        grad_norms = []

        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()

            try:
                if scaler is not None:
                    # 混合精度训练
                    with torch.cuda.amp.autocast():
                        losses = self.compute_loss(model, batch)

                    scaler.scale(losses['total_loss']).backward()

                    # 梯度裁剪
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    grad_norms.append(grad_norm.item())

                    scaler.step(optimizer)
                    scaler.update()
                else:
                    # 普通精度训练
                    losses = self.compute_loss(model, batch)
                    losses['total_loss'].backward()

                    # 梯度裁剪
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    grad_norms.append(grad_norm.item())

                    optimizer.step()

                # 累积损失
                for key in total_losses:
                    total_losses[key] += losses[key].item()

            except Exception as e:
                self.logger.error(f"批次 {batch_idx} 训练失败: {e}")
                continue

        # 平均损失
        for key in total_losses:
            total_losses[key] /= num_batches

        total_losses['grad_norm'] = np.mean(grad_norms) if grad_norms else 0.0

        return total_losses

    def evaluate(self, model: nn.Module, val_loader: List[Dict]) -> Dict:
        """
        评估模型

        Args:
            model: PINN模型
            val_loader: 验证数据加载器

        Returns:
            评估指标字典
        """
        model.eval()
        total_losses = {
            'total_loss': 0.0,
            'data_loss': 0.0,
            'physics_loss': 0.0,
            'geometry_loss': 0.0
        }

        position_errors = []
        num_batches = len(val_loader)

        with torch.no_grad():
            for batch in val_loader:
                try:
                    losses = self.compute_loss(model, batch)

                    # 累积损失
                    for key in total_losses:
                        total_losses[key] += losses[key].item()

                    # 计算位置误差
                    observations = batch['observations'].to(self.device)
                    ground_truth = batch['ground_truth'].to(self.device)
                    timestamps = batch['timestamp'].to(self.device)

                    state_pred, _ = model(observations, timestamps)

                    # 位置误差（前3维）
                    pos_pred = state_pred[:, :3]
                    pos_true = ground_truth[:, :3]
                    pos_error = torch.norm(pos_pred - pos_true, dim=1)
                    position_errors.extend(pos_error.cpu().numpy())

                except Exception as e:
                    self.logger.warning(f"验证批次处理失败: {e}")
                    continue

        # 平均损失
        for key in total_losses:
            total_losses[key] /= num_batches

        # 位置误差统计
        if position_errors:
            position_errors = np.array(position_errors)
            total_losses.update({
                'position_error_mean': np.mean(position_errors),
                'position_error_std': np.std(position_errors),
                'position_error_max': np.max(position_errors)
            })
        else:
            total_losses.update({
                'position_error_mean': float('inf'),
                'position_error_std': 0.0,
                'position_error_max': float('inf')
            })

        return total_losses

    def save_model(self, model: nn.Module, optimizer: optim.Optimizer, epoch: int,
                   val_error: float, is_best: bool = False):
        """
        保存模型

        Args:
            model: PINN模型
            optimizer: 优化器
            epoch: 当前epoch
            val_error: 验证误差
            is_best: 是否为最佳模型
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_error': val_error,
            'config': self.config,
            'training_history': self.training_history
        }

        # 保存当前检查点
        checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)

        # 保存最佳模型
        if is_best:
            best_path = self.output_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            self.logger.info(f"保存最佳模型: {best_path}")

        # 保存最新模型
        latest_path = self.output_dir / "latest_model.pth"
        torch.save(checkpoint, latest_path)

    def load_model(self, model: nn.Module, optimizer: optim.Optimizer,
                   checkpoint_path: str) -> int:
        """
        加载模型

        Args:
            model: PINN模型
            optimizer: 优化器
            checkpoint_path: 检查点路径

        Returns:
            加载的epoch数
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        epoch = checkpoint['epoch']
        val_error = checkpoint['val_error']

        if 'training_history' in checkpoint:
            self.training_history = checkpoint['training_history']

        self.logger.info(f"加载模型检查点: epoch {epoch}, 验证误差: {val_error:.4f}")

        return epoch

    def plot_training_history(self):
        """绘制训练历史"""
        if not self.training_history['train_loss']:
            return

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        epochs = range(1, len(self.training_history['train_loss']) + 1)

        # 损失曲线
        axes[0, 0].plot(epochs, self.training_history['train_loss'], label='Train Loss')
        axes[0, 0].plot(epochs, self.training_history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Total Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # 位置误差
        axes[0, 1].plot(epochs, self.training_history['val_position_error'])
        axes[0, 1].set_title('Validation Position Error')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Error (m)')
        axes[0, 1].grid(True)

        # 分解损失
        axes[0, 2].plot(epochs, self.training_history['data_loss'], label='Data Loss')
        axes[0, 2].plot(epochs, self.training_history['physics_loss'], label='Physics Loss')
        axes[0, 2].plot(epochs, self.training_history['geometry_loss'], label='Geometry Loss')
        axes[0, 2].set_title('Loss Components')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].legend()
        axes[0, 2].grid(True)

        # 学习率
        axes[1, 0].plot(epochs, self.training_history['learning_rate'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('LR')
        axes[1, 0].grid(True)

        # 梯度范数
        axes[1, 1].plot(epochs, self.training_history['grad_norm'])
        axes[1, 1].set_title('Gradient Norm')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Norm')
        axes[1, 1].grid(True)

        # 训练时间
        axes[1, 2].plot(epochs, self.training_history['epoch_time'])
        axes[1, 2].set_title('Epoch Time')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Time (s)')
        axes[1, 2].grid(True)

        plt.tight_layout()
        plot_path = self.output_dir / "training_history.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        self.logger.info(f"训练历史图表已保存: {plot_path}")

    def train(self, resume_from: Optional[str] = None) -> Dict:
        """
        完整训练流程

        Args:
            resume_from: 恢复训练的检查点路径

        Returns:
            训练结果字典
        """
        self.logger.info("开始PINN训练流程...")

        # 生成数据
        train_data, val_data = self.generate_training_data()

        # 创建模型
        model = self.create_model(train_data)

        # 创建优化器
        optimizer_config = self.config.get('optimizer', {})
        optimizer = optim.AdamW(
            model.parameters(),
            lr=optimizer_config.get('learning_rate', 1e-4),  # 降低学习率
            weight_decay=optimizer_config.get('weight_decay', 1e-5),
            betas=(0.9, 0.999),
            eps=1e-8
        )

        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.7,
            patience=5,
            min_lr=1e-7,
            verbose=True
        )

        # 混合精度训练
        use_amp = self.config.get('use_amp', True) and torch.cuda.is_available()
        scaler = torch.cuda.amp.GradScaler() if use_amp else None

        # 恢复训练
        start_epoch = 0
        if resume_from:
            start_epoch = self.load_model(model, optimizer, resume_from)

        # 创建数据加载器
        batch_size = self.config.get('batch_size', 16)  # 降低批大小
        train_loader = self.create_dataloader(train_data, batch_size, shuffle=True)
        val_loader = self.create_dataloader(val_data, batch_size, shuffle=False)

        # 训练参数
        max_epochs = self.config.get('max_epochs', 100)
        patience = self.config.get('patience', 15)

        self.logger.info(f"训练配置:")
        self.logger.info(f"  - 最大epochs: {max_epochs}")
        self.logger.info(f"  - 批大小: {batch_size}")
        self.logger.info(f"  - 早停patience: {patience}")
        self.logger.info(f"  - 混合精度: {use_amp}")

        # 训练循环
        for epoch in range(start_epoch, max_epochs):
            epoch_start_time = time.time()

            # 训练
            train_metrics = self.train_epoch(model, optimizer, train_loader, scaler)

            # 验证
            val_metrics = self.evaluate(model, val_loader)

            # 更新学习率
            scheduler.step(val_metrics['position_error_mean'])
            current_lr = optimizer.param_groups[0]['lr']

            epoch_time = time.time() - epoch_start_time

            # 记录历史
            self.training_history['train_loss'].append(train_metrics['total_loss'])
            self.training_history['val_loss'].append(val_metrics['total_loss'])
            self.training_history['val_position_error'].append(val_metrics['position_error_mean'])
            self.training_history['data_loss'].append(train_metrics['data_loss'])
            self.training_history['physics_loss'].append(train_metrics['physics_loss'])
            self.training_history['geometry_loss'].append(train_metrics['geometry_loss'])
            self.training_history['learning_rate'].append(current_lr)
            self.training_history['grad_norm'].append(train_metrics['grad_norm'])
            self.training_history['epoch_time'].append(epoch_time)

            # 打印进度
            if epoch % 5 == 0 or epoch < 10:
                self.logger.info(
                    f"Epoch {epoch:3d}/{max_epochs}: "
                    f"Train Loss: {train_metrics['total_loss']:.6f}, "
                    f"Val Loss: {val_metrics['total_loss']:.6f}, "
                    f"Val Error: {val_metrics['position_error_mean']:.2f}m, "
                    f"LR: {current_lr:.2e}, "
                    f"Time: {epoch_time:.2f}s"
                )

            # 保存模型
            val_error = val_metrics['position_error_mean']
            is_best = val_error < self.best_val_error

            if is_best:
                self.best_val_error = val_error
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # 每10个epoch或最佳模型时保存
            if epoch % 10 == 0 or is_best:
                self.save_model(model, optimizer, epoch, val_error, is_best)

            # 早停检查
            if self.patience_counter >= patience:
                self.logger.info(f"早停于epoch {epoch}，最佳验证误差: {self.best_val_error:.2f}m")
                break

        # 保存训练历史图表
        self.plot_training_history()

        # 保存训练报告
        self._save_training_report(model, train_data, val_data)

        self.logger.info(f"训练完成！最佳验证误差: {self.best_val_error:.2f}m (epoch {self.best_epoch})")

        return {
            'best_val_error': self.best_val_error,
            'best_epoch': self.best_epoch,
            'training_history': self.training_history
        }

    def _save_training_report(self, model: nn.Module, train_data: Dict, val_data: Dict):
        """保存训练报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        report = {
            'timestamp': timestamp,
            'config': self.config,
            'model_info': {
                'total_params': sum(p.numel() for p in model.parameters()),
                'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad)
            },
            'data_info': {
                'train_samples': len(train_data['observations']),
                'val_samples': len(val_data['observations']),
                'train_scales': train_data.get('scales', []),
                'val_scales': val_data.get('scales', [])
            },
            'training_results': {
                'best_val_error': self.best_val_error,
                'best_epoch': self.best_epoch,
                'total_epochs': len(self.training_history['train_loss']),
                'final_train_loss': self.training_history['train_loss'][-1] if self.training_history['train_loss'] else None,
                'final_val_loss': self.training_history['val_loss'][-1] if self.training_history['val_loss'] else None
            },
            'training_history': self.training_history
        }

        report_file = self.output_dir / f"training_report_{timestamp}.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)

        self.logger.info(f"训练报告已保存: {report_file}")


def get_default_config() -> Dict:
    """获取默认训练配置"""
    return {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'seed': 42,
        'output_dir': str(project_root / 'results'),

        # 数据配置
        'data': {
            'train_trajectories_per_scale': 8,
            'val_trajectories_per_scale': 3,
            'train_scales': [200, 600],  # 较小的训练尺度
            'val_scales': [300, 800],
            'train_duration': 120,
            'val_duration': 90,
            'min_satellites': 4
        },

        # 模型配置
        'model': {
            'input_dim': 48,  # 18维观测 + 30维卫星位置
            'hidden_dim': 64,  # 降低网络规模
            'output_dim': 10,
            'num_layers': 3,   # 减少层数
            'dropout_rate': 0.15,

            # 损失权重（重新平衡）
            'lambda_data': 1.0,
            'lambda_physics': 0.01,     # 大幅降低
            'lambda_geometry': 0.005,   # 大幅降低
            'lambda_ins': 0.0,          # 关闭
            'lambda_continuity': 0.002, # 大幅降低
            'lambda_smoothness': 0.001, # 大幅降低

            # 物理约束配置
            'physics': {
                'use_tropo': False,
                'use_iono': False,
                'use_sagnac': False,
                'use_robust_geometry': True,
                'geometry_delta': 10.0,  # 降低阈值
                'geometry_scale': 1e6    # 降低缩放
            }
        },

        # 优化器配置
        'optimizer': {
            'learning_rate': 5e-5,  # 更保守的学习率
            'weight_decay': 1e-4
        },

        # 训练配置
        'max_epochs': 200,
        'batch_size': 8,    # 更小的批大小
        'patience': 20,
        'use_amp': True
    }


def main():
    """主函数"""
    print("=" * 60)
    print("改进的PINN训练脚本")
    print("=" * 60)

    # 获取配置
    config = get_default_config()

    # 创建训练器
    trainer = ImprovedPINNTrainer(config)

    # 开始训练
    try:
        results = trainer.train()
        print(f"\n训练成功完成！最佳验证误差: {results['best_val_error']:.2f}m")
        return results
    except Exception as e:
        trainer.logger.error(f"训练失败: {e}")
        raise


if __name__ == "__main__":
    main()