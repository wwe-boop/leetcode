"""
使用真实TLE数据训练和对比PINN V3模型（全程ECEF，保持归一化训练）

要点（方案A：全ECEF，最小改动）：
- 不进行 ECEF→ENU 转换；训练输入与标签均使用“归一化的 ECEF/速度/姿态”。
- 评估与打印的“米级误差”通过 DataNormalizer 对位置反归一化后计算。
- EKF 基线在米单位的 ECEF 上运行（简化模型，仅作参考）。
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import json
import matplotlib.pyplot as plt

from src.pinn_models.pinn_estimator import PINNStateEstimator
from src.traditional.ekf_estimator import EKFStateEstimator
from src.utils.training_data_generator import TrainingDataGenerator
from src.utils.data_normalizer import DataNormalizer


class ImprovedPINNTrainer:
    """改进的PINN训练器"""
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-3),
            weight_decay=config.get('weight_decay', 1e-5)
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('num_epochs', 100),
            eta_min=config.get('min_lr', 1e-6)
        )
        
        self.device = config.get('device', 'cpu')
        self.model.to(self.device)
        
        self.enu_system = None
        self.real_error_history = []
        self.best_real_error = float('inf')
        self.best_model_state = None
        # 归一化器：用于将预测与真值反归一化后计算米单位误差
        self.normalizer = DataNormalizer()
    
    def set_enu_system(self, enu_system):
        self.enu_system = enu_system
    
    def compute_real_error_meters(self, pred, true):
        """将归一化位置反归一化到米后，计算平均欧氏误差（m）。"""
        pred_m = self.normalizer.denormalize_position_torch(pred)
        true_m = self.normalizer.denormalize_position_torch(true)
        error_m = torch.norm(pred_m - true_m, dim=-1).mean()
        return error_m.item()
    
    def train_step(self, observations, ground_truth, time):
        self.model.train()
        
        observations = observations.to(self.device)
        ground_truth = ground_truth.to(self.device)
        time = time.to(self.device).requires_grad_(True)
        
        state_pred, uncertainty = self.model(observations, time)
        
        pos_loss = F.huber_loss(state_pred[..., :3], ground_truth[..., :3], delta=1.0)
        vel_loss = F.huber_loss(state_pred[..., 3:6], ground_truth[..., 3:6], delta=0.1)
        att_loss = F.huber_loss(state_pred[..., 6:9], ground_truth[..., 6:9], delta=0.01)
        
        data_loss = pos_loss + 0.1 * vel_loss + 0.01 * att_loss
        
        physics_losses = self.model.compute_physics_loss(state_pred, observations, time)
        physics_loss = physics_losses['total_physics']
        
        lambda_data = self.config.get('lambda_data', 1.0)
        lambda_physics = self.config.get('lambda_physics', 0.5)
        
        total_loss = lambda_data * data_loss + lambda_physics * physics_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.get('grad_clip', 1.0))
        self.optimizer.step()
        
        return {
            'total_loss': total_loss.item(),
            'data_loss': data_loss.item(),
            'pos_loss': pos_loss.item(),
            'physics_loss': physics_loss.item()
        }
    
    def evaluate(self, val_loader):
        self.model.eval()
        
        val_losses = []
        real_errors = []
        
        with torch.no_grad():
            for batch in val_loader:
                observations = batch['observations'].to(self.device)
                ground_truth = batch['ground_truth'].to(self.device)
                time = batch['time'].to(self.device)
                
                state_pred, _ = self.model(observations, time)
                
                loss = F.mse_loss(state_pred, ground_truth)
                val_losses.append(loss.item())
                
                real_error = self.compute_real_error_meters(state_pred[..., :3], ground_truth[..., :3])
                real_errors.append(real_error)
        
        return np.mean(val_losses), np.mean(real_errors)
    
    def train_epoch(self, train_loader, val_loader=None):
        train_losses = []
        for batch in train_loader:
            loss_dict = self.train_step(batch['observations'], batch['ground_truth'], batch['time'])
            train_losses.append(loss_dict)
        
        avg_train_loss = {k: np.mean([d[k] for d in train_losses]) for k in train_losses[0].keys()}
        
        metrics = {'train': avg_train_loss}
        
        if val_loader is not None:
            val_loss, val_error = self.evaluate(val_loader)
            metrics['val_loss'] = val_loss
            metrics['val_error_m'] = val_error
            
            if val_error < self.best_real_error:
                self.best_real_error = val_error
                self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            
            self.real_error_history.append(val_error)
        
        self.scheduler.step()
        metrics['lr'] = self.scheduler.get_last_lr()[0]
        
        return metrics
    
    def should_early_stop(self, patience=15):
        if len(self.real_error_history) < patience:
            return False
        recent = self.real_error_history[-patience:]
        best = min(self.real_error_history)
        return min(recent) > best * 1.05
    
    def load_best_model(self):
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"✓ 加载最佳模型 (误差: {self.best_real_error:.2f}m)")


# 取消 ENU 转换：直接使用归一化的 ECEF/速度/姿态


def create_dataloader(trajectories, batch_size=16, shuffle=True):
    """创建数据加载器"""
    num_traj = len(trajectories)
    indices = np.arange(num_traj)
    
    if shuffle:
        np.random.shuffle(indices)
    
    for i in range(0, num_traj, batch_size):
        batch_indices = indices[i:min(i+batch_size, num_traj)]
        
        batch_obs = []
        batch_gt = []
        batch_time = []
        
        for idx in batch_indices:
            traj = trajectories[idx]
            # 兼容不同时间键：优先使用生成器的 'time_gnss'
            time_seq = traj.get('time_gnss', traj.get('timestamps', np.arange(len(traj['positions']))))
            t_idx = np.random.randint(0, len(time_seq))

            obs = traj['observations'][t_idx]
            gt = np.concatenate([
                traj['positions'][t_idx],
                traj['velocities'][t_idx],
                traj['attitudes'][t_idx]
            ])
            t = time_seq[t_idx:t_idx+1]
            
            batch_obs.append(obs)
            batch_gt.append(gt)
            batch_time.append(t)
        
        yield {
            'observations': torch.from_numpy(np.array(batch_obs)).float(),
            'ground_truth': torch.from_numpy(np.array(batch_gt)).float(),
            'time': torch.from_numpy(np.array(batch_time)).float()
        }


def test_ekf(trajectories, normalizer):
    """测试EKF性能（在米单位ECEF上运行，简化模型，仅参考）"""
    print("\n测试EKF...")

    ekf_config = {}
    ekf = EKFStateEstimator(ekf_config)

    errors = []
    num_samples = 0

    for traj_idx, traj in enumerate(trajectories):
        # 反归一化到米/弧度
        pos_m = normalizer.denormalize_position(traj['positions'])
        vel_mps = normalizer.denormalize_velocity(traj['velocities'])
        att_rad = normalizer.denormalize_attitude(traj['attitudes'])
        # 重置EKF状态
        ekf.x = np.zeros(15)
        ekf.P = np.eye(15) * 100.0

        # 初始化状态
        if len(pos_m) > 0:
            ekf.x[:3] = pos_m[0]
            ekf.x[3:6] = vel_mps[0]
            ekf.x[6:9] = att_rad[0]

        time_seq = traj.get('time_gnss', traj.get('timestamps', np.arange(len(pos_m))))
        for i in range(1, min(len(time_seq), 100)):  # 限制每条轨迹测试100个点
            true_state = np.concatenate([
                pos_m[i],
                vel_mps[i],
                att_rad[i]
            ])

            # 模拟IMU数据（使用真实速度和姿态的差分）
            dt = 0.01
            if i > 0:
                acc = (vel_mps[i] - vel_mps[i-1]) / dt
                gyro = (att_rad[i] - att_rad[i-1]) / dt
            else:
                acc = np.zeros(3)
                gyro = np.zeros(3)

            imu_data = np.concatenate([acc, gyro])

            # EKF预测步骤
            ekf.predict(imu_data, dt=dt)

            # 每10步使用GNSS观测更新一次
            if i % 10 == 0:
                gnss_obs = pos_m[i]
                ekf.update_gnss(gnss_obs)

            # 计算位置误差
            error = np.linalg.norm(ekf.x[:3] - true_state[:3])
            errors.append(error)
            num_samples += 1

        if traj_idx >= 4:  # 只测试前5条轨迹
            break

    avg_error = np.mean(errors) if len(errors) > 0 else 0.0
    print(f"  测试样本数: {num_samples}")
    print(f"  平均误差: {avg_error:.2f} m")

    return avg_error


def main():
    print("="*70)
    print("使用真实TLE数据训练和对比PINN V3")
    print("="*70)
    
    config = {
        'input_dim': 15,  # 14观测 + 1时间
        'hidden_dim': 128,
        'output_dim': 9,
        'num_layers': 3,
        'num_epochs': 100,
        'batch_size': 16,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'min_lr': 1e-6,
        'grad_clip': 1.0,
        'lambda_data': 1.0,
        'lambda_physics': 0.5,
        'early_stop_patience': 15,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'use_real_tle': True,  # 使用真实TLE
        'constellation': 'starlink',
        'num_train_trajectories': 80,
        'num_val_trajectories': 20,
        'trajectory_duration': 600
    }
    
    device = torch.device(config['device'])
    print(f"\n使用设备: {device}")
    print(f"使用真实TLE: {config['use_real_tle']}")
    
    # 生成真实TLE数据
    print("\n生成真实TLE训练数据...")
    data_gen = TrainingDataGenerator(config)
    
    train_data = data_gen.generate_training_data(
        num_trajectories=config['num_train_trajectories'],
        duration=config['trajectory_duration'],
        use_real_tle=True,
        constellation=config['constellation']
    )
    
    val_data = data_gen.generate_training_data(
        num_trajectories=config['num_val_trajectories'],
        duration=config['trajectory_duration'],
        use_real_tle=True,
        constellation=config['constellation']
    )
    
    print(f"✓ 训练轨迹: {len(train_data['trajectories'])}")
    print(f"✓ 验证轨迹: {len(val_data['trajectories'])}")
    
    # 不做 ENU 转换：直接使用归一化 ECEF/速度/姿态
    train_traj = train_data['trajectories']
    val_traj = val_data['trajectories']
    normalizer = DataNormalizer()
    
    # 测试EKF
    print("\n" + "="*70)
    print("测试传统EKF")
    print("="*70)
    ekf_start = time.time()
    ekf_error = test_ekf(val_traj, normalizer)
    ekf_time = time.time() - ekf_start
    print(f"✓ EKF平均误差: {ekf_error:.2f} m")
    print(f"✓ EKF测试时间: {ekf_time:.2f} s")
    
    # 训练PINN V3
    print("\n" + "="*70)
    print("训练PINN V3模型")
    print("="*70)
    
    model = PINNStateEstimator(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 参数数量: {total_params:,}")
    
    trainer = ImprovedPINNTrainer(model, config)
    
    start_time = time.time()
    
    for epoch in range(config['num_epochs']):
        train_loader = create_dataloader(train_traj, config['batch_size'], True)
        val_loader = create_dataloader(val_traj, config['batch_size'], False)
        
        metrics = trainer.train_epoch(train_loader, val_loader)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"\nEpoch [{epoch+1}/{config['num_epochs']}]:")
            print(f"  训练损失: {metrics['train']['total_loss']:.6f}")
            print(f"  验证误差: {metrics['val_error_m']:.2f} m")
            print(f"  学习率: {metrics['lr']:.2e}")
        
        if trainer.should_early_stop(config['early_stop_patience']):
            print(f"\n早停触发 (epoch {epoch+1})")
            break
    
    training_time = time.time() - start_time
    trainer.load_best_model()
    
    # 最终对比
    print("\n" + "="*70)
    print("最终性能对比 (真实TLE数据)")
    print("="*70)
    
    results = {
        'EKF': {
            'avg_error_m': ekf_error,
            'test_time_s': ekf_time,
            'params': 0
        },
        'PINN_V3': {
            'avg_error_m': trainer.best_real_error,
            'training_time_s': training_time,
            'params': total_params
        }
    }
    
    print(f"\n{'方法':<15} {'平均误差':<15} {'时间':<15} {'参数量':<15}")
    print("-" * 60)
    print(f"{'EKF':<15} {results['EKF']['avg_error_m']:<15.2f} {results['EKF']['test_time_s']:<15.2f} {results['EKF']['params']:<15}")
    print(f"{'PINN V3':<15} {results['PINN_V3']['avg_error_m']:<15.2f} {results['PINN_V3']['training_time_s']:<15.2f} {results['PINN_V3']['params']:<15,}")
    
    improvement = (results['EKF']['avg_error_m'] - results['PINN_V3']['avg_error_m']) / results['EKF']['avg_error_m'] * 100
    print(f"\n✓ PINN V3改善: {improvement:+.1f}%")
    
    # 保存结果
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / 'real_tle_comparison.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ 结果已保存到: {output_dir / 'real_tle_comparison.json'}")


if __name__ == '__main__':
    main()
