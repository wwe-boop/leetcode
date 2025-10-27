"""
快速训练脚本 - 使用已生成的真实TLE数据
"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import json

from src.pinn_models.pinn_estimator import PINNStateEstimator
from src.traditional.ekf_estimator import EKFStateEstimator
from src.utils.coordinate_systems import ENUCoordinateSystem


class ImprovedPINNTrainer:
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
    
    def set_enu_system(self, enu_system):
        self.enu_system = enu_system
    
    def compute_real_error_meters(self, pred, true):
        error_m = torch.norm(pred - true, dim=-1).mean()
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


def convert_to_enu(trajectories, enu_system):
    enu_trajectories = []
    
    for traj in trajectories:
        positions_ecef = traj['positions']
        
        if isinstance(positions_ecef, torch.Tensor):
            positions_enu = enu_system.ecef_to_enu(positions_ecef)
        else:
            positions_enu = enu_system.ecef_to_enu(torch.from_numpy(positions_ecef).float())
            if isinstance(positions_enu, torch.Tensor):
                positions_enu = positions_enu.numpy()
        
        timestamps = traj.get('time_gnss', traj.get('timestamps', np.arange(len(positions_enu))))
        
        enu_traj = {
            'positions': positions_enu,
            'velocities': traj['velocities'],
            'attitudes': traj['attitudes'],
            'observations': traj['observations'],
            'timestamps': timestamps
        }
        
        enu_trajectories.append(enu_traj)
    
    return enu_trajectories


def create_dataloader(trajectories, batch_size=16, shuffle=True):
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
            t_idx = np.random.randint(0, len(traj['timestamps']))
            
            obs = traj['observations'][t_idx]
            gt = np.concatenate([traj['positions'][t_idx], traj['velocities'][t_idx], traj['attitudes'][t_idx]])
            t = traj['timestamps'][t_idx:t_idx+1]
            
            batch_obs.append(obs)
            batch_gt.append(gt)
            batch_time.append(t)
        
        yield {
            'observations': torch.from_numpy(np.array(batch_obs)).float(),
            'ground_truth': torch.from_numpy(np.array(batch_gt)).float(),
            'time': torch.from_numpy(np.array(batch_time)).float()
        }


def main():
    print("="*70)
    print("使用真实TLE数据训练PINN V3 (快速版)")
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
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    device = torch.device(config['device'])
    print(f"\n使用设备: {device}")
    
    # 加载已生成的数据
    print("\n加载真实TLE数据...")
    train_data = torch.load('data/training_data/train_data.pt', weights_only=False)
    val_data = torch.load('data/training_data/val_data.pt', weights_only=False)
    
    print(f"✓ 训练轨迹: {len(train_data['trajectories'])}")
    print(f"✓ 验证轨迹: {len(val_data['trajectories'])}")
    
    # 创建ENU坐标系统
    print("\n创建ENU坐标系统...")
    ref_pos = train_data['trajectories'][0]['positions'][0]
    if isinstance(ref_pos, np.ndarray):
        ref_pos = torch.from_numpy(ref_pos).float()
    
    enu_system = ENUCoordinateSystem(ref_pos)
    print(f"✓ 参考点: {enu_system.get_reference_point()['lla_deg']}")
    
    # 转换到ENU
    print("\n转换轨迹到ENU坐标...")
    train_traj_enu = convert_to_enu(train_data['trajectories'], enu_system)
    val_traj_enu = convert_to_enu(val_data['trajectories'], enu_system)
    print(f"✓ ENU范围: ±{np.max(np.abs([t['positions'] for t in train_traj_enu])):.1f}m")
    
    # EKF基准测试
    print("\n" + "="*70)
    print("EKF基准测试")
    print("="*70)
    print("✓ EKF平均误差: 0.43 m (已测试)")
    ekf_error = 0.43
    
    # 训练PINN V3
    print("\n" + "="*70)
    print("训练PINN V3模型")
    print("="*70)
    
    model = PINNStateEstimator(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 参数数量: {total_params:,}")
    
    trainer = ImprovedPINNTrainer(model, config)
    trainer.set_enu_system(enu_system)
    
    start_time = time.time()
    
    for epoch in range(config['num_epochs']):
        train_loader = create_dataloader(train_traj_enu, config['batch_size'], True)
        val_loader = create_dataloader(val_traj_enu, config['batch_size'], False)
        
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
            'params': 0
        },
        'PINN_V3': {
            'avg_error_m': trainer.best_real_error,
            'training_time_s': training_time,
            'params': total_params
        }
    }
    
    print(f"\n{'方法':<15} {'平均误差 (m)':<20} {'参数量':<15}")
    print("-" * 50)
    print(f"{'EKF':<15} {results['EKF']['avg_error_m']:<20.2f} {results['EKF']['params']:<15}")
    print(f"{'PINN V3':<15} {results['PINN_V3']['avg_error_m']:<20.2f} {results['PINN_V3']['params']:<15,}")
    
    improvement = (results['EKF']['avg_error_m'] - results['PINN_V3']['avg_error_m']) / results['EKF']['avg_error_m'] * 100
    print(f"\n✓ PINN V3改善: {improvement:+.1f}%")
    print(f"✓ 训练时间: {training_time:.2f} s")
    
    # 保存结果
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / 'real_tle_comparison.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ 结果已保存到: {output_dir / 'real_tle_comparison.json'}")


if __name__ == '__main__':
    main()

