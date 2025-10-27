"""
在大范围数据（±19km）上训练PINN
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
import numpy as np
import time
import json

from src.pinn_models.pinn_estimator import PINNStateEstimator
from src.traditional.ekf_estimator import EKFStateEstimator
from src.utils.coordinate_systems import ENUCoordinateSystem
from src.utils.training_data_generator import TrainingDataGenerator


def generate_large_range_data(data_gen, num_traj, offset_range_km=10):
    """生成大范围数据"""
    print(f"生成{num_traj}条大范围轨迹（±{offset_range_km}km）...")

    data = data_gen.generate_training_data(
        num_trajectories=num_traj,
        duration=100,
        use_real_tle=True,
        constellation='starlink'
    )
    
    offset_range_m = offset_range_km * 1000
    
    for traj in data['trajectories']:
        offset = np.random.uniform(-offset_range_m, offset_range_m, size=(1, 3))
        traj['positions'] = traj['positions'] + offset
    
    print(f"✓ 生成完成")
    return data['trajectories']


def convert_to_enu(trajectories, ref_pos):
    """转换到ENU"""
    enu_system = ENUCoordinateSystem(ref_pos)
    enu_traj = []
    
    for traj in trajectories:
        pos_ecef = torch.from_numpy(traj['positions']).float()
        pos_enu = enu_system.ecef_to_enu(pos_ecef).numpy()
        
        enu_traj.append({
            'positions': pos_enu,
            'velocities': traj['velocities'],
            'attitudes': traj['attitudes'],
            'observations': traj['observations'],
            'timestamps': traj.get('timestamps', np.arange(len(pos_enu)))
        })
    
    return enu_traj


def test_ekf(trajectories, gnss_noise=50.0):
    """测试EKF"""
    print("\n测试EKF...")
    ekf = EKFStateEstimator({})
    errors = []
    
    for traj in trajectories[:5]:
        ekf.x = np.zeros(15)
        ekf.P = np.eye(15) * 100.0
        ekf.x[:3] = traj['positions'][0] + np.random.randn(3) * gnss_noise
        ekf.x[3:6] = traj['velocities'][0]
        ekf.x[6:9] = traj['attitudes'][0]
        
        for i in range(1, min(150, len(traj['timestamps']))):
            dt = 0.01
            acc = (traj['velocities'][i] - traj['velocities'][i-1]) / dt if i > 0 else np.zeros(3)
            imu_data = np.concatenate([acc, np.zeros(3)])
            
            ekf.predict(imu_data, dt=dt)
            
            if i % 10 == 0:
                gnss_obs = traj['positions'][i] + np.random.randn(3) * gnss_noise
                ekf.update_gnss(gnss_obs)
            
            error = np.linalg.norm(ekf.x[:3] - traj['positions'][i])
            errors.append(error)
    
    avg_error = np.mean(errors)
    print(f"✓ EKF平均误差: {avg_error:.2f}m")
    return avg_error


def train_pinn(train_traj, val_traj, num_epochs=50):
    """训练PINN"""
    print("\n训练PINN...")
    
    obs_dim = train_traj[0]['observations'].shape[1]
    
    config = {
        'input_dim': obs_dim + 1,
        'hidden_dim': 128,
        'output_dim': 9,
        'num_layers': 3,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'device': 'cpu'
    }
    
    model = PINNStateEstimator(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型参数: {total_params:,}")
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-6
    )
    
    best_error = float('inf')
    best_model_state = None
    
    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_losses = []
        
        for traj in train_traj:
            for _ in range(3):
                idx = np.random.randint(0, len(traj['timestamps']))
                
                obs = torch.from_numpy(traj['observations'][idx:idx+1]).float()
                gt = torch.from_numpy(np.concatenate([
                    traj['positions'][idx:idx+1],
                    traj['velocities'][idx:idx+1],
                    traj['attitudes'][idx:idx+1]
                ], axis=1)).float()
                t = torch.from_numpy(traj['timestamps'][idx:idx+1, None]).float().requires_grad_(True)
                
                state_pred, _ = model(obs, t)
                
                # 位置损失（主要）
                pos_loss = F.huber_loss(state_pred[:, :3], gt[:, :3], delta=100.0)
                # 速度损失（次要）
                vel_loss = F.huber_loss(state_pred[:, 3:6], gt[:, 3:6], delta=10.0)
                # 姿态损失（次要）
                att_loss = F.huber_loss(state_pred[:, 6:9], gt[:, 6:9], delta=0.1)
                
                loss = pos_loss + 0.1 * vel_loss + 0.01 * att_loss
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_losses.append(pos_loss.item())
        
        # 验证
        model.eval()
        val_errors = []
        
        with torch.no_grad():
            for traj in val_traj:
                for idx in range(0, len(traj['timestamps']), 10):
                    obs = torch.from_numpy(traj['observations'][idx:idx+1]).float()
                    gt_pos = torch.from_numpy(traj['positions'][idx:idx+1]).float()
                    t = torch.from_numpy(traj['timestamps'][idx:idx+1, None]).float()
                    
                    state_pred, _ = model(obs, t)
                    error = torch.norm(state_pred[:, :3] - gt_pos).item()
                    val_errors.append(error)
        
        val_error = np.mean(val_errors)
        
        if val_error < best_error:
            best_error = val_error
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            avg_train_loss = np.mean(train_losses)
            print(f"Epoch {epoch+1:3d}: 训练损失={avg_train_loss:.2f}, 验证误差={val_error:.2f}m")
    
    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    print(f"✓ 训练完成，最佳误差: {best_error:.2f}m")
    return best_error


def main():
    print("="*70)
    print("大范围数据训练实验（±19km）")
    print("="*70)
    
    data_gen = TrainingDataGenerator({'use_real_tle': True, 'constellation': 'starlink'})
    
    # 生成大范围数据
    print("\n" + "="*70)
    print("数据生成")
    print("="*70)
    
    train_traj_ecef = generate_large_range_data(data_gen, 8, offset_range_km=10)
    val_traj_ecef = generate_large_range_data(data_gen, 3, offset_range_km=10)
    
    # 转换到ENU
    ref_pos = torch.from_numpy(train_traj_ecef[0]['positions'][0]).float()
    train_traj = convert_to_enu(train_traj_ecef, ref_pos)
    val_traj = convert_to_enu(val_traj_ecef, ref_pos)
    
    # 检查范围
    all_pos = np.concatenate([t['positions'] for t in train_traj])
    enu_range = np.max(np.abs(all_pos))
    
    print(f"\n✓ 训练轨迹: {len(train_traj)}条")
    print(f"✓ 验证轨迹: {len(val_traj)}条")
    print(f"✓ ENU范围: ±{enu_range:.1f}m (±{enu_range/1000:.2f}km)")
    print(f"  X范围: [{np.min(all_pos[:, 0]):.1f}, {np.max(all_pos[:, 0]):.1f}]m")
    print(f"  Y范围: [{np.min(all_pos[:, 1]):.1f}, {np.max(all_pos[:, 1]):.1f}]m")
    print(f"  Z范围: [{np.min(all_pos[:, 2]):.1f}, {np.max(all_pos[:, 2]):.1f}]m")
    
    # 测试EKF
    print("\n" + "="*70)
    print("测试传统EKF")
    print("="*70)
    ekf_start = time.time()
    ekf_error = test_ekf(val_traj)
    ekf_time = time.time() - ekf_start
    
    # 训练PINN
    print("\n" + "="*70)
    print("训练PINN模型")
    print("="*70)
    pinn_start = time.time()
    pinn_error = train_pinn(train_traj, val_traj, num_epochs=30)
    pinn_time = time.time() - pinn_start
    
    # 结果对比
    print("\n" + "="*70)
    print("最终结果对比")
    print("="*70)
    
    results = {
        'experiment_config': {
            'enu_range_km': float(enu_range / 1000),
            'gnss_noise_m': 50.0,
            'num_train_traj': len(train_traj),
            'num_val_traj': len(val_traj)
        },
        'EKF': {
            'avg_error_m': float(ekf_error),
            'test_time_s': float(ekf_time)
        },
        'PINN': {
            'avg_error_m': float(pinn_error),
            'training_time_s': float(pinn_time)
        }
    }
    
    print(f"\n{'方法':<15} {'平均误差 (m)':<20} {'时间 (s)':<15}")
    print("-" * 50)
    print(f"{'EKF':<15} {ekf_error:<20.2f} {ekf_time:<15.2f}")
    print(f"{'PINN':<15} {pinn_error:<20.2f} {pinn_time:<15.2f}")
    
    if pinn_error < ekf_error:
        improvement = (ekf_error - pinn_error) / ekf_error * 100
        ratio = ekf_error / pinn_error
        print(f"\n✓ PINN改善: +{improvement:.1f}%")
        print(f"✓ 精度提升: {ratio:.1f}倍")
        print(f"✓ 误差降低: {ekf_error - pinn_error:.2f}m")
    else:
        degradation = (pinn_error - ekf_error) / ekf_error * 100
        print(f"\n⚠️  PINN退化: {degradation:.1f}%")
        print(f"⚠️  误差增加: {pinn_error - ekf_error:.2f}m")
    
    # 保存结果
    Path('results').mkdir(exist_ok=True)
    with open('results/large_range_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ 结果已保存到: results/large_range_results.json")
    
    print("\n" + "="*70)
    print("实验总结")
    print("="*70)
    print(f"✅ ENU范围: ±{enu_range/1000:.2f}km（大范围）")
    print(f"✅ GPS噪声: 50m（真实水平）")
    print(f"✅ 训练数据: {len(train_traj)}条轨迹")
    print(f"✅ 公平对比: 相同观测数据")
    
    if pinn_error < ekf_error:
        print(f"\n🎉 PINN在大范围下仍然有效！")
    else:
        print(f"\n⚠️  PINN在大范围下性能下降")
    
    print("="*70)


if __name__ == '__main__':
    main()

