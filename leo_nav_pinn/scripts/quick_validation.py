"""
快速验证实验（轻量版）
验证关键问题：
1. ENU范围是否真的扩大了？
2. PINN在大范围下的表现如何？
3. 跨区域泛化能力如何？
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
import numpy as np
import json

from src.pinn_models.pinn_estimator import PINNStateEstimator
from src.traditional.ekf_estimator import EKFStateEstimator
from src.utils.coordinate_systems import ENUCoordinateSystem
from src.utils.training_data_generator import TrainingDataGenerator


def generate_large_range_data(data_gen, num_traj, offset_range_km=10):
    """生成大范围数据（通过添加偏移）"""
    print(f"\n生成大范围数据（目标范围: ±{offset_range_km}km）...")
    
    # 生成基础轨迹
    data = data_gen.generate_training_data(
        num_trajectories=num_traj,
        duration=200,
        use_real_tle=True,
        constellation='starlink'
    )
    
    trajectories = []
    offset_range_m = offset_range_km * 1000
    
    for traj in data['trajectories']:
        # 添加随机偏移
        offset = np.random.uniform(-offset_range_m, offset_range_m, size=(1, 3))
        traj['positions'] = traj['positions'] + offset
        trajectories.append(traj)
    
    print(f"✓ 生成了{len(trajectories)}条轨迹")
    return trajectories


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


def test_ekf(trajectories):
    """测试EKF"""
    ekf = EKFStateEstimator({})
    errors = []
    
    for traj in trajectories[:3]:  # 只测试前3条
        ekf.x = np.zeros(15)
        ekf.P = np.eye(15) * 100.0
        ekf.x[:3] = traj['positions'][0] + np.random.randn(3) * 50
        
        for i in range(1, min(100, len(traj['timestamps']))):  # 只测试前100个点
            dt = 0.01
            acc = (traj['velocities'][i] - traj['velocities'][i-1]) / dt if i > 0 else np.zeros(3)
            imu_data = np.concatenate([acc, np.zeros(3)])
            
            ekf.predict(imu_data, dt=dt)
            
            if i % 10 == 0:
                gnss_obs = traj['positions'][i] + np.random.randn(3) * 50.0
                ekf.update_gnss(gnss_obs)
            
            error = np.linalg.norm(ekf.x[:3] - traj['positions'][i])
            errors.append(error)
    
    return np.mean(errors)


def train_pinn_quick(train_traj, val_traj, num_epochs=20):
    """快速训练PINN"""
    obs_dim = train_traj[0]['observations'].shape[1]
    
    config = {
        'input_dim': obs_dim + 1,
        'hidden_dim': 64,  # 减小模型
        'output_dim': 9,
        'num_layers': 2,   # 减少层数
        'learning_rate': 1e-3,
        'device': 'cpu'
    }
    
    model = PINNStateEstimator(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    best_error = float('inf')
    
    for epoch in range(num_epochs):
        # 训练
        model.train()
        for traj in train_traj:
            for _ in range(2):  # 每条轨迹采样2次
                idx = np.random.randint(0, len(traj['timestamps']))
                
                obs = torch.from_numpy(traj['observations'][idx:idx+1]).float()
                gt = torch.from_numpy(np.concatenate([
                    traj['positions'][idx:idx+1],
                    traj['velocities'][idx:idx+1],
                    traj['attitudes'][idx:idx+1]
                ], axis=1)).float()
                t = torch.from_numpy(traj['timestamps'][idx:idx+1, None]).float()
                
                state_pred, _ = model(obs, t)
                loss = F.mse_loss(state_pred, gt)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        # 验证
        model.eval()
        val_errors = []
        with torch.no_grad():
            for traj in val_traj:
                for idx in range(0, len(traj['timestamps']), 20):  # 稀疏采样
                    obs = torch.from_numpy(traj['observations'][idx:idx+1]).float()
                    gt_pos = torch.from_numpy(traj['positions'][idx:idx+1]).float()
                    t = torch.from_numpy(traj['timestamps'][idx:idx+1, None]).float()
                    
                    state_pred, _ = model(obs, t)
                    error = torch.norm(state_pred[:, :3] - gt_pos).item()
                    val_errors.append(error)
        
        val_error = np.mean(val_errors)
        if val_error < best_error:
            best_error = val_error
        
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}: 验证误差 = {val_error:.2f}m")
    
    return best_error


def main():
    print("="*70)
    print("快速验证实验")
    print("="*70)
    print("\n目标:")
    print("  1. 验证ENU范围是否扩大到±10km")
    print("  2. 测试PINN在大范围下的表现")
    print("  3. 对比小范围和大范围的结果")
    
    data_gen = TrainingDataGenerator({'use_real_tle': True, 'constellation': 'starlink'})
    
    results = {}
    
    # ========== 测试1: 小范围（原始，±2m） ==========
    print("\n" + "="*70)
    print("测试1: 小范围（原始方法，无偏移）")
    print("="*70)
    
    print("\n生成小范围数据...")
    small_train = data_gen.generate_training_data(num_trajectories=10, duration=200, use_real_tle=True, constellation='starlink')
    small_val = data_gen.generate_training_data(num_trajectories=3, duration=200, use_real_tle=True, constellation='starlink')
    
    # 转换到ENU
    ref_pos_small = torch.from_numpy(small_train['trajectories'][0]['positions'][0]).float()
    small_train_enu = convert_to_enu(small_train['trajectories'], ref_pos_small)
    small_val_enu = convert_to_enu(small_val['trajectories'], ref_pos_small)
    
    # 检查范围
    all_pos_small = np.concatenate([t['positions'] for t in small_train_enu])
    range_small = np.max(np.abs(all_pos_small))
    print(f"✓ ENU范围: ±{range_small:.1f}m (±{range_small/1000:.3f}km)")
    
    # 测试
    print("\n测试EKF...")
    ekf_error_small = test_ekf(small_val_enu)
    print(f"✓ EKF误差: {ekf_error_small:.2f}m")
    
    print("\n训练PINN...")
    pinn_error_small = train_pinn_quick(small_train_enu, small_val_enu)
    print(f"✓ PINN误差: {pinn_error_small:.2f}m")
    
    results['small_range'] = {
        'enu_range_km': float(range_small / 1000),
        'ekf_error_m': float(ekf_error_small),
        'pinn_error_m': float(pinn_error_small),
        'improvement_pct': float((ekf_error_small - pinn_error_small) / ekf_error_small * 100)
    }
    
    # ========== 测试2: 大范围（±10km） ==========
    print("\n" + "="*70)
    print("测试2: 大范围（添加±10km偏移）")
    print("="*70)
    
    large_train = generate_large_range_data(data_gen, 10, offset_range_km=10)
    large_val = generate_large_range_data(data_gen, 3, offset_range_km=10)
    
    # 转换到ENU
    ref_pos_large = torch.from_numpy(large_train[0]['positions'][0]).float()
    large_train_enu = convert_to_enu(large_train, ref_pos_large)
    large_val_enu = convert_to_enu(large_val, ref_pos_large)
    
    # 检查范围
    all_pos_large = np.concatenate([t['positions'] for t in large_train_enu])
    range_large = np.max(np.abs(all_pos_large))
    print(f"✓ ENU范围: ±{range_large:.1f}m (±{range_large/1000:.2f}km)")
    
    # 测试
    print("\n测试EKF...")
    ekf_error_large = test_ekf(large_val_enu)
    print(f"✓ EKF误差: {ekf_error_large:.2f}m")
    
    print("\n训练PINN...")
    pinn_error_large = train_pinn_quick(large_train_enu, large_val_enu)
    print(f"✓ PINN误差: {pinn_error_large:.2f}m")
    
    results['large_range'] = {
        'enu_range_km': float(range_large / 1000),
        'ekf_error_m': float(ekf_error_large),
        'pinn_error_m': float(pinn_error_large),
        'improvement_pct': float((ekf_error_large - pinn_error_large) / ekf_error_large * 100) if pinn_error_large < ekf_error_large else float((pinn_error_large - ekf_error_large) / ekf_error_large * -100)
    }
    
    # ========== 总结 ==========
    print("\n" + "="*70)
    print("验证总结")
    print("="*70)
    
    print(f"\n【小范围测试】")
    print(f"  ENU范围: ±{results['small_range']['enu_range_km']:.3f}km")
    print(f"  EKF误差:  {results['small_range']['ekf_error_m']:.2f}m")
    print(f"  PINN误差: {results['small_range']['pinn_error_m']:.2f}m")
    print(f"  改善: {results['small_range']['improvement_pct']:+.1f}%")
    
    print(f"\n【大范围测试】")
    print(f"  ENU范围: ±{results['large_range']['enu_range_km']:.2f}km")
    print(f"  EKF误差:  {results['large_range']['ekf_error_m']:.2f}m")
    print(f"  PINN误差: {results['large_range']['pinn_error_m']:.2f}m")
    print(f"  改善: {results['large_range']['improvement_pct']:+.1f}%")
    
    print(f"\n【关键发现】")
    range_increase = results['large_range']['enu_range_km'] / results['small_range']['enu_range_km']
    print(f"  范围扩大: {range_increase:.0f}倍")
    
    if results['large_range']['improvement_pct'] > 0:
        print(f"  ✅ PINN在大范围下仍然有效（改善{results['large_range']['improvement_pct']:.1f}%）")
    else:
        print(f"  ⚠️  PINN在大范围下性能下降（退化{-results['large_range']['improvement_pct']:.1f}%）")
    
    # 保存结果
    Path('results').mkdir(exist_ok=True)
    with open('results/quick_validation.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ 结果已保存到: results/quick_validation.json")
    print("="*70)


if __name__ == '__main__':
    main()

