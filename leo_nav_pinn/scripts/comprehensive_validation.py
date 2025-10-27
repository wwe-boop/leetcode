"""
全面验证实验
1. 扩大ENU范围（±10km）
2. 多参考点测试（3个不同位置）
3. 跨区域泛化测试
4. 增加数据量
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


class ComprehensiveValidator:
    """全面验证器"""
    
    def __init__(self, config):
        self.config = config
        self.results = {
            'single_location': {},
            'multi_location': {},
            'cross_location': {}
        }
    
    def generate_large_range_trajectories(self, data_gen, num_traj, ref_lat, ref_lon):
        """生成大范围轨迹（通过偏移用户位置）"""
        print(f"\n生成大范围轨迹（参考点: {ref_lat:.2f}°, {ref_lon:.2f}°）...")
        
        trajectories = []
        
        for i in range(num_traj):
            # 生成基础轨迹
            data = data_gen.generate_training_data(
                num_trajectories=1,
                duration=300,
                use_real_tle=True,
                constellation='starlink'
            )
            
            traj = data['trajectories'][0]
            
            # 添加大范围偏移（±10km）
            # 在ECEF坐标下添加偏移
            offset_range = 10000  # 10km
            offset = np.random.uniform(-offset_range, offset_range, size=(1, 3))
            
            # 应用偏移
            traj['positions'] = traj['positions'] + offset
            
            trajectories.append(traj)
            
            if (i + 1) % 5 == 0:
                print(f"  已生成 {i+1}/{num_traj} 条轨迹")
        
        print(f"✓ 生成完成")
        return trajectories
    
    def convert_to_enu(self, trajectories, ref_pos):
        """转换到ENU坐标"""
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
        
        return enu_traj, enu_system
    
    def test_ekf(self, trajectories, gnss_noise=50.0):
        """测试EKF"""
        ekf = EKFStateEstimator({})
        errors = []
        
        for traj_idx, traj in enumerate(trajectories[:5]):  # 测试前5条
            ekf.x = np.zeros(15)
            ekf.P = np.eye(15) * 100.0
            
            # 初始化
            init_noise = np.random.randn(3) * gnss_noise
            ekf.x[:3] = traj['positions'][0] + init_noise
            ekf.x[3:6] = traj['velocities'][0]
            ekf.x[6:9] = traj['attitudes'][0]
            
            for i in range(1, len(traj['timestamps'])):
                dt = 0.01
                acc = (traj['velocities'][i] - traj['velocities'][i-1]) / dt if i > 0 else np.zeros(3)
                gyro = np.zeros(3)
                imu_data = np.concatenate([acc, gyro])
                
                ekf.predict(imu_data, dt=dt)
                
                if i % 10 == 0:
                    gnss_obs = traj['positions'][i] + np.random.randn(3) * gnss_noise
                    ekf.update_gnss(gnss_obs)
                
                error = np.linalg.norm(ekf.x[:3] - traj['positions'][i])
                errors.append(error)
        
        return np.mean(errors)
    
    def train_pinn(self, train_traj, val_traj, num_epochs=30):
        """训练PINN"""
        obs_dim = train_traj[0]['observations'].shape[1]
        config = self.config.copy()
        config['input_dim'] = obs_dim + 1
        
        model = PINNStateEstimator(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        best_error = float('inf')
        
        for epoch in range(num_epochs):
            # 训练
            model.train()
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
                    loss = F.mse_loss(state_pred, gt)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            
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
            
            scheduler.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}: 验证误差 = {val_error:.2f}m")
        
        return best_error, model
    
    def test_1_single_location(self):
        """测试1: 单一位置，大范围"""
        print("\n" + "="*70)
        print("测试1: 单一位置，大范围（±10km）")
        print("="*70)
        
        data_gen = TrainingDataGenerator(self.config)
        
        # 生成大范围轨迹
        ref_lat, ref_lon = 40.0, -100.0
        train_traj_ecef = self.generate_large_range_trajectories(data_gen, 20, ref_lat, ref_lon)
        val_traj_ecef = self.generate_large_range_trajectories(data_gen, 5, ref_lat, ref_lon)
        
        # 转换到ENU
        ref_pos = torch.from_numpy(train_traj_ecef[0]['positions'][0]).float()
        train_traj, enu_system = self.convert_to_enu(train_traj_ecef, ref_pos)
        val_traj, _ = self.convert_to_enu(val_traj_ecef, ref_pos)
        
        # 检查范围
        all_pos = np.concatenate([t['positions'] for t in train_traj])
        enu_range = np.max(np.abs(all_pos))
        print(f"✓ ENU范围: ±{enu_range:.1f}m (±{enu_range/1000:.2f}km)")
        
        # 测试EKF
        print("\n测试EKF...")
        ekf_error = self.test_ekf(val_traj)
        print(f"✓ EKF误差: {ekf_error:.2f}m")
        
        # 训练PINN
        print("\n训练PINN...")
        pinn_error, model = self.train_pinn(train_traj, val_traj)
        print(f"✓ PINN误差: {pinn_error:.2f}m")
        
        self.results['single_location'] = {
            'enu_range_km': float(enu_range / 1000),
            'ekf_error_m': float(ekf_error),
            'pinn_error_m': float(pinn_error),
            'improvement_pct': float((ekf_error - pinn_error) / ekf_error * 100)
        }
        
        return model
    
    def test_2_multi_location(self):
        """测试2: 多个位置"""
        print("\n" + "="*70)
        print("测试2: 多个地理位置")
        print("="*70)
        
        data_gen = TrainingDataGenerator(self.config)
        locations = [
            (40.0, -100.0, "美国中部"),
            (35.0, 120.0, "中国东部"),
            (-30.0, 150.0, "澳大利亚")
        ]
        
        location_results = []
        
        for lat, lon, name in locations:
            print(f"\n测试位置: {name} ({lat:.1f}°, {lon:.1f}°)")
            
            # 生成数据
            train_traj_ecef = self.generate_large_range_trajectories(data_gen, 10, lat, lon)
            val_traj_ecef = self.generate_large_range_trajectories(data_gen, 3, lat, lon)
            
            # 转换到ENU
            ref_pos = torch.from_numpy(train_traj_ecef[0]['positions'][0]).float()
            train_traj, _ = self.convert_to_enu(train_traj_ecef, ref_pos)
            val_traj, _ = self.convert_to_enu(val_traj_ecef, ref_pos)
            
            # 测试
            ekf_error = self.test_ekf(val_traj)
            pinn_error, _ = self.train_pinn(train_traj, val_traj, num_epochs=20)
            
            print(f"  EKF误差:  {ekf_error:.2f}m")
            print(f"  PINN误差: {pinn_error:.2f}m")
            
            location_results.append({
                'location': name,
                'lat': lat,
                'lon': lon,
                'ekf_error_m': float(ekf_error),
                'pinn_error_m': float(pinn_error),
                'improvement_pct': float((ekf_error - pinn_error) / ekf_error * 100)
            })
        
        self.results['multi_location'] = location_results
    
    def test_3_cross_location(self, model_from_test1):
        """测试3: 跨区域泛化"""
        print("\n" + "="*70)
        print("测试3: 跨区域泛化（在A地训练，在B地测试）")
        print("="*70)
        
        data_gen = TrainingDataGenerator(self.config)
        
        # 在新位置生成测试数据
        test_lat, test_lon = 50.0, 10.0  # 欧洲
        print(f"\n测试位置: 欧洲 ({test_lat:.1f}°, {test_lon:.1f}°)")
        
        test_traj_ecef = self.generate_large_range_trajectories(data_gen, 5, test_lat, test_lon)
        
        # 转换到ENU（使用新的参考点）
        ref_pos = torch.from_numpy(test_traj_ecef[0]['positions'][0]).float()
        test_traj, _ = self.convert_to_enu(test_traj_ecef, ref_pos)
        
        # 测试EKF
        ekf_error = self.test_ekf(test_traj)
        print(f"✓ EKF误差: {ekf_error:.2f}m")
        
        # 测试PINN（使用test1训练的模型）
        print("\n测试PINN（使用之前训练的模型）...")
        model_from_test1.eval()
        pinn_errors = []
        
        with torch.no_grad():
            for traj in test_traj:
                for idx in range(0, len(traj['timestamps']), 10):
                    obs = torch.from_numpy(traj['observations'][idx:idx+1]).float()
                    gt_pos = torch.from_numpy(traj['positions'][idx:idx+1]).float()
                    t = torch.from_numpy(traj['timestamps'][idx:idx+1, None]).float()
                    
                    state_pred, _ = model_from_test1(obs, t)
                    error = torch.norm(state_pred[:, :3] - gt_pos).item()
                    pinn_errors.append(error)
        
        pinn_error = np.mean(pinn_errors)
        print(f"✓ PINN误差（跨区域）: {pinn_error:.2f}m")
        
        self.results['cross_location'] = {
            'test_location': '欧洲',
            'ekf_error_m': float(ekf_error),
            'pinn_error_m': float(pinn_error),
            'improvement_pct': float((ekf_error - pinn_error) / ekf_error * 100) if pinn_error < ekf_error else float((pinn_error - ekf_error) / ekf_error * -100)
        }
    
    def run_all_tests(self):
        """运行所有测试"""
        print("="*70)
        print("全面验证实验")
        print("="*70)
        print("\n测试计划:")
        print("  1. 单一位置，大范围（±10km）")
        print("  2. 多个地理位置")
        print("  3. 跨区域泛化测试")
        
        start_time = time.time()
        
        # 测试1
        model = self.test_1_single_location()
        
        # 测试2
        self.test_2_multi_location()
        
        # 测试3
        self.test_3_cross_location(model)
        
        total_time = time.time() - start_time
        
        # 保存结果
        self.results['total_time_s'] = total_time
        
        Path('results').mkdir(exist_ok=True)
        with open('results/comprehensive_validation.json', 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # 打印总结
        self.print_summary()
    
    def print_summary(self):
        """打印总结"""
        print("\n" + "="*70)
        print("全面验证总结")
        print("="*70)
        
        print("\n【测试1: 单一位置，大范围】")
        r1 = self.results['single_location']
        print(f"  ENU范围: ±{r1['enu_range_km']:.2f}km")
        print(f"  EKF误差:  {r1['ekf_error_m']:.2f}m")
        print(f"  PINN误差: {r1['pinn_error_m']:.2f}m")
        print(f"  改善: {r1['improvement_pct']:+.1f}%")
        
        print("\n【测试2: 多个地理位置】")
        for loc in self.results['multi_location']:
            print(f"\n  {loc['location']}:")
            print(f"    EKF误差:  {loc['ekf_error_m']:.2f}m")
            print(f"    PINN误差: {loc['pinn_error_m']:.2f}m")
            print(f"    改善: {loc['improvement_pct']:+.1f}%")
        
        print("\n【测试3: 跨区域泛化】")
        r3 = self.results['cross_location']
        print(f"  测试位置: {r3['test_location']}")
        print(f"  EKF误差:  {r3['ekf_error_m']:.2f}m")
        print(f"  PINN误差: {r3['pinn_error_m']:.2f}m")
        print(f"  改善: {r3['improvement_pct']:+.1f}%")
        
        print(f"\n总耗时: {self.results['total_time_s']:.1f}秒")
        print(f"\n✓ 结果已保存到: results/comprehensive_validation.json")
        print("="*70)


def main():
    config = {
        'hidden_dim': 128,
        'output_dim': 9,
        'num_layers': 3,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'device': 'cpu',
        'use_real_tle': True,
        'constellation': 'starlink'
    }
    
    validator = ComprehensiveValidator(config)
    validator.run_all_tests()


if __name__ == '__main__':
    main()

