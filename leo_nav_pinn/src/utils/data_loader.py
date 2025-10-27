"""
数据加载器模块
用于加载和预处理GNSS/LEO观测数据和IMU数据
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import h5py
from pathlib import Path


class NavigationDataset(Dataset):
    """导航数据集类"""
    
    def __init__(self, data_path, mode='train', sequence_length=100):
        """
        Args:
            data_path: 数据文件路径
            mode: 'train', 'val', 'test'
            sequence_length: 序列长度
        """
        self.data_path = Path(data_path)
        self.mode = mode
        self.sequence_length = sequence_length
        
        # 加载数据
        self.load_data()
        
    def load_data(self):
        """加载数据"""
        # 这里使用模拟数据，实际应用中应从文件加载
        # 生成模拟数据
        self.generate_simulation_data()
        
    def generate_simulation_data(self, num_samples=1000):
        """生成模拟数据"""
        np.random.seed(42)
        
        # GNSS观测数据 (伪距、载波相位等)
        self.gnss_obs = np.random.randn(num_samples, 10) * 10  # 10维观测
        
        # IMU数据 (加速度、角速度)
        self.imu_data = np.random.randn(num_samples, self.sequence_length, 6) * 0.1
        
        # 时间戳
        self.timestamps = np.arange(num_samples) * 1.0  # 1Hz
        
        # 真实状态 (位置、速度、姿态)
        self.ground_truth = np.random.randn(num_samples, 9) * 100
        
        # INS解算结果
        self.ins_solution = self.ground_truth + np.random.randn(num_samples, 9) * 5
        
        # GNSS可用性标志
        self.gnss_available = np.random.rand(num_samples) > 0.2  # 80%可用
        
    def __len__(self):
        return len(self.timestamps)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        # 确保序列不越界
        start_idx = max(0, idx - self.sequence_length + 1)
        end_idx = idx + 1
        
        # 获取IMU序列
        imu_seq = self.imu_data[start_idx:end_idx]
        
        # 如果序列不足，前向填充
        if len(imu_seq) < self.sequence_length:
            padding = np.repeat(imu_seq[0:1], self.sequence_length - len(imu_seq), axis=0)
            imu_seq = np.concatenate([padding, imu_seq], axis=0)
        
        # 获取INS解算序列
        ins_seq = self.ins_solution[start_idx:end_idx]
        if len(ins_seq) < self.sequence_length:
            padding = np.repeat(ins_seq[0:1], self.sequence_length - len(ins_seq), axis=0)
            ins_seq = np.concatenate([padding, ins_seq], axis=0)
        
        sample = {
            'gnss_obs': torch.FloatTensor(self.gnss_obs[idx]),
            'imu_data': torch.FloatTensor(imu_seq),
            'ins_solution': torch.FloatTensor(ins_seq),
            'timestamp': torch.FloatTensor([self.timestamps[idx]]),
            'ground_truth': torch.FloatTensor(self.ground_truth[idx]),
            'gnss_available': torch.FloatTensor([self.gnss_available[idx]])
        }
        
        return sample


class SimulationDataGenerator:
    """仿真数据生成器"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        self.sampling_rate_gnss = config.get('sampling_rate_gnss', 1.0)
        self.sampling_rate_imu = config.get('sampling_rate_imu', 100.0)
        self.duration_hours = config.get('duration_hours', 24)
        self.noise_level = config.get('noise_level', 0.1)
        
    def generate_trajectory(self):
        """生成轨迹数据"""
        # 时间序列
        dt_gnss = 1.0 / self.sampling_rate_gnss
        dt_imu = 1.0 / self.sampling_rate_imu
        
        duration_seconds = self.duration_hours * 3600
        num_samples_gnss = int(duration_seconds * self.sampling_rate_gnss)
        num_samples_imu = int(duration_seconds * self.sampling_rate_imu)
        
        # 生成简单的圆周运动轨迹
        t_gnss = np.arange(num_samples_gnss) * dt_gnss
        t_imu = np.arange(num_samples_imu) * dt_imu
        
        # 位置 (圆周运动)
        radius = 100.0  # 米
        omega = 0.1  # rad/s
        
        x = radius * np.cos(omega * t_gnss)
        y = radius * np.sin(omega * t_gnss)
        z = np.zeros_like(t_gnss)
        
        # 速度
        vx = -radius * omega * np.sin(omega * t_gnss)
        vy = radius * omega * np.cos(omega * t_gnss)
        vz = np.zeros_like(t_gnss)
        
        # 姿态 (简单假设)
        roll = np.zeros_like(t_gnss)
        pitch = np.zeros_like(t_gnss)
        yaw = omega * t_gnss
        
        # 组合状态
        states = np.stack([x, y, z, vx, vy, vz, roll, pitch, yaw], axis=1)
        
        # 生成IMU数据
        imu_data = self.generate_imu_data(t_imu, states, t_gnss)
        
        # 生成GNSS观测
        gnss_obs = self.generate_gnss_observations(states)
        
        return {
            'states': states,
            'gnss_obs': gnss_obs,
            'imu_data': imu_data,
            'timestamps_gnss': t_gnss,
            'timestamps_imu': t_imu
        }
    
    def generate_imu_data(self, t_imu, states, t_gnss):
        """生成IMU数据"""
        # 插值状态到IMU采样率
        from scipy.interpolate import interp1d
        
        interp_funcs = [interp1d(t_gnss, states[:, i], kind='cubic', fill_value='extrapolate') 
                       for i in range(states.shape[1])]
        
        states_imu = np.stack([f(t_imu) for f in interp_funcs], axis=1)
        
        # 计算加速度 (数值微分)
        dt = 1.0 / self.sampling_rate_imu
        ax = np.gradient(states_imu[:, 3], dt)
        ay = np.gradient(states_imu[:, 4], dt)
        az = np.gradient(states_imu[:, 5], dt) + 9.81  # 加上重力
        
        # 计算角速度
        gx = np.gradient(states_imu[:, 6], dt)
        gy = np.gradient(states_imu[:, 7], dt)
        gz = np.gradient(states_imu[:, 8], dt)
        
        # 添加噪声
        imu_data = np.stack([ax, ay, az, gx, gy, gz], axis=1)
        imu_data += np.random.randn(*imu_data.shape) * self.noise_level
        
        return imu_data
    
    def generate_gnss_observations(self, states):
        """生成GNSS观测数据"""
        # 简化：直接使用位置加噪声作为伪距观测
        num_satellites = 8
        
        gnss_obs = []
        for i in range(len(states)):
            # 模拟多颗卫星的伪距观测
            pseudoranges = np.random.randn(num_satellites) * 10 + 20000000  # 约20000km
            carrier_phases = np.random.randn(num_satellites) * 0.01
            
            obs = np.concatenate([pseudoranges, carrier_phases])
            gnss_obs.append(obs)
        
        gnss_obs = np.array(gnss_obs)
        
        return gnss_obs
    
    def save_to_hdf5(self, data, filepath):
        """保存数据到HDF5文件"""
        with h5py.File(filepath, 'w') as f:
            for key, value in data.items():
                f.create_dataset(key, data=value)
        
        print(f"数据已保存到: {filepath}")


def create_dataloaders(config, batch_size=32):
    """创建数据加载器"""
    # 生成仿真数据
    generator = SimulationDataGenerator(config)
    data = generator.generate_trajectory()
    
    # 保存数据
    data_dir = Path(config.get('data_dir', 'data/simulation'))
    data_dir.mkdir(parents=True, exist_ok=True)
    generator.save_to_hdf5(data, data_dir / 'simulation_data.h5')
    
    # 创建数据集
    train_dataset = NavigationDataset(data_dir / 'simulation_data.h5', mode='train')
    val_dataset = NavigationDataset(data_dir / 'simulation_data.h5', mode='val')
    test_dataset = NavigationDataset(data_dir / 'simulation_data.h5', mode='test')
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # 测试数据生成
    config = {
        'sampling_rate_gnss': 1.0,
        'sampling_rate_imu': 100.0,
        'duration_hours': 1,
        'noise_level': 0.1,
        'data_dir': '../data/simulation'
    }
    
    train_loader, val_loader, test_loader = create_dataloaders(config, batch_size=16)
    
    # 测试加载
    for batch in train_loader:
        print("Batch keys:", batch.keys())
        print("GNSS obs shape:", batch['gnss_obs'].shape)
        print("IMU data shape:", batch['imu_data'].shape)
        print("Ground truth shape:", batch['ground_truth'].shape)
        break

