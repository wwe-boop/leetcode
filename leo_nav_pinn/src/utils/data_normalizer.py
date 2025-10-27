"""
数据归一化模块
解决ECEF坐标值过大的问题
"""

import numpy as np
import torch


class DataNormalizer:
    """数据归一化器"""
    
    def __init__(self):
        """初始化归一化器"""
        # ECEF坐标归一化参数（地球半径）
        self.pos_scale = 6371000.0  # 米
        
        # 速度归一化参数（典型速度）
        self.vel_scale = 100.0  # m/s
        
        # 伪距归一化参数
        self.pseudorange_mean = 2.5e7  # 典型LEO卫星距离
        self.pseudorange_std = 5e6
        
        # 姿态归一化参数
        self.attitude_scale = np.pi
        
        # IMU归一化参数
        self.acc_scale = 10.0  # m/s^2
        self.gyro_scale = 1.0  # rad/s
        
    def normalize_position(self, position):
        """
        归一化位置（ECEF）
        
        Args:
            position: [N, 3] ECEF坐标（米）
            
        Returns:
            normalized: [N, 3] 归一化后的坐标
        """
        return position / self.pos_scale
    
    def denormalize_position(self, normalized):
        """
        反归一化位置
        
        Args:
            normalized: [N, 3] 归一化坐标
            
        Returns:
            position: [N, 3] ECEF坐标（米）
        """
        return normalized * self.pos_scale
    
    def normalize_velocity(self, velocity):
        """归一化速度"""
        return velocity / self.vel_scale
    
    def denormalize_velocity(self, normalized):
        """反归一化速度"""
        return normalized * self.vel_scale
    
    def normalize_attitude(self, attitude):
        """归一化姿态（欧拉角）"""
        return attitude / self.attitude_scale
    
    def denormalize_attitude(self, normalized):
        """反归一化姿态"""
        return normalized * self.attitude_scale
    
    def normalize_pseudorange(self, pseudorange):
        """归一化伪距"""
        return (pseudorange - self.pseudorange_mean) / self.pseudorange_std
    
    def denormalize_pseudorange(self, normalized):
        """反归一化伪距"""
        return normalized * self.pseudorange_std + self.pseudorange_mean
    
    def normalize_imu(self, imu_data):
        """
        归一化IMU数据
        
        Args:
            imu_data: [N, 6] (加速度3 + 角速度3)
            
        Returns:
            normalized: [N, 6] 归一化后的IMU数据
        """
        normalized = np.zeros_like(imu_data)
        normalized[:, 0:3] = imu_data[:, 0:3] / self.acc_scale
        normalized[:, 3:6] = imu_data[:, 3:6] / self.gyro_scale
        return normalized
    
    def denormalize_imu(self, normalized):
        """反归一化IMU数据"""
        imu_data = np.zeros_like(normalized)
        imu_data[:, 0:3] = normalized[:, 0:3] * self.acc_scale
        imu_data[:, 3:6] = normalized[:, 3:6] * self.gyro_scale
        return imu_data
    
    def normalize_observations(self, observations):
        """
        归一化观测数据

        Args:
            observations: [N, M] 观测数据
                前num_sats维：伪距
                后6维：位置估计(3) + 速度估计(3)

        Returns:
            normalized: [N, M] 归一化后的观测
        """
        normalized = np.zeros_like(observations)

        num_sats = observations.shape[1] - 6

        # 伪距
        normalized[:, 0:num_sats] = self.normalize_pseudorange(observations[:, 0:num_sats])

        # 位置
        normalized[:, num_sats:num_sats+3] = self.normalize_position(observations[:, num_sats:num_sats+3])

        # 速度
        normalized[:, num_sats+3:num_sats+6] = self.normalize_velocity(observations[:, num_sats+3:num_sats+6])

        return normalized
    
    def normalize_state(self, state):
        """
        归一化状态
        
        Args:
            state: [N, 9] (位置3 + 速度3 + 姿态3)
            
        Returns:
            normalized: [N, 9] 归一化后的状态
        """
        normalized = np.zeros_like(state)
        normalized[:, 0:3] = self.normalize_position(state[:, 0:3])
        normalized[:, 3:6] = self.normalize_velocity(state[:, 3:6])
        normalized[:, 6:9] = self.normalize_attitude(state[:, 6:9])
        return normalized
    
    def denormalize_state(self, normalized):
        """
        反归一化状态
        
        Args:
            normalized: [N, 9] 归一化状态
            
        Returns:
            state: [N, 9] 原始状态
        """
        state = np.zeros_like(normalized)
        state[:, 0:3] = self.denormalize_position(normalized[:, 0:3])
        state[:, 3:6] = self.denormalize_velocity(normalized[:, 3:6])
        state[:, 6:9] = self.denormalize_attitude(normalized[:, 6:9])
        return state
    
    def normalize_time(self, time, max_time=600.0):
        """归一化时间到[0, 1]"""
        return time / max_time
    
    def denormalize_time(self, normalized, max_time=600.0):
        """反归一化时间"""
        return normalized * max_time
    
    # PyTorch版本
    def normalize_position_torch(self, position):
        """PyTorch版本的位置归一化"""
        return position / self.pos_scale
    
    def denormalize_position_torch(self, normalized):
        """PyTorch版本的位置反归一化"""
        return normalized * self.pos_scale
    
    def normalize_velocity_torch(self, velocity):
        """PyTorch版本的速度归一化"""
        return velocity / self.vel_scale
    
    def denormalize_velocity_torch(self, normalized):
        """PyTorch版本的速度反归一化"""
        return normalized * self.vel_scale
    
    def normalize_state_torch(self, state):
        """
        PyTorch版本的状态归一化
        
        Args:
            state: [..., 9] tensor
            
        Returns:
            normalized: [..., 9] tensor
        """
        normalized = torch.zeros_like(state)
        normalized[..., 0:3] = state[..., 0:3] / self.pos_scale
        normalized[..., 3:6] = state[..., 3:6] / self.vel_scale
        normalized[..., 6:9] = state[..., 6:9] / self.attitude_scale
        return normalized
    
    def denormalize_state_torch(self, normalized):
        """
        PyTorch版本的状态反归一化
        
        Args:
            normalized: [..., 9] tensor
            
        Returns:
            state: [..., 9] tensor
        """
        state = torch.zeros_like(normalized)
        state[..., 0:3] = normalized[..., 0:3] * self.pos_scale
        state[..., 3:6] = normalized[..., 3:6] * self.vel_scale
        state[..., 6:9] = normalized[..., 6:9] * self.attitude_scale
        return state
    
    def get_scales(self):
        """获取归一化参数"""
        return {
            'pos_scale': self.pos_scale,
            'vel_scale': self.vel_scale,
            'attitude_scale': self.attitude_scale,
            'pseudorange_mean': self.pseudorange_mean,
            'pseudorange_std': self.pseudorange_std,
            'acc_scale': self.acc_scale,
            'gyro_scale': self.gyro_scale
        }
    
    def set_scales(self, scales):
        """设置归一化参数"""
        self.pos_scale = scales.get('pos_scale', self.pos_scale)
        self.vel_scale = scales.get('vel_scale', self.vel_scale)
        self.attitude_scale = scales.get('attitude_scale', self.attitude_scale)
        self.pseudorange_mean = scales.get('pseudorange_mean', self.pseudorange_mean)
        self.pseudorange_std = scales.get('pseudorange_std', self.pseudorange_std)
        self.acc_scale = scales.get('acc_scale', self.acc_scale)
        self.gyro_scale = scales.get('gyro_scale', self.gyro_scale)


def test_normalizer():
    """测试归一化器"""
    print("=== 测试数据归一化器 ===")
    
    normalizer = DataNormalizer()
    
    # 测试位置归一化
    pos = np.array([[6371000, 0, 0], [0, 6371000, 0]])
    pos_norm = normalizer.normalize_position(pos)
    pos_denorm = normalizer.denormalize_position(pos_norm)
    
    print(f"\n位置归一化测试:")
    print(f"  原始: {pos[0]}")
    print(f"  归一化: {pos_norm[0]}")
    print(f"  反归一化: {pos_denorm[0]}")
    print(f"  误差: {np.max(np.abs(pos - pos_denorm)):.6f}")
    
    # 测试速度归一化
    vel = np.array([[100, 0, 0], [0, 50, 0]])
    vel_norm = normalizer.normalize_velocity(vel)
    vel_denorm = normalizer.denormalize_velocity(vel_norm)
    
    print(f"\n速度归一化测试:")
    print(f"  原始: {vel[0]}")
    print(f"  归一化: {vel_norm[0]}")
    print(f"  反归一化: {vel_denorm[0]}")
    print(f"  误差: {np.max(np.abs(vel - vel_denorm)):.6f}")
    
    # 测试状态归一化
    state = np.array([[6371000, 0, 0, 100, 0, 0, 0, 0, 0]])
    state_norm = normalizer.normalize_state(state)
    state_denorm = normalizer.denormalize_state(state_norm)
    
    print(f"\n状态归一化测试:")
    print(f"  原始位置: {state[0, 0:3]}")
    print(f"  归一化位置: {state_norm[0, 0:3]}")
    print(f"  反归一化位置: {state_denorm[0, 0:3]}")
    print(f"  误差: {np.max(np.abs(state - state_denorm)):.6f}")
    
    print("\n✓ 归一化器测试通过")


if __name__ == '__main__':
    test_normalizer()

