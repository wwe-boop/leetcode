"""
训练数据生成器
使用真实TLE数据生成PINN训练数据
"""

import numpy as np
import torch
from pathlib import Path
from scipy.interpolate import interp1d
from .coordinate_transform import CoordinateTransform
from .tle_downloader import TLEDownloader
from .data_normalizer import DataNormalizer


class TrainingDataGenerator:
    """训练数据生成器"""
    
    def __init__(self, config=None):
        """
        初始化数据生成器

        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.tle_downloader = TLEDownloader()
        self.normalizer = DataNormalizer()
        
    def generate_training_data(self, num_trajectories=100, duration=600,
                               use_real_tle=True, constellation='starlink',
                               lat_range=None, lon_range=None):
        """
        生成训练数据

        Args:
            num_trajectories: 轨迹数量
            duration: 每条轨迹时长（秒）
            use_real_tle: 是否使用真实TLE
            constellation: 星座名称
            lat_range: 纬度范围 (min, max)，如果为None则随机
            lon_range: 经度范围 (min, max)，如果为None则随机

        Returns:
            training_data: 训练数据字典
        """
        print(f"\n=== 生成训练数据 ===")
        print(f"轨迹数量: {num_trajectories}")
        print(f"轨迹时长: {duration}秒")
        if lat_range:
            print(f"纬度范围: {lat_range}")
        if lon_range:
            print(f"经度范围: {lon_range}")

        all_data = []

        # 下载或加载TLE数据
        if use_real_tle:
            tle_data = self.tle_downloader.download_tle(constellation, max_sats=20)
            if tle_data is None:
                print("⚠ 使用模拟TLE数据")
                use_real_tle = False

        for traj_idx in range(num_trajectories):
            if (traj_idx + 1) % 10 == 0:
                print(f"  生成轨迹 {traj_idx + 1}/{num_trajectories}")

            # 生成单条轨迹
            traj_data = self._generate_single_trajectory(
                duration, use_real_tle, tle_data if use_real_tle else None,
                lat_range=lat_range, lon_range=lon_range
            )

            all_data.append(traj_data)

        print(f"✓ 成功生成 {len(all_data)} 条轨迹")

        return self._package_data(all_data)
    
    def _generate_single_trajectory(self, duration, use_real_tle, tle_data,
                                   lat_range=None, lon_range=None):
        """生成单条轨迹"""
        # 时间序列
        dt_gnss = 1.0  # GNSS 1Hz
        dt_imu = 0.01  # IMU 100Hz

        time_gnss = np.arange(0, duration, dt_gnss)
        time_imu = np.arange(0, duration, dt_imu)

        # 随机初始位置
        if lat_range is not None:
            lat0 = np.deg2rad(np.random.uniform(lat_range[0], lat_range[1]))
        else:
            lat0 = np.deg2rad(np.random.uniform(-60, 60))

        if lon_range is not None:
            lon0 = np.deg2rad(np.random.uniform(lon_range[0], lon_range[1]))
        else:
            lon0 = np.deg2rad(np.random.uniform(-180, 180))

        alt0 = np.random.uniform(10, 100)
        
        # 生成用户运动轨迹
        user_traj = self._generate_user_motion(time_gnss, lat0, lon0, alt0)
        
        # 计算卫星位置
        if use_real_tle and tle_data:
            sat_positions, sat_velocities, _ = self.tle_downloader.compute_satellite_positions(
                tle_data, time_gnss, lat0, lon0, alt0
            )
        else:
            sat_positions, sat_velocities = self._generate_simulated_satellites(
                time_gnss, user_traj['positions']
            )
        
        # 保存原始数据
        positions_raw = user_traj['positions'].copy()
        velocities_raw = user_traj['velocities'].copy()
        attitudes_raw = user_traj['attitudes'].copy()

        # 生成观测数据（使用原始坐标）
        observations = self._generate_observations(
            positions_raw, sat_positions, time_gnss
        )

        # 生成IMU数据（使用原始坐标）
        imu_data = self._generate_imu_data(
            time_imu, positions_raw, velocities_raw, time_gnss
        )

        # 归一化数据
        observations_norm = self.normalizer.normalize_observations(observations)
        positions_norm = self.normalizer.normalize_position(positions_raw)
        velocities_norm = self.normalizer.normalize_velocity(velocities_raw)
        attitudes_norm = self.normalizer.normalize_attitude(attitudes_raw)
        imu_data_norm = self.normalizer.normalize_imu(imu_data)
        time_gnss_norm = self.normalizer.normalize_time(time_gnss, max_time=duration)

        # 调试：检查归一化
        if True:  # 设置为True以启用调试
            import os
            if os.environ.get('DEBUG_NORM') == '1':
                print(f"\n调试归一化:")
                print(f"  观测原始范围: [{observations.min():.2e}, {observations.max():.2e}]")
                print(f"  观测归一化范围: [{observations_norm.min():.2f}, {observations_norm.max():.2f}]")
                print(f"  前20列原始: [{observations[:, :20].min():.2e}, {observations[:, :20].max():.2e}]")
                print(f"  前20列归一化: [{observations_norm[:, :20].min():.2f}, {observations_norm[:, :20].max():.2f}]")

        return {
            'time_gnss': time_gnss_norm,
            'time_imu': time_imu,
            'positions': positions_norm,
            'velocities': velocities_norm,
            'attitudes': attitudes_norm,
            'observations': observations_norm,
            'imu_data': imu_data_norm,
            'sat_positions': sat_positions,
            'sat_velocities': sat_velocities,
            'lat0': lat0,
            'lon0': lon0,
            'alt0': alt0,
            # 保存原始数据用于评估
            'positions_raw': positions_raw,
            'velocities_raw': velocities_raw,
            'attitudes_raw': attitudes_raw
        }
    
    def _generate_user_motion(self, time_gnss, lat0, lon0, alt0):
        """生成用户运动轨迹"""
        # 转换为ECEF
        x0, y0, z0 = CoordinateTransform.lla_to_ecef(lat0, lon0, alt0)
        
        # 随机运动模式
        motion_type = np.random.choice(['circular', 'linear', 'stationary'])
        
        positions_ecef = []
        velocities_ecef = []
        attitudes = []
        
        if motion_type == 'circular':
            # 圆周运动
            radius = np.random.uniform(50, 200)
            omega = np.random.uniform(0.02, 0.1)
            
            for t in time_gnss:
                e = radius * np.cos(omega * t)
                n = radius * np.sin(omega * t)
                u = 0.0
                
                x, y, z = CoordinateTransform.enu_to_ecef(e, n, u, lat0, lon0, alt0)
                positions_ecef.append([x, y, z])
                
                ve = -radius * omega * np.sin(omega * t)
                vn = radius * omega * np.cos(omega * t)
                vu = 0.0
                velocities_ecef.append([ve, vn, vu])
                
                yaw = omega * t
                attitudes.append([0.0, 0.0, yaw])
        
        elif motion_type == 'linear':
            # 直线运动
            velocity = np.random.uniform(5, 30)  # m/s
            direction = np.random.uniform(0, 2 * np.pi)
            
            for t in time_gnss:
                e = velocity * t * np.cos(direction)
                n = velocity * t * np.sin(direction)
                u = 0.0
                
                x, y, z = CoordinateTransform.enu_to_ecef(e, n, u, lat0, lon0, alt0)
                positions_ecef.append([x, y, z])
                
                ve = velocity * np.cos(direction)
                vn = velocity * np.sin(direction)
                vu = 0.0
                velocities_ecef.append([ve, vn, vu])
                
                attitudes.append([0.0, 0.0, direction])
        
        else:  # stationary
            # 静止
            for t in time_gnss:
                positions_ecef.append([x0, y0, z0])
                velocities_ecef.append([0.0, 0.0, 0.0])
                attitudes.append([0.0, 0.0, 0.0])
        
        return {
            'positions': np.array(positions_ecef),
            'velocities': np.array(velocities_ecef),
            'attitudes': np.array(attitudes)
        }
    
    def _generate_simulated_satellites(self, time_gnss, user_positions):
        """生成模拟卫星"""
        num_sats = 8
        sat_positions = {}
        sat_velocities = {}
        
        for i in range(num_sats):
            # 随机轨道参数
            altitude = np.random.uniform(500000, 600000)  # 500-600km
            inclination = np.deg2rad(np.random.uniform(50, 55))
            
            positions = []
            velocities = []
            
            for t in time_gnss:
                # 简化的圆轨道
                omega = np.sqrt(3.986004418e14 / (6371000 + altitude)**3)
                theta = omega * t + i * 2 * np.pi / num_sats
                
                x = (6371000 + altitude) * np.cos(theta)
                y = (6371000 + altitude) * np.sin(theta) * np.cos(inclination)
                z = (6371000 + altitude) * np.sin(theta) * np.sin(inclination)
                
                positions.append([x, y, z])
                
                vx = -(6371000 + altitude) * omega * np.sin(theta)
                vy = (6371000 + altitude) * omega * np.cos(theta) * np.cos(inclination)
                vz = (6371000 + altitude) * omega * np.cos(theta) * np.sin(inclination)
                
                velocities.append([vx, vy, vz])
            
            sat_positions[f'SAT_{i+1}'] = np.array(positions)
            sat_velocities[f'SAT_{i+1}'] = np.array(velocities)
        
        return sat_positions, sat_velocities
    
    def _generate_observations(self, user_positions, sat_positions, time_gnss):
        """
        生成观测数据（修复版 - 移除位置泄漏）

        观测包含：
        - 伪距观测（带真实噪声）
        - IMU加速度（3维）
        - IMU角速度（3维）

        注意：不再包含位置信息，避免数据泄漏
        """
        num_times = len(time_gnss)
        num_sats = len(sat_positions)

        # 观测维度：伪距(num_sats) + IMU加速度(3) + IMU角速度(3)
        observations = np.zeros((num_times, num_sats + 6))

        for t in range(num_times):
            user_pos = user_positions[t]

            # 1. 伪距观测（带真实GPS噪声水平）
            for i, (name, sat_pos) in enumerate(sat_positions.items()):
                diff = sat_pos[t] - user_pos
                geom_range = np.linalg.norm(diff)

                # 检查卫星是否可见
                if geom_range > 3e7 or np.isnan(geom_range) or np.isinf(geom_range):
                    # 不可见卫星：使用典型LEO距离作为占位符
                    observations[t, i] = 2.5e7
                else:
                    # 添加钟差和真实噪声水平
                    clock_bias = 1e-6 * 299792458.0  # 1微秒钟差
                    # 真实GPS伪距噪声：使用50m（更真实的GPS噪声水平）
                    noise = np.random.randn() * 50.0
                    observations[t, i] = geom_range + clock_bias + noise

            # 2. IMU加速度观测（带噪声）
            if t > 0:
                dt = time_gnss[t] - time_gnss[t-1]
                if dt > 0:
                    # 计算加速度
                    vel_t = (user_positions[t] - user_positions[t-1]) / dt
                    if t > 1:
                        vel_t_1 = (user_positions[t-1] - user_positions[t-2]) / dt
                        acc = (vel_t - vel_t_1) / dt
                    else:
                        acc = np.zeros(3)
                    # 添加IMU加速度噪声（约0.01 m/s^2）
                    observations[t, num_sats:num_sats+3] = acc + np.random.randn(3) * 0.01
                else:
                    observations[t, num_sats:num_sats+3] = np.random.randn(3) * 0.01
            else:
                observations[t, num_sats:num_sats+3] = np.random.randn(3) * 0.01

            # 3. IMU角速度观测（带噪声）
            # 简化：使用小的随机值模拟角速度
            # 真实场景应该从姿态变化计算
            observations[t, num_sats+3:num_sats+6] = np.random.randn(3) * 0.001

        return observations
    
    def _generate_imu_data(self, time_imu, positions, velocities, time_gnss):
        """生成IMU数据"""
        # 插值到IMU采样率
        interp_pos = interp1d(time_gnss, positions, axis=0, kind='cubic', fill_value='extrapolate')
        interp_vel = interp1d(time_gnss, velocities, axis=0, kind='cubic', fill_value='extrapolate')
        
        pos_imu = interp_pos(time_imu)
        vel_imu = interp_vel(time_imu)
        
        # 计算加速度
        dt = time_imu[1] - time_imu[0]
        acc = np.gradient(vel_imu, dt, axis=0)
        acc[:, 2] += 9.81  # 重力
        
        # 角速度
        gyro = np.zeros_like(acc)
        gyro[:, 2] = np.random.uniform(-0.1, 0.1)
        
        # 添加噪声和偏差
        acc_bias = np.random.randn(3) * 0.01
        gyro_bias = np.random.randn(3) * 0.001
        
        acc += np.random.randn(*acc.shape) * 0.1 + acc_bias
        gyro += np.random.randn(*gyro.shape) * 0.01 + gyro_bias
        
        return np.hstack([acc, gyro])
    
    def _package_data(self, all_data):
        """打包数据"""
        return {
            'trajectories': all_data,
            'num_trajectories': len(all_data),
            'config': self.config
        }
    
    def save_data(self, data, filename):
        """保存数据"""
        save_path = Path('../data/training_data') / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(data, save_path)
        print(f"✓ 训练数据已保存到: {save_path}")
    
    def load_data(self, filename):
        """加载数据"""
        load_path = Path('../data/training_data') / filename

        if not load_path.exists():
            print(f"✗ 文件不存在: {load_path}")
            return None

        data = torch.load(load_path, weights_only=False)
        print(f"✓ 加载了 {data['num_trajectories']} 条轨迹")
        return data

