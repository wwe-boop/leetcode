#!/usr/bin/env python3
"""
改进的GNSS数据生成器
基于真实卫星星历和物理一致性原则
解决原始合成数据的问题
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import json

class RealisticGNSSDataGenerator:
    """基于真实物理模型的GNSS数据生成器"""

    def __init__(self):
        # GPS星座参数 (简化的标准轨道参数)
        self.gps_constellation = self._create_standard_gps_constellation()

        # 物理常数
        self.SPEED_OF_LIGHT = 299792458.0  # m/s
        self.GPS_L1_FREQ = 1575.42e6       # Hz
        self.EARTH_RADIUS = 6378137.0      # m
        self.GPS_ORBIT_RADIUS = 26560000.0 # m

        # 噪声模型参数
        self.pseudorange_noise_std = 3.0   # m
        self.carrier_phase_noise_std = 0.003  # cycles
        self.doppler_noise_std = 0.1       # Hz

    def _create_standard_gps_constellation(self):
        """创建标准GPS星座配置"""
        constellation = {}

        # 6个轨道面，每面4颗卫星
        orbit_planes = 6
        sats_per_plane = 4

        for plane in range(orbit_planes):
            for sat in range(sats_per_plane):
                prn = plane * sats_per_plane + sat + 1
                if prn > 32:  # GPS标准PRN范围1-32
                    break

                constellation[f'G{prn:02d}'] = {
                    'prn': prn,
                    'orbit_plane': plane,
                    'satellite_index': sat,
                    # 轨道倾角 55度
                    'inclination': np.deg2rad(55.0),
                    # 轨道面均匀分布
                    'raan': np.deg2rad(plane * 60.0),  # 每60度一个轨道面
                    # 卫星在轨道面内均匀分布
                    'mean_anomaly_epoch': np.deg2rad(sat * 90.0),
                    # 半长轴
                    'semi_major_axis': 26560000.0,  # m
                    # 偏心率 (GPS轨道接近圆形)
                    'eccentricity': 0.02,
                    # 近地点幅角
                    'argument_of_perigee': np.deg2rad(0.0)
                }

        return constellation

    def _compute_satellite_position(self, sat_params, gps_time):
        """计算卫星在ECEF坐标系中的位置"""
        # 简化的开普勒轨道计算
        a = sat_params['semi_major_axis']
        e = sat_params['eccentricity']
        i = sat_params['inclination']
        omega = sat_params['raan']
        w = sat_params['argument_of_perigee']
        M0 = sat_params['mean_anomaly_epoch']

        # GPS平均运动
        mu = 3.986005e14  # m^3/s^2
        n = np.sqrt(mu / a**3)

        # 平近点角
        M = M0 + n * gps_time

        # 求解偏近点角 (简化方法)
        E = M
        for _ in range(5):  # 牛顿迭代
            E = M + e * np.sin(E)

        # 真近点角
        nu = 2 * np.arctan(np.sqrt((1 + e) / (1 - e)) * np.tan(E / 2))

        # 轨道半径
        r = a * (1 - e * np.cos(E))

        # 轨道平面坐标
        x_orbit = r * np.cos(nu)
        y_orbit = r * np.sin(nu)

        # 转换到ECEF坐标系
        cos_omega = np.cos(omega)
        sin_omega = np.sin(omega)
        cos_i = np.cos(i)
        sin_i = np.sin(i)
        cos_w = np.cos(w)
        sin_w = np.sin(w)

        # 旋转矩阵
        x_ecef = (cos_omega * cos_w - sin_omega * sin_w * cos_i) * x_orbit + \
                (-cos_omega * sin_w - sin_omega * cos_w * cos_i) * y_orbit

        y_ecef = (sin_omega * cos_w + cos_omega * sin_w * cos_i) * x_orbit + \
                (-sin_omega * sin_w + cos_omega * cos_w * cos_i) * y_orbit

        z_ecef = (sin_w * sin_i) * x_orbit + (cos_w * sin_i) * y_orbit

        return np.array([x_ecef, y_ecef, z_ecef])

    def _lla_to_ecef(self, lat, lon, alt):
        """WGS84坐标转ECEF"""
        a = 6378137.0  # 长半轴
        e2 = 6.69437999014e-3  # 第一偏心率平方

        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)

        x = (N + alt) * np.cos(lat) * np.cos(lon)
        y = (N + alt) * np.cos(lat) * np.sin(lon)
        z = (N * (1 - e2) + alt) * np.sin(lat)

        return np.array([x, y, z])

    def _compute_geometric_range(self, user_pos, sat_pos):
        """计算几何距离"""
        return np.linalg.norm(sat_pos - user_pos)

    def _compute_elevation_azimuth(self, user_pos, sat_pos):
        """计算高度角和方位角"""
        # 转换为ENU坐标系 (简化计算)
        delta = sat_pos - user_pos
        range_vector = delta / np.linalg.norm(delta)

        # 简化的高度角计算
        elevation = np.arcsin(range_vector[2])
        azimuth = np.arctan2(range_vector[1], range_vector[0])

        return elevation, azimuth

    def generate_realistic_trajectory(self, center_lla, scale_meters, duration_seconds,
                                    motion_type='vehicle'):
        """生成真实的用户轨迹"""
        dt = 1.0  # 1秒采样
        times = np.arange(0, duration_seconds, dt)

        # 轨迹类型参数
        if motion_type == 'pedestrian':
            velocity_scale = 1.5  # m/s
            acceleration_scale = 0.3  # m/s²
        elif motion_type == 'vehicle':
            velocity_scale = 15.0  # m/s
            acceleration_scale = 2.0  # m/s²
        else:  # 'aircraft'
            velocity_scale = 100.0  # m/s
            acceleration_scale = 5.0  # m/s²

        # 生成平滑的轨迹
        num_points = len(times)

        # 在局部ENU坐标系中生成轨迹
        # 使用三角函数组合生成平滑路径
        t_norm = times / duration_seconds

        # 主要运动方向 (例如向东北方向)
        main_direction = np.array([1.0, 1.0, 0.0])
        main_direction = main_direction / np.linalg.norm(main_direction)

        # 距离缩放
        distance = scale_meters * t_norm

        # 添加转弯和高度变化
        lateral_offset = scale_meters * 0.1 * np.sin(4 * np.pi * t_norm)
        height_variation = 20 * np.sin(2 * np.pi * t_norm)  # ±20m高度变化

        # ENU轨迹
        enu_trajectory = np.zeros((num_points, 3))
        enu_trajectory[:, 0] = distance * main_direction[0] + lateral_offset  # East
        enu_trajectory[:, 1] = distance * main_direction[1]  # North
        enu_trajectory[:, 2] = height_variation  # Up

        # 转换为ECEF
        center_ecef = self._lla_to_ecef(
            np.deg2rad(center_lla[0]),
            np.deg2rad(center_lla[1]),
            center_lla[2]
        )

        # 简化的ENU到ECEF转换 (假设小范围内线性)
        ecef_trajectory = np.zeros((num_points, 3))
        lat_rad = np.deg2rad(center_lla[0])
        lon_rad = np.deg2rad(center_lla[1])

        # 转换矩阵 (ENU到ECEF)
        cos_lat = np.cos(lat_rad)
        sin_lat = np.sin(lat_rad)
        cos_lon = np.cos(lon_rad)
        sin_lon = np.sin(lon_rad)

        for i, enu in enumerate(enu_trajectory):
            # ENU到ECEF的近似转换
            dx = -sin_lon * enu[0] - sin_lat * cos_lon * enu[1] + cos_lat * cos_lon * enu[2]
            dy = cos_lon * enu[0] - sin_lat * sin_lon * enu[1] + cos_lat * sin_lon * enu[2]
            dz = cos_lat * enu[1] + sin_lat * enu[2]

            ecef_trajectory[i] = center_ecef + np.array([dx, dy, dz])

        return ecef_trajectory, times

    def generate_observations(self, user_trajectory, times, min_elevation_deg=10):
        """生成GNSS观测数据"""
        num_epochs = len(times)
        min_elevation = np.deg2rad(min_elevation_deg)

        observations = {
            'time': times,
            'user_position': user_trajectory,
            'satellites': {},
            'pseudorange': {},
            'carrier_phase': {},
            'doppler': {},
            'snr': {},
            'elevation': {},
            'azimuth': {}
        }

        # 为每个历元计算观测
        for epoch_idx, (t, user_pos) in enumerate(zip(times, user_trajectory)):
            visible_sats = []

            for sat_name, sat_params in self.gps_constellation.items():
                # 计算卫星位置
                sat_pos = self._compute_satellite_position(sat_params, t)

                # 计算高度角和方位角
                elevation, azimuth = self._compute_elevation_azimuth(user_pos, sat_pos)

                # 只保留高度角大于阈值的卫星
                if elevation > min_elevation:
                    visible_sats.append(sat_name)

                    # 保存卫星位置
                    if sat_name not in observations['satellites']:
                        observations['satellites'][sat_name] = []
                    observations['satellites'][sat_name].append(sat_pos)

                    # 计算几何距离
                    geometric_range = self._compute_geometric_range(user_pos, sat_pos)

                    # 生成伪距观测 (几何距离 + 钟差 + 噪声)
                    clock_bias = 1e-6 * self.SPEED_OF_LIGHT  # 1微秒钟差
                    pseudorange = geometric_range + clock_bias + \
                                np.random.normal(0, self.pseudorange_noise_std)

                    # 生成载波相位观测
                    wavelength = self.SPEED_OF_LIGHT / self.GPS_L1_FREQ
                    carrier_phase = geometric_range / wavelength + \
                                  np.random.normal(0, self.carrier_phase_noise_std)

                    # 生成多普勒观测 (简化为0 + 噪声)
                    doppler = np.random.normal(0, self.doppler_noise_std)

                    # 生成信噪比 (基于高度角)
                    snr = 45 + 10 * np.sin(elevation) + np.random.normal(0, 2)

                    # 保存观测数据
                    for obs_type, value in [
                        ('pseudorange', pseudorange),
                        ('carrier_phase', carrier_phase),
                        ('doppler', doppler),
                        ('snr', snr),
                        ('elevation', elevation),
                        ('azimuth', azimuth)
                    ]:
                        if sat_name not in observations[obs_type]:
                            observations[obs_type][sat_name] = []
                        observations[obs_type][sat_name].append(value)

            # 确保每个历元至少有4颗卫星
            if len(visible_sats) < 4:
                print(f"警告: 历元 {epoch_idx} 只有 {len(visible_sats)} 颗可见卫星")

        return observations

    def create_training_dataset(self, num_trajectories=10, trajectory_configs=None):
        """创建训练数据集"""
        if trajectory_configs is None:
            # 默认配置: 多种场景
            trajectory_configs = [
                {'center_lla': [37.7749, -122.4194, 100], 'scale': 500, 'duration': 120, 'type': 'vehicle'},
                {'center_lla': [40.7128, -74.0060, 50], 'scale': 200, 'duration': 180, 'type': 'pedestrian'},
                {'center_lla': [51.5074, -0.1278, 200], 'scale': 1000, 'duration': 300, 'type': 'vehicle'},
                {'center_lla': [35.6762, 139.6503, 30], 'scale': 300, 'duration': 150, 'type': 'pedestrian'},
                {'center_lla': [48.8566, 2.3522, 80], 'scale': 800, 'duration': 240, 'type': 'vehicle'},
            ]

        dataset = {
            'trajectories': [],
            'metadata': {
                'generation_time': datetime.now().isoformat(),
                'generator_version': '2.0',
                'description': 'Physically consistent GNSS data'
            }
        }

        print(f"生成 {num_trajectories} 条真实GNSS轨迹...")

        for i in range(num_trajectories):
            config = trajectory_configs[i % len(trajectory_configs)]

            print(f"轨迹 {i+1}/{num_trajectories}: {config['type']}, {config['scale']}m")

            # 生成轨迹
            trajectory, times = self.generate_realistic_trajectory(
                config['center_lla'],
                config['scale'],
                config['duration'],
                config['type']
            )

            # 生成观测
            observations = self.generate_observations(trajectory, times)

            # 打包数据
            traj_data = {
                'id': i,
                'config': config,
                'trajectory': trajectory,
                'times': times,
                'observations': observations,
                'stats': self._compute_trajectory_stats(observations)
            }

            dataset['trajectories'].append(traj_data)

        print(f"✓ 数据集生成完成，共 {len(dataset['trajectories'])} 条轨迹")
        return dataset

    def _compute_trajectory_stats(self, observations):
        """计算轨迹统计信息"""
        num_epochs = len(observations['time'])
        satellites_per_epoch = []

        for epoch in range(num_epochs):
            sat_count = 0
            for sat_name in observations['satellites']:
                if len(observations['satellites'][sat_name]) > epoch:
                    sat_count += 1
            satellites_per_epoch.append(sat_count)

        return {
            'num_epochs': int(num_epochs),
            'avg_satellites': float(np.mean(satellites_per_epoch)),
            'min_satellites': int(np.min(satellites_per_epoch)),
            'max_satellites': int(np.max(satellites_per_epoch))
        }

    def save_dataset(self, dataset, output_dir):
        """保存数据集"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存每条轨迹为单独文件
        for i, traj in enumerate(dataset['trajectories']):
            traj_file = output_dir / f"trajectory_{i:03d}.npz"

            # 准备保存的数据
            save_data = {
                'trajectory': traj['trajectory'],
                'times': traj['times'],
                'config': json.dumps(traj['config']),
                'stats': json.dumps(traj['stats'])
            }

            # 添加观测数据
            for obs_type in ['pseudorange', 'carrier_phase', 'elevation', 'azimuth']:
                # 转换为固定大小的数组
                obs_matrix = self._observations_to_matrix(traj['observations'][obs_type])
                save_data[obs_type] = obs_matrix

            # 卫星位置
            sat_positions = self._satellite_positions_to_matrix(traj['observations']['satellites'])
            save_data['satellite_positions'] = sat_positions

            np.savez_compressed(traj_file, **save_data)

        # 保存数据集元数据
        metadata_file = output_dir / "dataset_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(dataset['metadata'], f, indent=2)

        print(f"数据集已保存到: {output_dir}")

    def _observations_to_matrix(self, obs_dict, max_sats=12):
        """将观测字典转换为矩阵"""
        sat_names = sorted(obs_dict.keys())[:max_sats]
        max_epochs = max(len(obs_dict[sat]) for sat in sat_names)

        matrix = np.full((max_epochs, max_sats), np.nan)

        for sat_idx, sat_name in enumerate(sat_names):
            obs_data = obs_dict[sat_name]
            matrix[:len(obs_data), sat_idx] = obs_data

        return matrix

    def _satellite_positions_to_matrix(self, sat_dict, max_sats=12):
        """将卫星位置转换为矩阵"""
        sat_names = sorted(sat_dict.keys())[:max_sats]
        max_epochs = max(len(sat_dict[sat]) for sat in sat_names)

        matrix = np.full((max_epochs, max_sats, 3), np.nan)

        for sat_idx, sat_name in enumerate(sat_names):
            sat_positions = np.array(sat_dict[sat_name])
            matrix[:len(sat_positions), sat_idx, :] = sat_positions

        return matrix


def main():
    """主函数 - 生成改进的GNSS数据集"""
    print("=== 真实GNSS数据生成器 ===")

    generator = RealisticGNSSDataGenerator()

    # 生成数据集
    dataset = generator.create_training_dataset(
        num_trajectories=20,
        trajectory_configs=None  # 使用默认配置
    )

    # 保存数据集
    output_dir = Path("./data/realistic_gnss_dataset")
    generator.save_dataset(dataset, output_dir)

    print("\n=== 数据集统计 ===")
    for i, traj in enumerate(dataset['trajectories']):
        stats = traj['stats']
        print(f"轨迹 {i}: {stats['num_epochs']} 个历元, "
              f"平均 {stats['avg_satellites']:.1f} 颗卫星")


if __name__ == "__main__":
    main()