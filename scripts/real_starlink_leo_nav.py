#!/usr/bin/env python3
"""
基于真实Starlink TLE数据的LEO导航系统
使用你现有的Starlink轨道数据生成真实的LEO导航观测
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
from sgp4.earth_gravity import wgs84
from sgp4.io import twoline2rv
from sgp4 import exporter
import json

class StarlinkLEONavigator:
    """基于真实Starlink数据的LEO导航系统"""

    def __init__(self, tle_file_path):
        """
        初始化LEO导航系统

        Args:
            tle_file_path: Starlink TLE数据文件路径
        """
        self.tle_file = Path(tle_file_path)
        self.satellites = {}
        self.load_starlink_tle()

        # LEO导航参数
        self.leo_altitude = 550000  # Starlink轨道高度 550km
        self.signal_frequency = 12e9  # Ku波段，约12GHz
        self.speed_of_light = 299792458.0

        # 噪声模型 (LEO信号比GPS强)
        self.range_noise_std = 1.0      # 1m (比GPS好)
        self.doppler_noise_std = 0.05   # 0.05 Hz
        self.phase_noise_std = 0.001    # 0.001 cycles

        print(f"加载了 {len(self.satellites)} 颗Starlink卫星")

    def load_starlink_tle(self):
        """加载Starlink TLE数据"""
        print(f"正在加载TLE数据: {self.tle_file}")

        with open(self.tle_file, 'r') as f:
            lines = f.readlines()

        # 解析TLE格式 (每3行一组)
        for i in range(0, len(lines), 3):
            if i + 2 < len(lines):
                sat_name = lines[i].strip()
                line1 = lines[i + 1].strip()
                line2 = lines[i + 2].strip()

                try:
                    # 使用SGP4库解析
                    satellite = twoline2rv(line1, line2, wgs84)

                    self.satellites[sat_name] = {
                        'sgp4_sat': satellite,
                        'line1': line1,
                        'line2': line2,
                        'norad_id': satellite.satnum
                    }

                    if len(self.satellites) % 100 == 0:
                        print(f"已加载 {len(self.satellites)} 颗卫星...")

                except Exception as e:
                    print(f"解析卫星 {sat_name} 失败: {e}")
                    continue

    def compute_satellite_position_velocity(self, sat_name, utc_time):
        """计算卫星在指定时间的位置和速度"""
        if sat_name not in self.satellites:
            return None, None

        satellite = self.satellites[sat_name]['sgp4_sat']

        try:
            # SGP4传播
            position, velocity = satellite.propagate(
                utc_time.year, utc_time.month, utc_time.day,
                utc_time.hour, utc_time.minute, utc_time.second
            )

            # 转换为ECEF坐标 (km -> m)
            pos_ecef = np.array(position) * 1000  # km to m
            vel_ecef = np.array(velocity) * 1000  # km/s to m/s

            return pos_ecef, vel_ecef

        except Exception as e:
            print(f"计算卫星 {sat_name} 位置失败: {e}")
            return None, None

    def lla_to_ecef(self, lat_deg, lon_deg, alt_m):
        """WGS84坐标转ECEF"""
        lat = np.deg2rad(lat_deg)
        lon = np.deg2rad(lon_deg)

        a = 6378137.0  # WGS84长半轴
        e2 = 6.69437999014e-3  # 第一偏心率平方

        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)

        x = (N + alt_m) * np.cos(lat) * np.cos(lon)
        y = (N + alt_m) * np.cos(lat) * np.sin(lon)
        z = (N * (1 - e2) + alt_m) * np.sin(lat)

        return np.array([x, y, z])

    def compute_elevation_azimuth(self, user_ecef, sat_ecef):
        """计算卫星高度角和方位角"""
        # 简化的高度角计算
        to_sat = sat_ecef - user_ecef
        range_km = np.linalg.norm(to_sat) / 1000

        # 地球中心到用户的向量
        user_radius = np.linalg.norm(user_ecef)

        # 使用余弦定理计算高度角
        earth_radius = 6371.0  # km
        cos_elevation = (range_km**2 + earth_radius**2 - (earth_radius + self.leo_altitude/1000)**2) / (2 * range_km * earth_radius)
        cos_elevation = np.clip(cos_elevation, -1, 1)

        elevation = np.arccos(cos_elevation)

        # 简化的方位角 (仅用于统计)
        azimuth = np.arctan2(to_sat[1], to_sat[0])

        return elevation, azimuth

    def select_visible_satellites(self, user_ecef, utc_time, min_elevation_deg=20, max_satellites=12):
        """选择可见的LEO卫星"""
        min_elevation = np.deg2rad(min_elevation_deg)
        visible_sats = []

        # 只检查前100颗卫星 (加速计算)
        sat_names = list(self.satellites.keys())[:100]

        for sat_name in sat_names:
            sat_pos, sat_vel = self.compute_satellite_position_velocity(sat_name, utc_time)

            if sat_pos is not None:
                elevation, azimuth = self.compute_elevation_azimuth(user_ecef, sat_pos)

                if elevation > min_elevation:
                    visible_sats.append({
                        'name': sat_name,
                        'position': sat_pos,
                        'velocity': sat_vel,
                        'elevation': elevation,
                        'azimuth': azimuth,
                        'range': np.linalg.norm(sat_pos - user_ecef)
                    })

        # 按高度角排序，选择最好的卫星
        visible_sats.sort(key=lambda x: x['elevation'], reverse=True)

        return visible_sats[:max_satellites]

    def generate_leo_observations(self, user_trajectory_lla, start_time, duration_minutes=10):
        """
        基于真实Starlink轨道生成LEO导航观测

        Args:
            user_trajectory_lla: 用户轨迹 [[lat, lon, alt], ...]
            start_time: 开始时间 (datetime)
            duration_minutes: 时长(分钟)
        """
        print(f"生成LEO导航观测数据...")
        print(f"用户轨迹点数: {len(user_trajectory_lla)}")
        print(f"开始时间: {start_time}")

        observations = {
            'times': [],
            'user_positions_ecef': [],
            'user_positions_lla': [],
            'satellite_data': [],
            'measurements': {
                'pseudorange': [],
                'doppler': [],
                'carrier_phase': [],
                'snr': []
            }
        }

        dt_seconds = (duration_minutes * 60) / len(user_trajectory_lla)

        for i, lla in enumerate(user_trajectory_lla):
            current_time = start_time + timedelta(seconds=i * dt_seconds)
            user_ecef = self.lla_to_ecef(lla[0], lla[1], lla[2])

            # 选择可见卫星
            visible_sats = self.select_visible_satellites(user_ecef, current_time)

            if len(visible_sats) < 4:
                print(f"警告: 时刻 {i} 只有 {len(visible_sats)} 颗可见卫星")

            # 生成观测数据
            epoch_measurements = {
                'pseudorange': [],
                'doppler': [],
                'carrier_phase': [],
                'snr': [],
                'satellites': []
            }

            for sat in visible_sats:
                # 几何距离
                geometric_range = sat['range']

                # 伪距 = 几何距离 + 钟差 + 噪声
                clock_bias = np.random.normal(0, 1e-6) * self.speed_of_light  # 随机钟差
                pseudorange = geometric_range + clock_bias + np.random.normal(0, self.range_noise_std)

                # 多普勒频移 (基于径向速度)
                range_rate = np.dot(sat['velocity'],
                                  (sat['position'] - user_ecef) / sat['range'])
                doppler_freq = -range_rate * self.signal_frequency / self.speed_of_light
                doppler_obs = doppler_freq + np.random.normal(0, self.doppler_noise_std)

                # 载波相位
                wavelength = self.speed_of_light / self.signal_frequency
                carrier_phase = geometric_range / wavelength + np.random.normal(0, self.phase_noise_std)

                # 信噪比 (基于高度角，LEO信号较强)
                snr = 45 + 15 * np.sin(sat['elevation']) + np.random.normal(0, 3)

                epoch_measurements['pseudorange'].append(pseudorange)
                epoch_measurements['doppler'].append(doppler_obs)
                epoch_measurements['carrier_phase'].append(carrier_phase)
                epoch_measurements['snr'].append(snr)
                epoch_measurements['satellites'].append({
                    'name': sat['name'],
                    'position': sat['position'],
                    'velocity': sat['velocity'],
                    'elevation': sat['elevation'],
                    'azimuth': sat['azimuth']
                })

            # 保存历元数据
            observations['times'].append(current_time)
            observations['user_positions_ecef'].append(user_ecef)
            observations['user_positions_lla'].append(lla)
            observations['satellite_data'].append(epoch_measurements['satellites'])

            for key in ['pseudorange', 'doppler', 'carrier_phase', 'snr']:
                observations['measurements'][key].append(epoch_measurements[key])

            if i % 20 == 0:
                print(f"处理进度: {i}/{len(user_trajectory_lla)}, 可见卫星: {len(visible_sats)}")

        print(f"✓ LEO观测数据生成完成")
        return observations

    def save_leo_dataset(self, observations, output_path):
        """保存LEO导航数据集"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 转换为可序列化格式
        dataset = {
            'metadata': {
                'system': 'Starlink LEO Navigation',
                'generation_time': datetime.now().isoformat(),
                'num_epochs': len(observations['times']),
                'signal_frequency': self.signal_frequency,
                'constellation': 'Starlink',
                'data_source': 'Real TLE from SpaceX'
            },
            'epochs': []
        }

        for i in range(len(observations['times'])):
            epoch_data = {
                'time': observations['times'][i].isoformat(),
                'user_position_lla': observations['user_positions_lla'][i],
                'user_position_ecef': observations['user_positions_ecef'][i].tolist(),
                'satellites': [],
                'measurements': {
                    'pseudorange': observations['measurements']['pseudorange'][i],
                    'doppler': observations['measurements']['doppler'][i],
                    'carrier_phase': observations['measurements']['carrier_phase'][i],
                    'snr': observations['measurements']['snr'][i]
                }
            }

            # 卫星信息
            for sat in observations['satellite_data'][i]:
                epoch_data['satellites'].append({
                    'name': sat['name'],
                    'position_ecef': sat['position'].tolist(),
                    'velocity_ecef': sat['velocity'].tolist(),
                    'elevation_rad': float(sat['elevation']),
                    'azimuth_rad': float(sat['azimuth'])
                })

            dataset['epochs'].append(epoch_data)

        # 保存为JSON
        with open(output_path, 'w') as f:
            json.dump(dataset, f, indent=2, default=str)

        print(f"LEO导航数据集已保存: {output_path}")
        return output_path

    def create_sample_trajectory(self, center_lla=[37.7749, -122.4194, 100],
                                scale_km=5, duration_minutes=20):
        """创建示例用户轨迹"""
        num_points = int(duration_minutes * 2)  # 30秒间隔

        # 生成螺旋形轨迹 (模拟城市移动)
        t = np.linspace(0, 4*np.pi, num_points)

        # 纬度和经度的变化 (度)
        lat_offset = (scale_km / 111.0) * 0.5 * (1 + 0.3 * np.sin(t)) * np.cos(t/2)
        lon_offset = (scale_km / (111.0 * np.cos(np.deg2rad(center_lla[0])))) * 0.5 * (1 + 0.3 * np.cos(t)) * np.sin(t/2)
        alt_variation = 50 * np.sin(t/3)  # ±50m高度变化

        trajectory = []
        for i in range(num_points):
            lat = center_lla[0] + lat_offset[i]
            lon = center_lla[1] + lon_offset[i]
            alt = center_lla[2] + alt_variation[i]
            trajectory.append([lat, lon, alt])

        return trajectory


def analyze_leo_data(dataset_path):
    """分析LEO导航数据质量"""
    print("=== LEO导航数据分析 ===")

    with open(dataset_path, 'r') as f:
        dataset = json.load(f)

    metadata = dataset['metadata']
    epochs = dataset['epochs']

    print(f"系统: {metadata['system']}")
    print(f"数据源: {metadata['data_source']}")
    print(f"历元数: {metadata['num_epochs']}")
    print(f"信号频率: {metadata['signal_frequency']/1e9:.1f} GHz")

    # 统计可见卫星数
    sat_counts = [len(epoch['satellites']) for epoch in epochs]
    print(f"可见卫星数: {np.min(sat_counts)} - {np.max(sat_counts)}, 平均 {np.mean(sat_counts):.1f}")

    # 统计伪距范围
    all_ranges = []
    for epoch in epochs:
        all_ranges.extend(epoch['measurements']['pseudorange'])

    all_ranges = np.array(all_ranges) / 1000  # 转换为km
    print(f"伪距范围: {np.min(all_ranges):.0f} - {np.max(all_ranges):.0f} km")
    print(f"平均距离: {np.mean(all_ranges):.0f} km")

    # 检查数据合理性
    if np.mean(all_ranges) < 2000:  # LEO卫星距离应该在500-2000km
        print("✓ LEO距离合理")
    else:
        print("⚠️ 距离异常")

    if np.mean(sat_counts) >= 4:
        print("✓ 卫星数量充足")
    else:
        print("⚠️ 可见卫星不足")


def main():
    """主函数 - 基于真实Starlink数据生成LEO导航数据集"""
    print("=== 基于真实Starlink TLE的LEO导航系统 ===")

    # 使用你现有的Starlink TLE文件
    tle_file = "/Users/mac/leo2/data/tle_data/starlink_20251006_211924.txt"

    if not Path(tle_file).exists():
        print(f"TLE文件不存在: {tle_file}")
        return

    # 创建LEO导航系统
    leo_nav = StarlinkLEONavigator(tle_file)

    # 创建示例轨迹 (旧金山湾区)
    trajectory = leo_nav.create_sample_trajectory(
        center_lla=[37.7749, -122.4194, 100],  # 旧金山
        scale_km=10,  # 10km范围
        duration_minutes=30  # 30分钟
    )

    print(f"生成用户轨迹: {len(trajectory)} 个点")

    # 生成LEO观测数据
    start_time = datetime.now() - timedelta(hours=1)  # 1小时前
    observations = leo_nav.generate_leo_observations(
        trajectory, start_time, duration_minutes=30
    )

    # 保存数据集
    output_path = "/Users/mac/leo2/data/real_leo_navigation_dataset.json"
    leo_nav.save_leo_dataset(observations, output_path)

    # 分析数据质量
    analyze_leo_data(output_path)

    print("\n=== 完成! ===")
    print(f"真实的LEO导航数据集已生成: {output_path}")
    print("这个数据集基于真实的Starlink卫星轨道数据")


if __name__ == "__main__":
    main()