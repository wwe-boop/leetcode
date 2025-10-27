"""
修复的大范围数据生成器
解决数据一致性问题：位置偏移时同时重新计算观测数据
"""

import numpy as np
import torch
from .training_data_generator import TrainingDataGenerator
from .coordinate_systems import ENUCoordinateSystem


class FixedLargeRangeDataGenerator:
    """修复的大范围数据生成器"""

    def __init__(self, config=None):
        self.config = config or {}
        self.base_generator = TrainingDataGenerator(config)

    def generate_large_range_data_correct(self, num_trajectories,
                                        offset_range_km=10,
                                        duration=100,
                                        use_real_tle=True,
                                        constellation='starlink'):
        """
        正确生成大范围数据

        关键修复：位置偏移后重新计算所有观测数据

        Args:
            num_trajectories: 轨迹数量
            offset_range_km: 偏移范围（公里）
            duration: 轨迹时长（秒）
            use_real_tle: 是否使用真实TLE
            constellation: 星座名称

        Returns:
            trajectories: 修复后的轨迹数据
        """
        print(f"=== 正确生成大范围数据 ===")
        print(f"轨迹数量: {num_trajectories}")
        print(f"偏移范围: ±{offset_range_km}km")
        print(f"轨迹时长: {duration}秒")

        all_trajectories = []
        offset_range_m = offset_range_km * 1000

        # 下载TLE数据
        if use_real_tle:
            tle_data = self.base_generator.tle_downloader.download_tle(constellation, max_sats=20)
            if tle_data is None:
                print("⚠ 使用模拟TLE数据")
                use_real_tle = False

        for traj_idx in range(num_trajectories):
            if (traj_idx + 1) % 5 == 0:
                print(f"  生成轨迹 {traj_idx + 1}/{num_trajectories}")

            # 1. 生成随机偏移
            offset = np.random.uniform(-offset_range_m, offset_range_m, size=(3,))

            # 2. 根据偏移生成轨迹
            trajectory = self._generate_single_trajectory_with_offset(
                offset, duration, use_real_tle,
                tle_data if use_real_tle else None
            )

            all_trajectories.append(trajectory)

        print(f"✓ 成功生成 {len(all_trajectories)} 条修复轨迹")
        return all_trajectories

    def _generate_single_trajectory_with_offset(self, offset, duration,
                                              use_real_tle, tle_data):
        """
        在指定偏移位置生成单条轨迹

        关键：直接在偏移位置生成，而不是先生成再偏移
        """
        # 时间序列
        dt_gnss = 1.0
        time_gnss = np.arange(0, duration, dt_gnss)

        # 基础位置（随机生成）
        lat0 = np.deg2rad(np.random.uniform(-60, 60))
        lon0 = np.deg2rad(np.random.uniform(-180, 180))
        alt0 = np.random.uniform(10, 100)

        # 转换为ECEF并应用偏移
        base_ecef = self._lla_to_ecef(lat0, lon0, alt0)
        start_ecef = base_ecef + offset

        # 生成轨迹（在偏移后的位置）
        positions = self._generate_trajectory_path(start_ecef, time_gnss)

        # 生成对应的卫星位置
        sat_positions, sat_velocities = self._generate_satellite_positions(
            time_gnss, use_real_tle, tle_data
        )

        # 重新计算观测数据（基于新位置）
        observations = self._generate_observations_correct(
            positions, sat_positions, time_gnss
        )

        # 生成IMU数据
        velocities = np.gradient(positions, dt_gnss, axis=0)
        imu_data = self._generate_imu_data_simple(positions, velocities, time_gnss)

        return {
            'positions': positions,
            'velocities': velocities,
            'observations': observations,
            'imu_data': imu_data,
            'time_gnss': time_gnss,
            'satellite_positions': sat_positions,
            'offset_applied': offset
        }

    def _lla_to_ecef(self, lat, lon, alt):
        """LLA转ECEF"""
        a = 6378137.0  # WGS84长半轴
        e2 = 0.00669437999014  # 偏心率平方

        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)

        x = (N + alt) * np.cos(lat) * np.cos(lon)
        y = (N + alt) * np.cos(lat) * np.sin(lon)
        z = (N * (1 - e2) + alt) * np.sin(lat)

        return np.array([x, y, z])

    def _generate_trajectory_path(self, start_pos, time_gnss):
        """生成轨迹路径"""
        num_points = len(time_gnss)
        positions = np.zeros((num_points, 3))

        # 简单的随机游走轨迹
        positions[0] = start_pos

        for i in range(1, num_points):
            # 添加小的随机移动
            random_move = np.random.randn(3) * 100.0  # 100m标准差
            positions[i] = positions[i-1] + random_move

        return positions

    def _generate_satellite_positions(self, time_gnss, use_real_tle, tle_data):
        """生成卫星位置（重用基础生成器的方法）"""
        if use_real_tle and tle_data is not None:
            # 这里应该调用真实TLE数据生成方法，先用模拟数据
            return self._generate_simulated_satellites_simple(time_gnss)
        else:
            return self._generate_simulated_satellites_simple(time_gnss)

    def _generate_simulated_satellites_simple(self, time_gnss):
        """生成简化的模拟卫星位置"""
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

    def _generate_observations_correct(self, user_positions, sat_positions, time_gnss):
        """
        正确生成观测数据

        关键：基于实际用户位置重新计算所有伪距
        """
        num_times = len(time_gnss)
        num_sats = len(sat_positions)

        # 观测维度：伪距(num_sats) + IMU加速度(3) + IMU角速度(3)
        observations = np.zeros((num_times, num_sats + 6))

        print(f"  重新计算 {num_times} 个时刻的观测数据...")

        for t in range(num_times):
            user_pos = user_positions[t]

            # 1. 重新计算伪距观测
            for i, (sat_name, sat_pos) in enumerate(sat_positions.items()):
                diff = sat_pos[t] - user_pos
                geom_range = np.linalg.norm(diff)

                # 检查卫星可见性
                if geom_range > 3e7 or np.isnan(geom_range) or np.isinf(geom_range):
                    observations[t, i] = 2.5e7  # 不可见卫星的占位符
                else:
                    # 添加钟差和真实噪声
                    clock_bias = 1e-6 * 299792458.0  # 1微秒钟差
                    noise = np.random.randn() * 50.0  # 50m GPS噪声
                    observations[t, i] = geom_range + clock_bias + noise

            # 2. IMU加速度观测
            if t > 1:
                dt = time_gnss[t] - time_gnss[t-1]
                vel_curr = (user_positions[t] - user_positions[t-1]) / dt
                vel_prev = (user_positions[t-1] - user_positions[t-2]) / dt
                acc = (vel_curr - vel_prev) / dt
                observations[t, num_sats:num_sats+3] = acc + np.random.randn(3) * 0.01
            else:
                observations[t, num_sats:num_sats+3] = np.random.randn(3) * 0.01

            # 3. IMU角速度观测
            observations[t, num_sats+3:num_sats+6] = np.random.randn(3) * 0.001

        return observations

    def _generate_imu_data_simple(self, positions, velocities, time_gnss):
        """生成简化的IMU数据"""
        dt = time_gnss[1] - time_gnss[0]

        # 计算加速度
        accelerations = np.gradient(velocities, dt, axis=0)
        accelerations[:, 2] += 9.81  # 添加重力

        # 角速度（简化）
        angular_velocities = np.random.randn(len(time_gnss), 3) * 0.001

        # 合并IMU数据
        imu_data = np.hstack([accelerations, angular_velocities])

        # 添加IMU噪声和偏差
        acc_noise = np.random.randn(*accelerations.shape) * 0.01
        gyro_noise = np.random.randn(*angular_velocities.shape) * 0.001

        imu_data[:, :3] += acc_noise
        imu_data[:, 3:] += gyro_noise

        return imu_data

    def convert_to_enu(self, trajectories, ref_pos):
        """转换到ENU坐标系"""
        enu_system = ENUCoordinateSystem(ref_pos)
        enu_trajectories = []

        for traj in trajectories:
            # 转换位置 - 直接使用ecef_to_enu方法
            pos_ecef = torch.tensor(traj['positions'], dtype=torch.float32)
            pos_enu = enu_system.ecef_to_enu(pos_ecef).numpy()

            # 转换速度 - 只需要旋转，不需要平移
            vel_ecef = traj['velocities']
            vel_enu = []

            R = enu_system.rotation_matrix.numpy() if hasattr(enu_system.rotation_matrix, 'numpy') else enu_system.rotation_matrix

            for vel in vel_ecef:
                # 速度只需要旋转
                enu_vel = R.T @ vel
                vel_enu.append(enu_vel)

            vel_enu = np.array(vel_enu)

            # 创建ENU轨迹
            enu_traj = {
                'positions': pos_enu,
                'velocities': vel_enu,
                'observations': traj['observations'],
                'imu_data': traj['imu_data'],
                'time_gnss': traj['time_gnss'],
                'satellite_positions': traj['satellite_positions'],
                'offset_applied': traj.get('offset_applied', np.zeros(3))
            }

            enu_trajectories.append(enu_traj)

        return enu_trajectories

    def validate_data_consistency(self, trajectories, tolerance=1000.0):
        """
        验证数据一致性

        检查位置和观测数据是否匹配
        """
        print("\n=== 数据一致性验证 ===")

        inconsistent_count = 0
        total_observations = 0

        for traj_idx, traj in enumerate(trajectories):
            positions = traj['positions']
            observations = traj['observations']
            sat_positions = traj['satellite_positions']

            num_sats = len(sat_positions)

            for t in range(len(positions)):
                user_pos = positions[t]

                for i, (sat_name, sat_pos) in enumerate(sat_positions.items()):
                    # 计算真实距离
                    true_range = np.linalg.norm(sat_pos[t] - user_pos)
                    # 观测距离（去除钟差和噪声的近似）
                    obs_range = observations[t, i] - 1e-6 * 299792458.0

                    # 检查一致性
                    if abs(true_range - obs_range) > tolerance:
                        inconsistent_count += 1

                    total_observations += 1

        consistency_rate = (total_observations - inconsistent_count) / total_observations * 100

        print(f"总观测数: {total_observations}")
        print(f"不一致观测数: {inconsistent_count}")
        print(f"一致性率: {consistency_rate:.2f}%")

        if consistency_rate > 90:
            print("✅ 数据一致性良好")
        else:
            print("❌ 数据一致性存在问题")

        return consistency_rate