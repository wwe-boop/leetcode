"""
改进的训练数据生成器
修复数据质量问题，支持大范围定位训练
"""

import numpy as np
import torch


class ImprovedDataGenerator:
    """改进的数据生成器（独立实现）"""

    def __init__(self, config=None):
        self.config = config or {}
        # 移除依赖，使用独立实现

    def generate_multi_scale_training_data(self,
                                          num_trajectories_per_scale=20,
                                          scales=[100, 500, 2000],  # 从100m到2km
                                          duration=120,
                                          min_satellites=6):
        """
        生成多尺度训练数据

        Args:
            num_trajectories_per_scale: 每个尺度的轨迹数量
            scales: 不同的空间尺度（米）
            duration: 轨迹时长（秒）
            min_satellites: 最少卫星数量

        Returns:
            training_data: 多尺度训练数据
        """
        print("=== 生成多尺度训练数据 ===")
        all_trajectories = []

        for scale in scales:
            print(f"\n生成 {scale}m 尺度数据...")

            # 为每个尺度生成数据
            scale_trajectories = self._generate_scale_specific_data(
                num_trajectories=num_trajectories_per_scale,
                spatial_scale=scale,
                duration=duration,
                min_satellites=min_satellites
            )

            all_trajectories.extend(scale_trajectories)

        print(f"\n✓ 总共生成 {len(all_trajectories)} 条轨迹")

        return self._package_training_data(all_trajectories)

    def _generate_scale_specific_data(self, num_trajectories, spatial_scale,
                                    duration, min_satellites):
        """生成特定尺度的数据"""
        trajectories = []
        attempts = 0
        max_attempts = num_trajectories * 3

        while len(trajectories) < num_trajectories and attempts < max_attempts:
            attempts += 1

            # 生成单条轨迹
            traj = self._generate_single_high_quality_trajectory(
                spatial_scale=spatial_scale,
                duration=duration
            )

            # 质量检查
            if self._validate_trajectory_quality(traj, min_satellites):
                trajectories.append(traj)
                if len(trajectories) % 5 == 0:
                    print(f"  已生成 {len(trajectories)}/{num_trajectories} 条高质量轨迹")

        if len(trajectories) < num_trajectories:
            print(f"  ⚠ 警告：只生成了 {len(trajectories)}/{num_trajectories} 条轨迹")

        return trajectories

    def _generate_single_high_quality_trajectory(self, spatial_scale, duration):
        """生成单条高质量轨迹"""
        # 时间序列
        dt_gnss = 1.0
        time_gnss = np.arange(0, duration, dt_gnss)

        # 随机起始位置
        lat0 = np.deg2rad(np.random.uniform(-60, 60))
        lon0 = np.deg2rad(np.random.uniform(-180, 180))
        alt0 = np.random.uniform(10, 1000)

        # 转换为ECEF
        base_ecef = self._lla_to_ecef(lat0, lon0, alt0)

        # 生成在指定尺度范围内的轨迹
        positions = self._generate_realistic_trajectory(base_ecef, time_gnss, spatial_scale)

        # 生成高质量卫星数据
        sat_positions, sat_velocities = self._generate_high_quality_satellites(
            time_gnss, user_positions=positions
        )

        # 生成一致的观测数据（返回所选卫星顺序）
        observations, chosen_sat_names = self._generate_consistent_observations(
            positions, sat_positions, time_gnss
        )

        # 将所选10颗卫星的位置按时间堆叠为 (T, 10, 3)
        sat_positions_seq = np.stack([
            np.stack([sat_positions[name][t] for name in chosen_sat_names], axis=0)
            for t in range(len(time_gnss))
        ], axis=0)

        # 生成真实的IMU数据
        velocities = np.gradient(positions, dt_gnss, axis=0)
        imu_data = self._generate_realistic_imu_data(positions, velocities, time_gnss)

        # 基于伪距差分近似伪距率（稳健、简单）
        pr = observations[:, :10]
        dt = np.diff(time_gnss, prepend=time_gnss[0])
        dt[dt == 0] = 1.0
        pr_rate = np.vstack([np.zeros((1, pr.shape[1])), (pr[1:] - pr[:-1]) / dt[1:, None]])

        return {
            'positions': positions,
            'velocities': velocities,
            'observations': observations,
            'imu_data': imu_data,
            'time_gnss': time_gnss,
            'satellite_positions': sat_positions,
            'sat_positions_seq': sat_positions_seq,  # (T, 10, 3)
            'chosen_sat_names': chosen_sat_names,    # 长度10
            'pseudorange_rate_seq': pr_rate,         # (T,10)
            'spatial_scale': spatial_scale
        }

    def _generate_realistic_trajectory(self, base_ecef, time_gnss, spatial_scale):
        """生成真实的用户轨迹"""
        num_points = len(time_gnss)
        positions = np.zeros((num_points, 3))
        positions[0] = base_ecef

        # 根据尺度设定运动参数
        if spatial_scale <= 200:
            # 小尺度：步行/慢速移动
            velocity_std = 2.0  # m/s
            acceleration_std = 0.5  # m/s²
        elif spatial_scale <= 1000:
            # 中尺度：车辆移动
            velocity_std = 10.0  # m/s
            acceleration_std = 2.0  # m/s²
        else:
            # 大尺度：快速移动
            velocity_std = 25.0  # m/s
            acceleration_std = 5.0  # m/s²

        # 生成平滑的随机游走轨迹
        dt = time_gnss[1] - time_gnss[0]
        velocity = np.random.randn(3) * velocity_std

        for i in range(1, num_points):
            # 添加随机加速度
            acceleration = np.random.randn(3) * acceleration_std
            velocity += acceleration * dt

            # 限制速度幅度
            speed = np.linalg.norm(velocity)
            max_speed = velocity_std * 3
            if speed > max_speed:
                velocity = velocity / speed * max_speed

            # 更新位置
            positions[i] = positions[i-1] + velocity * dt

        # 确保轨迹在指定尺度范围内
        trajectory_range = np.max(positions, axis=0) - np.min(positions, axis=0)
        current_scale = np.linalg.norm(trajectory_range)

        if current_scale > 0:
            scale_factor = spatial_scale / current_scale * 0.8  # 留一些余量
            center = np.mean(positions, axis=0)
            positions = center + (positions - center) * scale_factor

        return positions

    def _generate_high_quality_satellites(self, time_gnss, user_positions):
        """生成高质量卫星数据"""
        num_sats = 12  # 增加卫星数量
        sat_positions = {}
        sat_velocities = {}

        for i in range(num_sats):
            # 随机轨道参数（更真实的LEO参数）
            altitude = np.random.uniform(400000, 800000)  # 400-800km
            inclination = np.deg2rad(np.random.uniform(45, 65))
            raan = np.random.uniform(0, 2*np.pi)  # 升交点赤经

            positions = []
            velocities = []

            for t in time_gnss:
                # 更真实的轨道计算
                omega = np.sqrt(3.986004418e14 / (6371000 + altitude)**3)
                theta = omega * t + i * 2 * np.pi / num_sats + raan

                # 考虑轨道倾角
                x = (6371000 + altitude) * (np.cos(theta) * np.cos(raan) -
                                           np.sin(theta) * np.sin(raan) * np.cos(inclination))
                y = (6371000 + altitude) * (np.cos(theta) * np.sin(raan) +
                                           np.sin(theta) * np.cos(raan) * np.cos(inclination))
                z = (6371000 + altitude) * np.sin(theta) * np.sin(inclination)

                positions.append([x, y, z])

                # 速度计算
                vx = -(6371000 + altitude) * omega * (np.sin(theta) * np.cos(raan) +
                                                     np.cos(theta) * np.sin(raan) * np.cos(inclination))
                vy = -(6371000 + altitude) * omega * (np.sin(theta) * np.sin(raan) -
                                                     np.cos(theta) * np.cos(raan) * np.cos(inclination))
                vz = (6371000 + altitude) * omega * np.cos(theta) * np.sin(inclination)

                velocities.append([vx, vy, vz])

            sat_positions[f'SAT_{i+1}'] = np.array(positions)
            sat_velocities[f'SAT_{i+1}'] = np.array(velocities)

        # 过滤不可见卫星（放宽要求）
        return self._filter_visible_satellites_relaxed(sat_positions, sat_velocities, user_positions)

    def _filter_visible_satellites_relaxed(self, sat_positions, sat_velocities, user_positions):
        """过滤可见卫星（放宽要求：高度角>0度）"""
        filtered_sat_pos = {}
        filtered_sat_vel = {}

        for sat_name, sat_pos in sat_positions.items():
            visible_times = []

            for t, user_pos in enumerate(user_positions):
                # 计算高度角
                sat_vector = sat_pos[t] - user_pos
                sat_distance = np.linalg.norm(sat_vector)

                # 地心到用户的向量
                user_distance = np.linalg.norm(user_pos)

                # 计算高度角
                cos_elevation = np.dot(sat_vector, user_pos) / (sat_distance * user_distance)
                elevation = np.pi/2 - np.arccos(np.clip(cos_elevation, -1, 1))

                # 放宽要求：高度角>0度且距离合理
                if elevation > 0 and sat_distance < 3000000:  # <3000km
                    visible_times.append(t)

            # 只要有30%时间可见就保留
            if len(visible_times) > len(user_positions) * 0.3:
                filtered_sat_pos[sat_name] = sat_positions[sat_name]
                filtered_sat_vel[sat_name] = sat_velocities[sat_name]

        # 确保至少有4颗卫星
        if len(filtered_sat_pos) < 4:
            # 如果过滤后卫星太少，返回前4颗卫星
            sat_names = list(sat_positions.keys())[:4]
            for sat_name in sat_names:
                filtered_sat_pos[sat_name] = sat_positions[sat_name]
                filtered_sat_vel[sat_name] = sat_velocities[sat_name]

        return filtered_sat_pos, filtered_sat_vel

    def _filter_visible_satellites(self, sat_positions, sat_velocities, user_positions):
        """过滤可见卫星（高度角>10度）"""
        filtered_sat_pos = {}
        filtered_sat_vel = {}

        for sat_name, sat_pos in sat_positions.items():
            visible_times = []

            for t, user_pos in enumerate(user_positions):
                # 计算高度角
                sat_vector = sat_pos[t] - user_pos
                sat_distance = np.linalg.norm(sat_vector)

                # 地心到用户的向量
                user_distance = np.linalg.norm(user_pos)

                # 计算高度角
                cos_elevation = np.dot(sat_vector, user_pos) / (sat_distance * user_distance)
                elevation = np.pi/2 - np.arccos(np.clip(cos_elevation, -1, 1))

                # 高度角>10度且距离合理
                if elevation > np.deg2rad(10) and sat_distance < 2000000:  # <2000km
                    visible_times.append(t)

            # 只保留大部分时间可见的卫星
            if len(visible_times) > len(user_positions) * 0.7:
                filtered_sat_pos[sat_name] = sat_positions[sat_name]
                filtered_sat_vel[sat_name] = sat_velocities[sat_name]

        return filtered_sat_pos, filtered_sat_vel

    def _generate_consistent_observations(self, user_positions, sat_positions, time_gnss):
        """生成一致的观测数据（固定维度），并返回所选卫星顺序

        Returns:
            observations: (T, 18)
            chosen_sat_names: list[str] 长度10
        """
        num_times = len(time_gnss)
        max_sats = 10  # 固定使用10颗卫星

        # 确保有足够的卫星
        sat_names = list(sat_positions.keys())
        while len(sat_names) < max_sats:
            # 复制现有卫星填充
            sat_names.extend(sat_names[:max_sats - len(sat_names)])
        sat_names = sat_names[:max_sats]  # 取前10颗

        # 观测维度：伪距(10) + IMU加速度(3) + IMU角速度(3) + 时间(1) + 位置噪声(1) = 18
        observations = np.zeros((num_times, 18))

        for t in range(num_times):
            user_pos = user_positions[t]

            # 1. 伪距观测（前10维）
            for i in range(max_sats):
                sat_name = sat_names[i]
                sat_pos = sat_positions[sat_name]

                diff = sat_pos[t] - user_pos
                geom_range = np.linalg.norm(diff)

                # 添加真实的GPS误差源（为便于几何残差收敛，暂不加入接收机钟差）
                clock_bias = 0.0  # 如需模拟可调回 ~ 1e-6 * c
                ionosphere_delay = np.random.randn() * 5.0  # 电离层延迟
                troposphere_delay = np.random.randn() * 2.0  # 对流层延迟
                multipath_error = np.random.randn() * 3.0  # 多路径误差
                thermal_noise = np.random.randn() * 1.0  # 热噪声

                # 总伪距
                pseudorange = (geom_range + clock_bias + ionosphere_delay +
                             troposphere_delay + multipath_error + thermal_noise)

                observations[t, i] = pseudorange

            # 2. IMU数据（从真实运动计算）
            if t > 1:
                dt = time_gnss[t] - time_gnss[t-1]
                vel_curr = (user_positions[t] - user_positions[t-1]) / dt
                vel_prev = (user_positions[t-1] - user_positions[t-2]) / dt
                acc = (vel_curr - vel_prev) / dt

                # 添加IMU噪声
                acc_noise = np.random.randn(3) * 0.1  # 更真实的加速度计噪声
                observations[t, 10:13] = acc + acc_noise
            else:
                observations[t, 10:13] = np.random.randn(3) * 0.1

            # 3. 角速度（简化）
            gyro_noise = np.random.randn(3) * 0.01
            observations[t, 13:16] = gyro_noise

            # 4. 时间戳
            observations[t, 16] = time_gnss[t]

            # 5. 额外噪声
            observations[t, 17] = np.random.randn() * 0.1

        return observations, sat_names

    def _generate_realistic_imu_data(self, positions, velocities, time_gnss):
        """生成真实的IMU数据"""
        dt = time_gnss[1] - time_gnss[0]

        # 计算加速度
        accelerations = np.gradient(velocities, dt, axis=0)
        accelerations[:, 2] += 9.81  # 添加重力

        # 角速度（简化处理）
        angular_velocities = np.random.randn(len(time_gnss), 3) * 0.01

        # 合并IMU数据
        imu_data = np.hstack([accelerations, angular_velocities])

        # 添加真实的IMU误差模型
        # 1. 偏差
        acc_bias = np.random.randn(3) * 0.05
        gyro_bias = np.random.randn(3) * 0.001

        # 2. 尺度因子误差
        acc_scale_error = 1 + np.random.randn(3) * 0.001
        gyro_scale_error = 1 + np.random.randn(3) * 0.001

        # 3. 随机游走噪声
        acc_noise = np.cumsum(np.random.randn(len(time_gnss), 3) * 0.01, axis=0)
        gyro_noise = np.cumsum(np.random.randn(len(time_gnss), 3) * 0.001, axis=0)

        # 应用误差模型
        imu_data[:, :3] = imu_data[:, :3] * acc_scale_error + acc_bias + acc_noise
        imu_data[:, 3:] = imu_data[:, 3:] * gyro_scale_error + gyro_bias + gyro_noise

        return imu_data

    def _validate_trajectory_quality(self, trajectory, min_satellites):
        """验证轨迹质量（降低要求）"""
        try:
            # 检查卫星数量
            num_sats = len(trajectory['satellite_positions'])
            if num_sats < max(4, min_satellites // 2):  # 降低卫星数量要求
                return False

            # 检查观测数据质量
            observations = trajectory['observations']
            if np.any(np.isnan(observations)) or np.any(np.isinf(observations)):
                return False

            # 检查伪距范围合理性（放宽范围，固定10个卫星）
            pseudoranges = observations[:, :10]  # 前10维是伪距
            if np.any(pseudoranges < 0) or np.any(pseudoranges > 5e7):  # 50,000km
                return False

            # 检查位置连续性（放宽要求）
            positions = trajectory['positions']
            if len(positions) < 2:
                return False

            pos_diff = np.diff(positions, axis=0)
            max_step = np.max(np.linalg.norm(pos_diff, axis=1))
            if max_step > trajectory['spatial_scale'] * 0.5:  # 放宽到50%
                return False

            return True
        except Exception as e:
            print(f"  质量验证错误: {e}")
            return False

    def _package_training_data(self, trajectories):
        """打包训练数据（添加数据归一化）"""
        print("正在打包训练数据...")

        if not trajectories:
            print("⚠ 警告：没有有效轨迹，返回空数据")
            # 返回最小有效数据结构
            return {
                'observations': np.zeros((1, 18)),  # 至少1行数据
                'ground_truth': np.zeros((1, 10)),
                'timestamps': np.zeros((1, 1)),
                'imu_data': np.zeros((1, 6)),
                'trajectories': [],
                'normalization': {
                    'obs_mean': np.zeros(18), 'obs_std': np.ones(18),
                    'pos_mean': np.zeros(3), 'pos_std': np.ones(3)
                }
            }

        all_observations = []
        all_ground_truth = []
        all_timestamps = []
        all_imu_data = []
        all_pseudoranges = []
        all_sat_positions = []
        all_pseudo_rates = []

        for traj in trajectories:
            # 观测数据
            obs = traj['observations']
            all_observations.append(obs)

            # 真实状态（位置+速度+四元数）
            positions = traj['positions']
            velocities = traj['velocities']

            # 生成四元数（简化：假设无旋转）
            quaternions = np.tile([1, 0, 0, 0], (len(positions), 1))

            ground_truth = np.hstack([positions, velocities, quaternions])
            all_ground_truth.append(ground_truth)

            # 时间戳
            all_timestamps.append(traj['time_gnss'].reshape(-1, 1))

            # IMU数据
            all_imu_data.append(traj['imu_data'])

            # 伪距与卫星位置（若可用）
            if 'sat_positions_seq' in traj:
                all_pseudoranges.append(obs[:, :10])
                all_sat_positions.append(traj['sat_positions_seq'])
            if 'pseudorange_rate_seq' in traj:
                all_pseudo_rates.append(traj['pseudorange_rate_seq'])

        # 堆叠数据
        observations = np.vstack(all_observations)
        ground_truth = np.vstack(all_ground_truth)
        timestamps = np.vstack(all_timestamps)
        imu_data = np.vstack(all_imu_data)
        if len(all_pseudoranges) > 0:
            pseudoranges = np.vstack(all_pseudoranges)          # (N, 10)
            sat_positions = np.vstack(all_sat_positions)        # (N, 10, 3)
        else:
            pseudoranges = np.zeros((observations.shape[0], 10))
            sat_positions = np.zeros((observations.shape[0], 10, 3))
        if len(all_pseudo_rates) > 0:
            pseudorange_rate = np.vstack(all_pseudo_rates)
        else:
            pseudorange_rate = np.zeros_like(pseudoranges)

        # 数据归一化
        print("正在进行数据归一化...")

        # 观测数据归一化（伪距部分）
        obs_mean = np.mean(observations, axis=0)
        obs_std = np.std(observations, axis=0) + 1e-8  # 避免除零
        observations_norm = (observations - obs_mean) / obs_std

        # 位置数据归一化
        positions_gt = ground_truth[:, 0:3]
        pos_mean = np.mean(positions_gt, axis=0)
        pos_std = np.std(positions_gt, axis=0) + 1e-8
        ground_truth[:, 0:3] = (positions_gt - pos_mean) / pos_std

        # 速度归一化（相对较小，简单处理）
        velocities_gt = ground_truth[:, 3:6]
        vel_std = np.std(velocities_gt, axis=0) + 1e-8
        ground_truth[:, 3:6] = velocities_gt / (vel_std * 10)  # 缩放到合理范围

        return {
            'observations': observations_norm,
            'ground_truth': ground_truth,
            'timestamps': timestamps,
            'imu_data': imu_data,
            'pseudoranges': pseudoranges,    # 物理单位 (m)
            'sat_positions': sat_positions,  # ECEF (m)
            'pseudorange_rate': pseudorange_rate,  # 物理单位 (m/s)
            'trajectories': trajectories,
            'normalization': {
                'obs_mean': obs_mean,
                'obs_std': obs_std,
                'pos_mean': pos_mean,
                'pos_std': pos_std,
                'vel_std': vel_std
            }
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
