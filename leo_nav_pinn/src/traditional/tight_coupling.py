"""
传统紧耦合GNSS/INS组合导航系统
"""

import numpy as np
from .ekf_estimator import EKFStateEstimator


class TightCouplingGNSSINS:
    """紧耦合GNSS/INS组合导航系统"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 使用EKF作为滤波器
        self.ekf = EKFStateEstimator(config)
        
        # 卫星信息
        self.satellite_positions = None
        self.satellite_velocities = None
        
        # 历史状态
        self.state_history = []
        self.time_history = []
        
    def initialize(self, initial_state, initial_covariance=None):
        """
        初始化系统
        
        Args:
            initial_state: 初始状态 [15]
            initial_covariance: 初始协方差 [15, 15]
        """
        self.ekf.reset(initial_state, initial_covariance)
        self.state_history = [initial_state.copy()]
        self.time_history = [0.0]
        
    def update(self, imu_data, gnss_data=None, satellite_info=None, dt=0.01):
        """
        系统更新
        
        Args:
            imu_data: IMU数据 [ax, ay, az, gx, gy, gz]
            gnss_data: GNSS观测数据 (可选)
            satellite_info: 卫星信息 (可选)
            dt: 时间步长
            
        Returns:
            state: 当前状态估计
        """
        # 预测步骤 (使用IMU)
        self.ekf.predict(imu_data, dt)
        
        # 更新步骤 (如果有GNSS数据)
        if gnss_data is not None and satellite_info is not None:
            self._update_with_gnss(gnss_data, satellite_info)
        
        # 记录历史
        current_state = self.ekf.get_state()
        self.state_history.append(current_state.copy())
        
        if len(self.time_history) > 0:
            self.time_history.append(self.time_history[-1] + dt)
        else:
            self.time_history.append(dt)
        
        return current_state
    
    def _update_with_gnss(self, gnss_data, satellite_info):
        """
        使用GNSS数据更新
        
        Args:
            gnss_data: GNSS观测数据 (伪距、载波相位等)
            satellite_info: 卫星位置、速度、钟差等
        """
        # 提取当前状态
        current_state = self.ekf.get_state()
        user_pos = current_state[0:3]
        user_vel = current_state[3:6]
        
        # 提取卫星信息
        sat_positions = satellite_info['positions']  # [num_sat, 3]
        sat_velocities = satellite_info.get('velocities', None)
        sat_clock_bias = satellite_info.get('clock_bias', np.zeros(len(sat_positions)))
        
        # 提取GNSS观测
        pseudoranges = gnss_data['pseudoranges']  # [num_sat]
        
        # 计算预测伪距
        predicted_ranges = self._compute_predicted_ranges(
            user_pos, sat_positions, sat_clock_bias
        )
        
        # 创新 (观测残差)
        innovations = pseudoranges - predicted_ranges
        
        # 观测矩阵
        H = self._compute_observation_matrix(user_pos, sat_positions)
        
        # 观测噪声协方差
        R = np.eye(len(pseudoranges)) * 10.0  # 10m标准差
        
        # 卡尔曼更新
        self._kalman_update(innovations, H, R)
        
    def _compute_predicted_ranges(self, user_pos, sat_positions, sat_clock_bias):
        """
        计算预测伪距
        
        Args:
            user_pos: 用户位置 [3]
            sat_positions: 卫星位置 [num_sat, 3]
            sat_clock_bias: 卫星钟差 [num_sat]
            
        Returns:
            predicted_ranges: 预测伪距 [num_sat]
        """
        # 几何距离
        diff = sat_positions - user_pos
        geometric_ranges = np.linalg.norm(diff, axis=1)
        
        # 加上钟差改正
        c = 299792458.0  # 光速
        predicted_ranges = geometric_ranges + c * sat_clock_bias
        
        # 这里可以添加其他改正项 (对流层、电离层、Sagnac等)
        
        return predicted_ranges
    
    def _compute_observation_matrix(self, user_pos, sat_positions):
        """
        计算观测矩阵
        
        Args:
            user_pos: 用户位置 [3]
            sat_positions: 卫星位置 [num_sat, 3]
            
        Returns:
            H: 观测矩阵 [num_sat, state_dim]
        """
        num_sat = len(sat_positions)
        state_dim = self.ekf.state_dim
        
        H = np.zeros((num_sat, state_dim))
        
        for i in range(num_sat):
            # 几何距离
            diff = sat_positions[i] - user_pos
            range_i = np.linalg.norm(diff)
            
            # 对位置的偏导数 (单位视线向量)
            H[i, 0:3] = -diff / range_i
        
        return H
    
    def _kalman_update(self, innovation, H, R):
        """
        卡尔曼更新
        
        Args:
            innovation: 创新 [obs_dim]
            H: 观测矩阵 [obs_dim, state_dim]
            R: 观测噪声协方差 [obs_dim, obs_dim]
        """
        # 获取当前协方差
        P = self.ekf.get_covariance()
        
        # 创新协方差
        S = H @ P @ H.T + R
        
        # 卡尔曼增益
        K = P @ H.T @ np.linalg.inv(S)
        
        # 状态更新
        current_state = self.ekf.get_state()
        updated_state = current_state + K @ innovation
        
        # 协方差更新
        I = np.eye(self.ekf.state_dim)
        updated_P = (I - K @ H) @ P
        
        # 更新EKF状态
        self.ekf.x = updated_state
        self.ekf.P = updated_P
    
    def get_state(self):
        """获取当前状态"""
        return self.ekf.get_state()
    
    def get_position(self):
        """获取当前位置"""
        return self.ekf.get_state()[0:3]
    
    def get_velocity(self):
        """获取当前速度"""
        return self.ekf.get_state()[3:6]
    
    def get_attitude(self):
        """获取当前姿态"""
        return self.ekf.get_state()[6:9]
    
    def get_state_history(self):
        """获取状态历史"""
        return np.array(self.state_history), np.array(self.time_history)


class LooseCouplingGNSSINS:
    """松耦合GNSS/INS组合导航系统"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        self.ekf = EKFStateEstimator(config)
        
    def initialize(self, initial_state, initial_covariance=None):
        """初始化系统"""
        self.ekf.reset(initial_state, initial_covariance)
        
    def update(self, imu_data, gnss_position=None, dt=0.01):
        """
        系统更新 (松耦合)
        
        Args:
            imu_data: IMU数据
            gnss_position: GNSS位置解 (已解算好的位置)
            dt: 时间步长
            
        Returns:
            state: 当前状态估计
        """
        # 预测步骤
        self.ekf.predict(imu_data, dt)
        
        # 更新步骤 (如果有GNSS位置解)
        if gnss_position is not None:
            self.ekf.update_gnss(gnss_position)
        
        return self.ekf.get_state()
    
    def get_state(self):
        """获取当前状态"""
        return self.ekf.get_state()


class PureINS:
    """纯惯导系统 (用于GNSS中断期间)"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 状态: [x, y, z, vx, vy, vz, roll, pitch, yaw]
        self.state = np.zeros(9)
        
        # IMU偏差
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)
        
    def initialize(self, initial_state, gyro_bias=None, accel_bias=None):
        """
        初始化
        
        Args:
            initial_state: 初始状态 [9]
            gyro_bias: 陀螺偏差 [3]
            accel_bias: 加速度计偏差 [3]
        """
        self.state = initial_state.copy()
        
        if gyro_bias is not None:
            self.gyro_bias = gyro_bias.copy()
        
        if accel_bias is not None:
            self.accel_bias = accel_bias.copy()
    
    def propagate(self, imu_data, dt=0.01):
        """
        惯导递推
        
        Args:
            imu_data: IMU数据 [ax, ay, az, gx, gy, gz]
            dt: 时间步长
            
        Returns:
            state: 更新后的状态
        """
        # 提取状态
        pos = self.state[0:3]
        vel = self.state[3:6]
        att = self.state[6:9]
        
        # 去偏
        f_b = imu_data[0:3] - self.accel_bias
        omega_b = imu_data[3:6] - self.gyro_bias
        
        # 姿态更新
        roll, pitch, yaw = att
        C_b_n = self._euler_to_dcm(roll, pitch, yaw)
        
        # 速度更新
        a_n = C_b_n @ f_b + np.array([0, 0, -9.81])
        vel_new = vel + a_n * dt
        
        # 位置更新
        pos_new = pos + vel * dt + 0.5 * a_n * dt**2
        
        # 姿态更新 (简化)
        att_new = att + omega_b * dt
        
        # 更新状态
        self.state[0:3] = pos_new
        self.state[3:6] = vel_new
        self.state[6:9] = att_new
        
        return self.state.copy()
    
    def _euler_to_dcm(self, roll, pitch, yaw):
        """欧拉角转方向余弦矩阵"""
        cr = np.cos(roll)
        sr = np.sin(roll)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        
        C = np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
            [-sp, cp*sr, cp*cr]
        ])
        
        return C
    
    def get_state(self):
        """获取当前状态"""
        return self.state.copy()
    
    def get_position(self):
        """获取当前位置"""
        return self.state[0:3]
    
    def get_velocity(self):
        """获取当前速度"""
        return self.state[3:6]
    
    def get_attitude(self):
        """获取当前姿态"""
        return self.state[6:9]

