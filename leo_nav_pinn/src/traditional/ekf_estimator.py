"""
扩展卡尔曼滤波器 (EKF) 状态估计器
传统导航算法基线实现
"""

import numpy as np
from scipy.linalg import block_diag


class EKFStateEstimator:
    """扩展卡尔曼滤波器状态估计器"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 状态维度: [x, y, z, vx, vy, vz, qw, qx, qy, qz, bg_x, bg_y, bg_z, ba_x, ba_y, ba_z]
        self.state_dim = 16
        
        # 初始化状态和协方差
        self.x = np.zeros(self.state_dim)
        self.x[6] = 1.0  # 初始化四元数为单位四元数

        # 初始协方差矩阵 - 修正量纲一致性
        self.P = np.diag([
            2500.0, 2500.0, 2500.0,  # 位置协方差 (50m标准差)
            25.0, 25.0, 25.0,         # 速度协方差 (5m/s标准差)
            0.01, 0.01, 0.01, 0.01,   # 四元数协方差 (0.1弧度标准差)
            1e-6, 1e-6, 1e-6,         # 陀螺偏差协方差 (1e-3 rad/s)²
            1e-4, 1e-4, 1e-4          # 加速度计偏差协方差 (1e-2 m/s²)²
        ])

        # 过程噪声协方差
        self.Q = self._initialize_process_noise()

        # 观测噪声协方差 - 与实际50m GPS噪声一致的协方差
        self.R_gnss = np.diag([2500.0, 2500.0, 10000.0])  # GNSS位置噪声协方差 (50m水平, 100m垂直)

        # 时间步长
        self.dt = 0.01
        
    def _initialize_process_noise(self):
        """初始化过程噪声协方差矩阵"""
        # 位置过程噪声
        q_pos = 0.1
        # 速度过程噪声
        q_vel = 0.5
        # 四元数过程噪声
        q_quat = 0.01
        # 陀螺偏差过程噪声
        q_bg = 1e-6
        # 加速度计偏差过程噪声
        q_ba = 1e-5

        Q = block_diag(
            np.eye(3) * q_pos,
            np.eye(3) * q_vel,
            np.eye(4) * q_quat,  # 四元数4维
            np.eye(3) * q_bg,
            np.eye(3) * q_ba
        )

        return Q
    
    def predict(self, imu_data, dt=None, extra_acc_n=None, extra_Q=None):
        """
        预测步骤

        Args:
            imu_data: IMU数据 [ax, ay, az, gx, gy, gz]
            dt: 时间步长
            extra_acc_n: 额外的过程加速度项（导航系）[3]，例如来自PINN的残差加速度
            extra_Q: 动态过程噪声注入（可选）
                - 形状 (3,) 或 (3,3): 仅注入速度子块 P[3:6,3:6]
                - 形状 (16,16): 直接加到整块协方差
        """
        if dt is None:
            dt = self.dt

        # 提取状态
        pos = self.x[0:3]
        vel = self.x[3:6]
        quat = self.x[6:10]  # [qw, qx, qy, qz]
        bg = self.x[10:13]
        ba = self.x[13:16]

        # 归一化四元数
        quat = quat / np.linalg.norm(quat)

        # 提取IMU数据
        f_b = imu_data[0:3] - ba  # 比力 (去偏)
        omega_b = imu_data[3:6] - bg  # 角速度 (去偏)

        # 四元数转旋转矩阵 (body to navigation)
        C_b_n = self._quat_to_dcm(quat)

        # 速度更新
        a_n = C_b_n @ f_b + np.array([0, 0, -9.81])
        if extra_acc_n is not None:
            a_n = a_n + np.asarray(extra_acc_n)
        vel_new = vel + a_n * dt

        # 位置更新
        pos_new = pos + vel * dt + 0.5 * a_n * dt**2

        # 四元数更新（使用角速度）
        quat_new = self._quat_integrate(quat, omega_b, dt)

        # 更新状态
        self.x[0:3] = pos_new
        self.x[3:6] = vel_new
        self.x[6:10] = quat_new

        # 状态转移矩阵 (线性化)
        F = self._compute_state_transition_matrix(dt, C_b_n, f_b, omega_b)

        # 协方差预测（基础项）
        self.P = F @ self.P @ F.T + self.Q * dt
        # 动态过程噪声注入（异方差）
        if extra_Q is not None:
            try:
                extra_Q_arr = np.asarray(extra_Q)
                if extra_Q_arr.shape == (self.state_dim, self.state_dim):
                    self.P = self.P + extra_Q_arr
                elif extra_Q_arr.shape == (3, 3):
                    self.P[3:6, 3:6] = self.P[3:6, 3:6] + extra_Q_arr
                elif extra_Q_arr.shape == (3,):
                    self.P[3:6, 3:6] = self.P[3:6, 3:6] + np.diag(extra_Q_arr)
            except Exception:
                # 忽略非法extra_Q，保持稳健
                pass
        
    def update_gnss(self, gnss_measurement, nis_threshold: float = None, scale_on_reject: float = None):
        """
        GNSS观测更新
        
        Args:
            gnss_measurement: GNSS位置观测 [x, y, z]
            nis_threshold: NIS门限（若提供，则进行门控；3自由度常用95%门限≈7.81）
            scale_on_reject: 若提供，当NIS超限时临时放大R（例如5~10）；若未提供则直接拒判。
        """
        # 观测矩阵 (只观测位置)
        H = np.zeros((3, self.state_dim))
        H[0:3, 0:3] = np.eye(3)
        
        # 预测观测
        z_pred = H @ self.x
        
        # 创新
        y = gnss_measurement - z_pred
        
        # 创新协方差
        S = H @ self.P @ H.T + self.R_gnss
        
        # NIS（Normalized Innovation Squared）
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            # 退化时加微小正则
            S_inv = np.linalg.pinv(S + 1e-6 * np.eye(S.shape[0]))
        nis = float(y.T @ S_inv @ y)

        # 门控逻辑
        if nis_threshold is not None and nis > nis_threshold:
            if scale_on_reject is None:
                # 直接拒判
                return nis, False
            else:
                # 放大R后再更新
                S = H @ self.P @ H.T + self.R_gnss * float(scale_on_reject)
                try:
                    S_inv = np.linalg.inv(S)
                except np.linalg.LinAlgError:
                    S_inv = np.linalg.pinv(S + 1e-6 * np.eye(S.shape[0]))

        # 卡尔曼增益
        K = self.P @ H.T @ S_inv
        
        # 状态更新
        self.x = self.x + K @ y
        
        # 协方差更新
        I = np.eye(self.state_dim)
        self.P = (I - K @ H) @ self.P

        return nis, True

    # 伪观测接口回退：不提供，避免在融合中误用
        
    def update_imu(self, imu_measurement):
        """
        IMU观测更新 (可选)
        
        Args:
            imu_measurement: IMU观测 [ax, ay, az, gx, gy, gz]
        """
        # 这里可以实现IMU的观测更新
        # 通常IMU用于预测，不用于更新
        pass
    
    def _compute_state_transition_matrix(self, dt, C_b_n, f_b, omega_b):
        """
        计算状态转移矩阵 (线性化)

        Args:
            dt: 时间步长
            C_b_n: 旋转矩阵
            f_b: 比力
            omega_b: 角速度

        Returns:
            F: 状态转移矩阵
        """
        F = np.eye(self.state_dim)

        # 位置对速度的导数
        F[0:3, 3:6] = np.eye(3) * dt

        # 速度对四元数的导数 (简化的四元数雅可比)
        # 这是一个近似，实际应该使用完整的四元数雅可比矩阵
        a_n = C_b_n @ f_b
        F[3:6, 6:9] = -self._skew_symmetric(a_n) * dt * 0.5  # 只使用前3个四元数分量

        # 速度对加速度计偏差的导数
        F[3:6, 13:16] = -C_b_n * dt

        # 四元数对陀螺偏差的导数 (简化)
        # 四元数有4维，但我们只计算前3维的雅可比
        omega_matrix = np.zeros((4, 3))
        omega_matrix[1:4, 0:3] = -0.5 * np.eye(3) * dt
        F[6:10, 10:13] = omega_matrix

        return F
    
    def _quat_to_dcm(self, quat):
        """
        四元数转方向余弦矩阵

        Args:
            quat: 四元数 [qw, qx, qy, qz]

        Returns:
            C: 方向余弦矩阵 [3, 3]
        """
        qw, qx, qy, qz = quat

        # 归一化
        norm = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
        qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm

        # 计算旋转矩阵
        C = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)]
        ])

        return C

    def _quat_integrate(self, quat, omega, dt):
        """
        四元数积分

        Args:
            quat: 当前四元数 [qw, qx, qy, qz]
            omega: 角速度 [wx, wy, wz]
            dt: 时间步长

        Returns:
            new_quat: 新四元数
        """
        omega_norm = np.linalg.norm(omega)

        if omega_norm < 1e-12:
            return quat / np.linalg.norm(quat)

        # 计算旋转四元数
        half_angle = 0.5 * omega_norm * dt
        sin_half = np.sin(half_angle)
        cos_half = np.cos(half_angle)

        dq = np.array([
            cos_half,
            sin_half * omega[0] / omega_norm,
            sin_half * omega[1] / omega_norm,
            sin_half * omega[2] / omega_norm
        ])

        # 四元数乘法
        new_quat = self._quat_multiply(quat, dq)

        # 归一化
        return new_quat / np.linalg.norm(new_quat)

    def _quat_multiply(self, q1, q2):
        """
        四元数乘法

        Args:
            q1: 四元数1 [qw, qx, qy, qz]
            q2: 四元数2 [qw, qx, qy, qz]

        Returns:
            result: 乘积四元数
        """
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])
    
    def _skew_symmetric(self, v):
        """
        构造反对称矩阵
        
        Args:
            v: 向量 [3]
            
        Returns:
            S: 反对称矩阵 [3, 3]
        """
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])
    
    def get_state(self):
        """获取当前状态"""
        return self.x.copy()
    
    def get_covariance(self):
        """获取当前协方差"""
        return self.P.copy()
    
    def reset(self, initial_state=None, initial_covariance=None):
        """重置滤波器"""
        if initial_state is not None:
            self.x = initial_state.copy()
            # 确保四元数被归一化
            self.x[6:10] = self.x[6:10] / np.linalg.norm(self.x[6:10])
        else:
            self.x = np.zeros(self.state_dim)
            self.x[6] = 1.0  # 初始化四元数为单位四元数

        if initial_covariance is not None:
            self.P = initial_covariance.copy()
        else:
            self.P = np.diag([
                2500.0, 2500.0, 2500.0,  # 位置协方差 (50m标准差)
                25.0, 25.0, 25.0,         # 速度协方差 (5m/s标准差)
                0.01, 0.01, 0.01, 0.01,   # 四元数协方差 (0.1弧度标准差)
                1e-6, 1e-6, 1e-6,         # 陀螺偏差协方差 (1e-3 rad/s)²
                1e-4, 1e-4, 1e-4          # 加速度计偏差协方差 (1e-2 m/s²)²
            ])


class UKFStateEstimator:
    """无迹卡尔曼滤波器 (UKF) 状态估计器（与EKF等价的16维状态）

    状态定义 x = [pos(3), vel(3), quat(4), bg(3), ba(3)]
    过程模型：惯导推进（四元数传播+重力），bg/ba为随机游走
    观测模型：位置观测 z = pos + v
    """
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        self.config = config or {}

        # 状态维度
        self.state_dim = 16  # pos3+vel3+quat4+bg3+ba3

        # 初始状态与协方差
        self.x = np.zeros(self.state_dim)
        self.x[6] = 1.0  # 四元数单位
        self.P = np.diag([
            2500.0, 2500.0, 2500.0,  # 位置协方差 (50m标准差)²
            25.0, 25.0, 25.0,         # 速度协方差 (5m/s标准差)²
            0.01, 0.01, 0.01, 0.01,   # 四元数协方差 (0.1弧度标准差)²
            1e-6, 1e-6, 1e-6,         # 陀螺偏差协方差 (1e-3 rad/s)²
            1e-4, 1e-4, 1e-4          # 加速度计偏差协方差 (1e-2 m/s²)²
        ])

        # UKF参数
        self.alpha = float(self.config.get('ukf_alpha', 1e-3))
        self.beta = float(self.config.get('ukf_beta', 2.0))
        self.kappa = float(self.config.get('ukf_kappa', 0.0))
        self.lambda_ = self.alpha**2 * (self.state_dim + self.kappa) - self.state_dim
        self.Wm, self.Wc = self._compute_weights()

        # 过程/观测噪声（可调）
        q_pos = 0.1
        q_vel = 0.5
        q_quat = 0.01
        q_bg = 1e-6
        q_ba = 1e-5
        self.Q = np.diag([
            q_pos, q_pos, q_pos,
            q_vel, q_vel, q_vel,
            q_quat, q_quat, q_quat, q_quat,
            q_bg, q_bg, q_bg,
            q_ba, q_ba, q_ba
        ])
        self.R = np.diag([2500.0, 2500.0, 10000.0])  # 与修正后的EKF一致，50m水平，100m垂直
        
    def _compute_weights(self):
        """计算UKF权重"""
        n = self.state_dim
        lambda_ = self.lambda_
        
        Wm = np.zeros(2 * n + 1)
        Wc = np.zeros(2 * n + 1)
        
        Wm[0] = lambda_ / (n + lambda_)
        Wc[0] = lambda_ / (n + lambda_) + (1 - self.alpha**2 + self.beta)
        
        for i in range(1, 2 * n + 1):
            Wm[i] = 1 / (2 * (n + lambda_))
            Wc[i] = 1 / (2 * (n + lambda_))
        
        return Wm, Wc

    # 复用与EKF一致的四元数/旋转工具
    def _quat_to_dcm(self, quat):
        qw, qx, qy, qz = quat
        n = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2) + 1e-12
        qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n
        C = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)]
        ])
        return C

    def _quat_integrate(self, quat, omega, dt):
        omega_norm = np.linalg.norm(omega)
        if omega_norm < 1e-12:
            q = quat / (np.linalg.norm(quat) + 1e-12)
            return q
        half = 0.5 * omega_norm * dt
        s, c = np.sin(half), np.cos(half)
        dq = np.array([c, *(s * omega / omega_norm)])
        # 四元数乘法 q_new = q ⊗ dq
        w1, x1, y1, z1 = quat
        w2, x2, y2, z2 = dq
        q_new = np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])
        return q_new / (np.linalg.norm(q_new) + 1e-12)
    
    def _generate_sigma_points(self):
        """生成sigma点"""
        n = self.state_dim
        lambda_ = self.lambda_
        
        # 计算平方根矩阵
        try:
            L = np.linalg.cholesky((n + lambda_) * self.P)
        except np.linalg.LinAlgError:
            # 如果协方差矩阵不是正定的，使用特征值分解
            eigval, eigvec = np.linalg.eigh(self.P)
            eigval = np.maximum(eigval, 1e-10)
            L = eigvec @ np.diag(np.sqrt(eigval * (n + lambda_)))
        
        # 生成sigma点
        sigma_points = np.zeros((2 * n + 1, n))
        sigma_points[0] = self.x
        
        for i in range(n):
            sigma_points[i + 1] = self.x + L[:, i]
            sigma_points[n + i + 1] = self.x - L[:, i]
        
        return sigma_points
    
    def predict(self, imu_data, dt=0.01):
        """UKF预测步骤（惯导推进）"""
        # 生成sigma点
        sigma_points = self._generate_sigma_points()  # [2n+1, n]

        # 传播sigma点
        sigma_pred = np.zeros_like(sigma_points)
        for i in range(sigma_points.shape[0]):
            sigma_pred[i] = self._propagate_state(sigma_points[i], imu_data, dt)

        # 预测均值（注意四元数需要归一化）
        x_pred = np.sum(self.Wm[:, None] * sigma_pred, axis=0)
        # 归一化四元数
        x_pred[6:10] = x_pred[6:10] / np.linalg.norm(x_pred[6:10] + 1e-12)
        self.x = x_pred

        # 预测协方差
        P_pred = np.zeros((self.state_dim, self.state_dim))
        for i in range(sigma_pred.shape[0]):
            diff = sigma_pred[i] - self.x
            # 四元数差异近似处理（直接做向量差）
            P_pred += self.Wc[i] * np.outer(diff, diff)
        self.P = P_pred + self.Q * dt
    
    def _propagate_state(self, x, imu, dt):
        """惯导推进：pos/vel/quat/bias"""
        xn = x.copy()
        pos = xn[0:3]
        vel = xn[3:6]
        quat = xn[6:10]
        bg = xn[10:13]
        ba = xn[13:16]

        # 去偏IMU
        f_b = imu[0:3] - ba
        omega_b = imu[3:6] - bg

        # 方向余弦矩阵与重力
        quat_n = quat / (np.linalg.norm(quat) + 1e-12)
        Cb2n = self._quat_to_dcm(quat_n)
        a_n = Cb2n @ f_b + np.array([0, 0, -9.81])
        # 数值保护
        a_n = np.clip(a_n, -50.0, 50.0)

        # 速度/位置
        vel_new = vel + a_n * dt
        vel_new = np.clip(vel_new, -1000.0, 1000.0)
        pos_new = pos + vel * dt + 0.5 * a_n * dt * dt

        # 四元数积分
        quat_new = self._quat_integrate(quat_n, omega_b, dt)

        xn[0:3] = pos_new
        xn[3:6] = vel_new
        xn[6:10] = quat_new
        # 偏置随机游走（零均值，已在Q里体现，这里不改均值）
        return xn
    
    def update(self, measurement):
        """UKF位置观测更新"""
        sigma_points = self._generate_sigma_points()  # 基于当前 self.x, self.P
        # 观测sigma点（位置）
        z_sigma = sigma_points[:, 0:3]
        z_pred = np.sum(self.Wm[:, None] * z_sigma, axis=0)
        # 协方差
        Pzz = self.R.copy()
        for i in range(z_sigma.shape[0]):
            dz = z_sigma[i] - z_pred
            Pzz += self.Wc[i] * np.outer(dz, dz)
        Pxz = np.zeros((self.state_dim, 3))
        for i in range(sigma_points.shape[0]):
            dx = sigma_points[i] - self.x
            dz = z_sigma[i] - z_pred
            Pxz += self.Wc[i] * np.outer(dx, dz)
        # 增益与更新
        try:
            Pzz_inv = np.linalg.inv(Pzz)
        except np.linalg.LinAlgError:
            Pzz_inv = np.linalg.pinv(Pzz + 1e-6*np.eye(3))
        K = Pxz @ Pzz_inv
        self.x = self.x + K @ (measurement - z_pred)
        self.P = self.P - K @ Pzz @ K.T
    
    def get_state(self):
        """获取当前状态"""
        return self.x.copy()
    
    def get_covariance(self):
        """获取当前协方差"""
        return self.P.copy()
