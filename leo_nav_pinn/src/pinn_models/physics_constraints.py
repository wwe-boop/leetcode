"""
物理约束模块（修复版）
实现适用于地面用户导航的物理约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsConstraints(nn.Module):
    """物理约束类（地面导航专用）"""

    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        super().__init__()
        self.config = config

        # 物理常数
        self.c = config.get('c', 299792458.0)  # 光速
        self.omega_e = config.get('earth_rotation_rate', 7.2921159e-5)  # 地球自转角速度
        self.g0 = 9.81  # 重力加速度
        self.earth_radius = config.get('earth_radius', 6371000.0)
        # 是否启用地球自转与运输率项（与文档对齐）
        self.use_earth_rotation_term = config.get('use_earth_rotation_term', True)
        self.use_transport_rate_term = config.get('use_transport_rate_term', True)
        # 几何残差扩展
        self.use_tropo = config.get('use_tropo', True)
        self.use_iono = config.get('use_iono', False)
        self.use_sagnac = config.get('use_sagnac', False)
        self.iono_freq = config.get('iono_freq', 1575.42e6)
        # 几何残差鲁棒性
        self.use_robust_geometry = config.get('use_robust_geometry', True)
        self.geometry_delta = config.get('geometry_delta', 50.0)
        self.geometry_scale = config.get('geometry_scale', 1e7)  # 将米差缩放为~数量级1
        self._huber = nn.HuberLoss(delta=self.geometry_delta, reduction='mean')

    def ins_dynamics_residual(self, state, state_derivatives, imu_data):
        """
        惯导动力学残差（地面用户导航的核心物理约束）

        Args:
            state: 状态 [batch, 9+] (x, y, z, vx, vy, vz, qw, qx, qy, ...)
            state_derivatives: 状态导数 [batch, 9+]
            imu_data: IMU数据 [batch, 6] (ax, ay, az, gx, gy, gz)

        Returns:
            residual: 惯导动力学残差
        """
        if imu_data is None:
            return torch.tensor(0.0, device=state.device)

        # 提取状态
        pos = state[:, 0:3]
        vel = state[:, 3:6]
        if state.shape[1] >= 10:
            quat = state[:, 6:10]  # 四元数 [qw, qx, qy, qz]
        else:
            # 如果没有四元数，使用单位矩阵
            quat = None

        # 提取状态导数
        dpos_dt = state_derivatives[:, 0:3]
        dvel_dt = state_derivatives[:, 3:6]

        # 提取IMU数据
        f_b = imu_data[:, 0:3]  # 比力 (body frame)
        omega_b = imu_data[:, 3:6]  # 角速度 (body frame)

        # 物理约束1: 位置导数 = 速度
        residual_pos = torch.mean((dpos_dt - vel) ** 2)

        # 物理约束2: 速度导数 = 加速度 - (Ω_en^n + Ω_ie^n) × v
        if quat is not None:
            # 将body frame的比力转换到navigation frame
            C_bn = self._quat_to_dcm(quat)
            a_n = torch.bmm(C_bn, f_b.unsqueeze(-1)).squeeze(-1)
        else:
            # 简化处理：假设body frame和navigation frame对齐
            a_n = f_b

        # 添加重力
        gravity = torch.tensor([0, 0, -self.g0], device=state.device)
        gravity = gravity.unsqueeze(0).expand_as(a_n)
        a_n = a_n + gravity

        # 加入地球自转与运输率项（在导航系中计算）：-(Ω_en^n + Ω_ie^n) × v
        # 近似假设导航系为 ENU：vel = [v_e, v_n, v_u]
        # Ω_ie^n = [0, 0, ω_e]
        # Ω_en^n(ENU) ≈ [ -v_n/R, v_e/R, v_e*tan(lat)/R ]，其中 R≈R_E + h
        if self.use_earth_rotation_term or self.use_transport_rate_term:
            # 速度向量（导航系）
            v_n = vel  # [B,3]

            # 地球自转项（始终可用）
            if self.use_earth_rotation_term:
                omega_ie = torch.zeros_like(v_n)
                omega_ie[:, 2] = self.omega_e  # [0, 0, ω_e]
            else:
                omega_ie = torch.zeros_like(v_n)

            # 运输率项（可选，采用近似球地模型避免复杂几何）
            if self.use_transport_rate_term:
                # 基于 ECEF 位置估计纬度与高度（近似）
                x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
                # 近似纬度：lat = atan2(z, sqrt(x^2 + y^2))
                rho_xy = torch.sqrt(torch.clamp(x * x + y * y, min=1e-12))
                lat = torch.atan2(z, rho_xy)
                # 近似高度：h ≈ ||pos|| - R_E
                r_norm = torch.sqrt(torch.clamp(x * x + y * y + z * z, min=1e-12))
                h = torch.clamp(r_norm - self.earth_radius, min=0.0)
                R_eff = torch.clamp(self.earth_radius + h, min=self.earth_radius * 0.5)

                # 取 ENU 速度分量
                v_e = v_n[:, 0]
                v_north = v_n[:, 1]

                omega_en_e = -v_north / R_eff
                omega_en_n = v_e / R_eff
                # 防护：tan(lat) 在高纬数值稳定
                tan_lat = torch.tan(lat).clamp(min=-1e6, max=1e6)
                omega_en_u = v_e * tan_lat / R_eff
                omega_en = torch.stack([omega_en_e, omega_en_n, omega_en_u], dim=-1)
            else:
                omega_en = torch.zeros_like(v_n)

            omega_total = omega_ie + omega_en  # [B,3]
            # 叉乘：(Ω × v)
            cross_term = torch.cross(omega_total, v_n, dim=-1)
            # 修正预期加速度（右端项）：a_n_total = a_n - cross_term
            a_n = a_n - cross_term

        residual_vel = torch.mean((dvel_dt - a_n) ** 2)

        # 总残差
        total_residual = residual_pos + residual_vel

        return total_residual

    def geometry_residual(self, user_pos, sat_pos, pseudorange_meas,
                         clk_user=None, clk_sat=None, corrections=None):
        """
        几何测距残差（简化版，适用于地面导航）

        Args:
            user_pos: 用户位置 [batch, 3]
            sat_pos: 卫星位置 [batch, num_sat, 3]
            pseudorange_meas: 伪距观测 [batch, num_sat]
            clk_user: 用户钟差 [batch, 1]（可选）
            clk_sat: 卫星钟差 [batch, num_sat]（可选）
            corrections: 改正项字典（可选）

        Returns:
            residual: 几何测距残差
        """
        # 检查输入有效性
        if sat_pos is None or pseudorange_meas is None:
            return torch.tensor(0.0, device=user_pos.device)

        # 几何距离
        diff = sat_pos - user_pos.unsqueeze(1)  # [B, S, 3]
        geom_range = torch.norm(diff, dim=-1)  # [B, S]

        # 初始化模型伪距
        rho_model = geom_range

        # 钟差改正（可选）
        if clk_user is not None and clk_sat is not None:
            clk_correction = self.c * (clk_user - clk_sat)
            rho_model = rho_model + clk_correction

        # 基本Sagnac效应改正（可配置，默认关闭以避免与数据生成不一致）
        if (self.use_sagnac and
            (corrections is None or 'sagnac' not in corrections or corrections.get('sagnac', True))):
            x_sat = sat_pos[..., 0]
            y_sat = sat_pos[..., 1]
            x_usr = user_pos[..., 0].unsqueeze(1).expand_as(x_sat)
            y_usr = user_pos[..., 1].unsqueeze(1).expand_as(y_sat)
            sagnac = (self.omega_e / self.c) * (x_sat * y_usr - y_sat * x_usr)
            rho_model = rho_model + sagnac

        # 对流层/电离层改正（简化，可配置）
        # 计算高度与高度角
        if self.use_tropo or self.use_iono:
            # 单位向量
            user_norm = torch.norm(user_pos, dim=-1, keepdim=True).clamp(min=1e-6)  # [B,1]
            zenith = (user_pos / user_norm).unsqueeze(1)  # [B,1,3]
            los = diff
            los_norm = torch.norm(los, dim=-1, keepdim=True).clamp(min=1e-6)  # [B,S,1]
            los_unit = los / los_norm  # [B,S,3]
            # elevation = asin(dot(los_unit, zenith))
            cos_elev = torch.sum(los_unit * zenith, dim=-1).clamp(-1.0, 1.0)
            elev = torch.asin(cos_elev)  # [B,S]

            # 用户高度（近似，夹紧到 >=0 以避免对流层指数溢出）
            height = (user_norm.squeeze(-1) - self.earth_radius).unsqueeze(1)  # [B,1]
            height = torch.clamp(height, min=0.0)

            # 对流层
            if self.use_tropo:
                min_elev = torch.tensor(5.0 * 3.1415926535 / 180.0, device=user_pos.device)
                elev_safe = torch.maximum(elev, min_elev)
                zenith_delay = 2.3 * torch.exp(-height / 8000.0)  # [B,1]
                mapping = 1.001 / torch.sqrt(0.002001 + torch.sin(elev_safe) ** 2)  # [B,S]
                tropo = zenith_delay * mapping  # [B,S]
                rho_model = rho_model + tropo

            # 电离层（简化单频 L1）
            if self.use_iono:
                # TEC 假设为 50 TECU
                tec = 50.0
                freq = torch.tensor(self.iono_freq, dtype=user_pos.dtype, device=user_pos.device)
                zenith_iono_delay = 40.3 * tec / (freq ** 2) * 1e16
                Re = torch.tensor(self.earth_radius, dtype=user_pos.dtype, device=user_pos.device)
                h_iono = Re + 350000.0
                # 映射函数
                mapping_iono = 1.0 / torch.cos(torch.asin((Re / h_iono) * torch.cos(elev.clamp(-3.14159/2+1e-3, 3.14159/2-1e-3))))
                iono = zenith_iono_delay * mapping_iono
                rho_model = rho_model + iono

        # 伪距残差
        diff_rho = (rho_model - pseudorange_meas) / self.geometry_scale
        if self.use_robust_geometry:
            # 对每个样本-卫星对使用 Huber，再对批次和卫星求平均
            # Huber 接受一维输入，展平后计算
            residual = self._huber(diff_rho.reshape(-1), torch.zeros_like(diff_rho.reshape(-1)))
        else:
            residual = torch.mean(diff_rho ** 2)

        return residual

    def continuity_constraint(self, state_prev, state_curr, dt):
        """
        连续性约束（确保状态平滑变化）

        Args:
            state_prev: 前一时刻状态 [batch, state_dim]
            state_curr: 当前时刻状态 [batch, state_dim]
            dt: 时间间隔

        Returns:
            residual: 连续性约束残差
        """
        if state_prev is None:
            return torch.tensor(0.0, device=state_curr.device)

        # 位置连续性
        pos_prev = state_prev[:, 0:3]
        pos_curr = state_curr[:, 0:3]
        vel_curr = state_curr[:, 3:6]

        # 预测位置
        pos_pred = pos_prev + vel_curr * dt

        # 连续性残差
        residual = torch.mean((pos_curr - pos_pred) ** 2)

        return residual

    def velocity_smoothness_constraint(self, velocities):
        """
        速度平滑性约束

        Args:
            velocities: 速度序列 [batch, seq_len, 3]

        Returns:
            residual: 速度平滑性残差
        """
        if velocities.shape[1] < 2:
            return torch.tensor(0.0, device=velocities.device)

        # 计算速度变化
        vel_diff = velocities[:, 1:] - velocities[:, :-1]

        # 平滑性残差（速度变化不应过大）
        residual = torch.mean(vel_diff ** 2)

        return residual

    def _quat_to_dcm(self, quat):
        """
        四元数转方向余弦矩阵

        Args:
            quat: 四元数 [batch, 4] (qw, qx, qy, qz)

        Returns:
            dcm: 方向余弦矩阵 [batch, 3, 3]
        """
        qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

        # 归一化
        norm = torch.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
        qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm

        # 计算旋转矩阵
        dcm = torch.zeros(quat.shape[0], 3, 3, device=quat.device)

        dcm[:, 0, 0] = 1 - 2*(qy**2 + qz**2)
        dcm[:, 0, 1] = 2*(qx*qy - qw*qz)
        dcm[:, 0, 2] = 2*(qx*qz + qw*qy)

        dcm[:, 1, 0] = 2*(qx*qy + qw*qz)
        dcm[:, 1, 1] = 1 - 2*(qx**2 + qz**2)
        dcm[:, 1, 2] = 2*(qy*qz - qw*qx)

        dcm[:, 2, 0] = 2*(qx*qz - qw*qy)
        dcm[:, 2, 1] = 2*(qy*qz + qw*qx)
        dcm[:, 2, 2] = 1 - 2*(qx**2 + qy**2)

        return dcm

    def orbital_dynamics_residual(self, state, state_derivatives):
        """
        轨道动力学残差（禁用，不适用于地面用户）

        Returns:
            residual: 零残差
        """
        return torch.tensor(0.0, device=state.device)
