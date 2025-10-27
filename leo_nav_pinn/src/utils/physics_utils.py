"""
物理计算工具模块
包含重力模型、地球自转、Sagnac效应等物理计算
"""

import numpy as np
import torch


class PhysicsConstants:
    """物理常数"""
    GM = 3.986004418e14  # 地球引力常数 (m³/s²)
    EARTH_RADIUS = 6371000.0  # 地球平均半径 (m)
    OMEGA_E = 7.2921159e-5  # 地球自转角速度 (rad/s)
    C = 299792458.0  # 光速 (m/s)
    J2 = 1.08263e-3  # J2摄动系数


class GravityModel:
    """重力模型"""
    
    @staticmethod
    def gravity_ecef(r, use_torch=False):
        """
        计算ECEF坐标系下的重力加速度
        包含J2摄动项
        
        Args:
            r: 位置向量 [..., 3] (m)
            use_torch: 是否使用PyTorch
            
        Returns:
            g: 重力加速度 [..., 3] (m/s²)
        """
        if use_torch:
            x, y, z = r[..., 0], r[..., 1], r[..., 2]
            r_norm = torch.norm(r, dim=-1, keepdim=True)
            
            # 中心引力项
            g_central = -PhysicsConstants.GM * r / (r_norm ** 3)
            
            # J2摄动项
            Re = PhysicsConstants.EARTH_RADIUS
            J2 = PhysicsConstants.J2
            
            factor = 1.5 * J2 * PhysicsConstants.GM * (Re ** 2) / (r_norm ** 5)
            
            g_j2_x = factor * x * (5 * (z / r_norm) ** 2 - 1)
            g_j2_y = factor * y * (5 * (z / r_norm) ** 2 - 1)
            g_j2_z = factor * z * (5 * (z / r_norm) ** 2 - 3)
            
            g_j2 = torch.stack([g_j2_x, g_j2_y, g_j2_z], dim=-1)
            
            g = g_central + g_j2
        else:
            x, y, z = r[..., 0], r[..., 1], r[..., 2]
            r_norm = np.linalg.norm(r, axis=-1, keepdims=True)
            
            # 中心引力项
            g_central = -PhysicsConstants.GM * r / (r_norm ** 3)
            
            # J2摄动项
            Re = PhysicsConstants.EARTH_RADIUS
            J2 = PhysicsConstants.J2
            
            factor = 1.5 * J2 * PhysicsConstants.GM * (Re ** 2) / (r_norm ** 5)
            
            g_j2_x = factor * x * (5 * (z / r_norm) ** 2 - 1)
            g_j2_y = factor * y * (5 * (z / r_norm) ** 2 - 1)
            g_j2_z = factor * z * (5 * (z / r_norm) ** 2 - 3)
            
            g_j2 = np.stack([g_j2_x, g_j2_y, g_j2_z], axis=-1)
            
            g = g_central + g_j2
        
        return g
    
    @staticmethod
    def gravity_enu(lat, alt):
        """
        计算ENU坐标系下的重力加速度 (简化模型)
        
        Args:
            lat: 纬度 (弧度)
            alt: 高度 (m)
            
        Returns:
            g: 重力加速度 [0, 0, -g] (m/s²)
        """
        # 简化的重力模型
        g0 = 9.7803267714  # 赤道重力 (m/s²)
        g = g0 * (1 + 0.00193185138639 * np.sin(lat)**2) / np.sqrt(1 - 0.00669437999013 * np.sin(lat)**2)
        
        # 高度修正
        g = g * (1 - 2 * alt / PhysicsConstants.EARTH_RADIUS)
        
        return np.array([0, 0, -g])


class EarthRotation:
    """地球自转相关计算"""
    
    @staticmethod
    def omega_ie_ecef(use_torch=False):
        """
        地球自转角速度在ECEF坐标系下的表示
        
        Returns:
            omega: [0, 0, OMEGA_E]
        """
        if use_torch:
            return torch.tensor([0, 0, PhysicsConstants.OMEGA_E])
        else:
            return np.array([0, 0, PhysicsConstants.OMEGA_E])
    
    @staticmethod
    def skew_symmetric(v):
        """
        构造反对称矩阵
        
        Args:
            v: 向量 [..., 3]
            
        Returns:
            S: 反对称矩阵 [..., 3, 3]
        """
        if isinstance(v, torch.Tensor):
            zeros = torch.zeros_like(v[..., 0])
            S = torch.stack([
                torch.stack([zeros, -v[..., 2], v[..., 1]], dim=-1),
                torch.stack([v[..., 2], zeros, -v[..., 0]], dim=-1),
                torch.stack([-v[..., 1], v[..., 0], zeros], dim=-1)
            ], dim=-2)
        else:
            zeros = np.zeros_like(v[..., 0])
            S = np.stack([
                np.stack([zeros, -v[..., 2], v[..., 1]], axis=-1),
                np.stack([v[..., 2], zeros, -v[..., 0]], axis=-1),
                np.stack([-v[..., 1], v[..., 0], zeros], axis=-1)
            ], axis=-2)
        
        return S
    
    @staticmethod
    def coriolis_acceleration(v, omega_ie, use_torch=False):
        """
        计算科里奥利加速度
        
        Args:
            v: 速度向量 [..., 3]
            omega_ie: 地球自转角速度 [3]
            
        Returns:
            a_cor: 科里奥利加速度 [..., 3]
        """
        if use_torch:
            omega_skew = EarthRotation.skew_symmetric(omega_ie)
            a_cor = -2 * torch.matmul(omega_skew, v.unsqueeze(-1)).squeeze(-1)
        else:
            omega_skew = EarthRotation.skew_symmetric(omega_ie)
            a_cor = -2 * np.matmul(omega_skew, v[..., np.newaxis]).squeeze(-1)
        
        return a_cor


class SagnacEffect:
    """Sagnac效应计算"""
    
    @staticmethod
    def sagnac_correction(r_sat, r_user, use_torch=False):
        """
        计算Sagnac改正
        
        Args:
            r_sat: 卫星位置 [..., 3] (m)
            r_user: 用户位置 [..., 3] (m)
            
        Returns:
            sagnac: Sagnac改正 (m)
        """
        omega_e = PhysicsConstants.OMEGA_E
        c = PhysicsConstants.C
        
        if use_torch:
            # Sagnac = (omega_e / c) * (x_sat * y_user - y_sat * x_user)
            sagnac = (omega_e / c) * (
                r_sat[..., 0] * r_user[..., 1] - r_sat[..., 1] * r_user[..., 0]
            )
        else:
            sagnac = (omega_e / c) * (
                r_sat[..., 0] * r_user[..., 1] - r_sat[..., 1] * r_user[..., 0]
            )
        
        return sagnac


class AtmosphericCorrection:
    """大气改正模型"""
    
    @staticmethod
    def tropospheric_delay(elevation, height=0):
        """
        对流层延迟 (Hopfield模型简化版)
        
        Args:
            elevation: 卫星高度角 (弧度)
            height: 用户高度 (m)
            
        Returns:
            delay: 对流层延迟 (m)
        """
        # 简化的Hopfield模型
        if elevation < np.deg2rad(5):
            elevation = np.deg2rad(5)  # 避免低高度角奇异
        
        # 天顶延迟
        zenith_delay = 2.3 * np.exp(-height / 8000)  # 米
        
        # 映射函数
        mapping = 1.001 / np.sqrt(0.002001 + np.sin(elevation)**2)
        
        delay = zenith_delay * mapping
        
        return delay
    
    @staticmethod
    def ionospheric_delay(elevation, frequency=1575.42e6):
        """
        电离层延迟 (简化模型)
        
        Args:
            elevation: 卫星高度角 (弧度)
            frequency: 信号频率 (Hz)
            
        Returns:
            delay: 电离层延迟 (m)
        """
        # 简化的Klobuchar模型
        if elevation < np.deg2rad(5):
            elevation = np.deg2rad(5)
        
        # 天顶延迟 (假设TEC=50 TECU)
        tec = 50  # Total Electron Content
        zenith_delay = 40.3 * tec / (frequency**2) * 1e16  # 米
        
        # 映射函数
        mapping = 1.0 / np.cos(np.arcsin(
            PhysicsConstants.EARTH_RADIUS / (PhysicsConstants.EARTH_RADIUS + 350000) * np.cos(elevation)
        ))
        
        delay = zenith_delay * mapping
        
        return delay


class OrbitalDynamics:
    """轨道动力学"""
    
    @staticmethod
    def two_body_acceleration(r, use_torch=False):
        """
        二体问题加速度
        
        Args:
            r: 位置向量 [..., 3] (m)
            
        Returns:
            a: 加速度 [..., 3] (m/s²)
        """
        if use_torch:
            r_norm = torch.norm(r, dim=-1, keepdim=True)
            a = -PhysicsConstants.GM * r / (r_norm ** 3)
        else:
            r_norm = np.linalg.norm(r, axis=-1, keepdims=True)
            a = -PhysicsConstants.GM * r / (r_norm ** 3)
        
        return a
    
    @staticmethod
    def atmospheric_drag(r, v, Cd=2.2, A_over_m=0.01):
        """
        大气阻力加速度
        
        Args:
            r: 位置向量 [..., 3] (m)
            v: 速度向量 [..., 3] (m/s)
            Cd: 阻力系数
            A_over_m: 面质比 (m²/kg)
            
        Returns:
            a_drag: 阻力加速度 [..., 3] (m/s²)
        """
        # 简化的大气密度模型
        h = np.linalg.norm(r, axis=-1) - PhysicsConstants.EARTH_RADIUS
        rho = 1.225 * np.exp(-h / 8500)  # kg/m³
        
        v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
        a_drag = -0.5 * rho[..., np.newaxis] * Cd * A_over_m * v_norm * v
        
        return a_drag

