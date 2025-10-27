"""
坐标转换工具模块
包含ECEF、ENU、LLA等坐标系之间的转换
"""

import numpy as np
import torch


class CoordinateTransform:
    """坐标转换类"""
    
    # WGS84椭球参数
    WGS84_A = 6378137.0  # 长半轴 (m)
    WGS84_F = 1.0 / 298.257223563  # 扁率
    WGS84_E2 = 2 * WGS84_F - WGS84_F ** 2  # 第一偏心率平方
    
    @staticmethod
    def lla_to_ecef(lat, lon, alt):
        """
        LLA (纬度、经度、高度) 转 ECEF (地心地固坐标系)
        
        Args:
            lat: 纬度 (弧度)
            lon: 经度 (弧度)
            alt: 高度 (米)
            
        Returns:
            x, y, z: ECEF坐标 (米)
        """
        a = CoordinateTransform.WGS84_A
        e2 = CoordinateTransform.WGS84_E2
        
        # 卯酉圈曲率半径
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        
        x = (N + alt) * np.cos(lat) * np.cos(lon)
        y = (N + alt) * np.cos(lat) * np.sin(lon)
        z = (N * (1 - e2) + alt) * np.sin(lat)
        
        return x, y, z
    
    @staticmethod
    def ecef_to_lla(x, y, z):
        """
        ECEF 转 LLA
        
        Args:
            x, y, z: ECEF坐标 (米)
            
        Returns:
            lat, lon, alt: 纬度、经度 (弧度)、高度 (米)
        """
        a = CoordinateTransform.WGS84_A
        e2 = CoordinateTransform.WGS84_E2
        
        # 经度
        lon = np.arctan2(y, x)
        
        # 纬度和高度 (迭代法)
        p = np.sqrt(x**2 + y**2)
        lat = np.arctan2(z, p * (1 - e2))
        
        for _ in range(5):  # 迭代5次
            N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
            alt = p / np.cos(lat) - N
            lat = np.arctan2(z, p * (1 - e2 * N / (N + alt)))
        
        return lat, lon, alt
    
    @staticmethod
    def ecef_to_enu(x, y, z, lat0, lon0, alt0):
        """
        ECEF 转 ENU (东北天坐标系)
        
        Args:
            x, y, z: 目标点ECEF坐标
            lat0, lon0, alt0: 参考点LLA坐标
            
        Returns:
            e, n, u: ENU坐标
        """
        # 参考点ECEF坐标
        x0, y0, z0 = CoordinateTransform.lla_to_ecef(lat0, lon0, alt0)
        
        # 相对位置
        dx = x - x0
        dy = y - y0
        dz = z - z0
        
        # 旋转矩阵
        sin_lat = np.sin(lat0)
        cos_lat = np.cos(lat0)
        sin_lon = np.sin(lon0)
        cos_lon = np.cos(lon0)
        
        e = -sin_lon * dx + cos_lon * dy
        n = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
        u = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
        
        return e, n, u
    
    @staticmethod
    def enu_to_ecef(e, n, u, lat0, lon0, alt0):
        """
        ENU 转 ECEF
        
        Args:
            e, n, u: ENU坐标
            lat0, lon0, alt0: 参考点LLA坐标
            
        Returns:
            x, y, z: ECEF坐标
        """
        # 参考点ECEF坐标
        x0, y0, z0 = CoordinateTransform.lla_to_ecef(lat0, lon0, alt0)
        
        # 旋转矩阵
        sin_lat = np.sin(lat0)
        cos_lat = np.cos(lat0)
        sin_lon = np.sin(lon0)
        cos_lon = np.cos(lon0)
        
        dx = -sin_lon * e - sin_lat * cos_lon * n + cos_lat * cos_lon * u
        dy = cos_lon * e - sin_lat * sin_lon * n + cos_lat * sin_lon * u
        dz = cos_lat * n + sin_lat * u
        
        x = x0 + dx
        y = y0 + dy
        z = z0 + dz
        
        return x, y, z


class QuaternionUtils:
    """四元数工具类"""
    
    @staticmethod
    def quat_to_dcm(q):
        """
        四元数转方向余弦矩阵 (DCM)
        
        Args:
            q: 四元数 [q0, q1, q2, q3] 或 [..., 4]
            
        Returns:
            DCM: 方向余弦矩阵 [..., 3, 3]
        """
        if isinstance(q, torch.Tensor):
            q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
            
            dcm = torch.zeros(q.shape[:-1] + (3, 3), device=q.device, dtype=q.dtype)
            
            dcm[..., 0, 0] = 1 - 2 * (q2**2 + q3**2)
            dcm[..., 0, 1] = 2 * (q1*q2 - q0*q3)
            dcm[..., 0, 2] = 2 * (q1*q3 + q0*q2)
            
            dcm[..., 1, 0] = 2 * (q1*q2 + q0*q3)
            dcm[..., 1, 1] = 1 - 2 * (q1**2 + q3**2)
            dcm[..., 1, 2] = 2 * (q2*q3 - q0*q1)
            
            dcm[..., 2, 0] = 2 * (q1*q3 - q0*q2)
            dcm[..., 2, 1] = 2 * (q2*q3 + q0*q1)
            dcm[..., 2, 2] = 1 - 2 * (q1**2 + q2**2)
        else:
            q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
            
            dcm = np.zeros(q.shape[:-1] + (3, 3))
            
            dcm[..., 0, 0] = 1 - 2 * (q2**2 + q3**2)
            dcm[..., 0, 1] = 2 * (q1*q2 - q0*q3)
            dcm[..., 0, 2] = 2 * (q1*q3 + q0*q2)
            
            dcm[..., 1, 0] = 2 * (q1*q2 + q0*q3)
            dcm[..., 1, 1] = 1 - 2 * (q1**2 + q3**2)
            dcm[..., 1, 2] = 2 * (q2*q3 - q0*q1)
            
            dcm[..., 2, 0] = 2 * (q1*q3 - q0*q2)
            dcm[..., 2, 1] = 2 * (q2*q3 + q0*q1)
            dcm[..., 2, 2] = 1 - 2 * (q1**2 + q2**2)
        
        return dcm
    
    @staticmethod
    def euler_to_quat(roll, pitch, yaw):
        """
        欧拉角转四元数
        
        Args:
            roll, pitch, yaw: 欧拉角 (弧度)
            
        Returns:
            q: 四元数 [q0, q1, q2, q3]
        """
        cr = np.cos(roll / 2)
        sr = np.sin(roll / 2)
        cp = np.cos(pitch / 2)
        sp = np.sin(pitch / 2)
        cy = np.cos(yaw / 2)
        sy = np.sin(yaw / 2)
        
        q0 = cr * cp * cy + sr * sp * sy
        q1 = sr * cp * cy - cr * sp * sy
        q2 = cr * sp * cy + sr * cp * sy
        q3 = cr * cp * sy - sr * sp * cy
        
        return np.array([q0, q1, q2, q3])
    
    @staticmethod
    def quat_to_euler(q):
        """
        四元数转欧拉角
        
        Args:
            q: 四元数 [q0, q1, q2, q3]
            
        Returns:
            roll, pitch, yaw: 欧拉角 (弧度)
        """
        q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (q0 * q1 + q2 * q3)
        cosr_cosp = 1 - 2 * (q1**2 + q2**2)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (q0 * q2 - q3 * q1)
        pitch = np.arcsin(np.clip(sinp, -1, 1))
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (q0 * q3 + q1 * q2)
        cosy_cosp = 1 - 2 * (q2**2 + q3**2)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        return roll, pitch, yaw

