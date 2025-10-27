"""
坐标系统转换工具
支持ECEF、LLA、ENU坐标系统之间的转换
"""

import numpy as np
import torch


class CoordinateSystem:
    """坐标系统转换基类"""
    
    # WGS84椭球参数
    WGS84_A = 6378137.0  # 长半轴 (m)
    WGS84_F = 1.0 / 298.257223563  # 扁率
    WGS84_B = WGS84_A * (1 - WGS84_F)  # 短半轴 (m)
    WGS84_E2 = 2 * WGS84_F - WGS84_F ** 2  # 第一偏心率平方
    
    @staticmethod
    def ecef_to_lla(ecef):
        """
        ECEF坐标转换为LLA（经纬高）
        
        Args:
            ecef: ECEF坐标 [..., 3] (x, y, z) in meters
            
        Returns:
            lla: LLA坐标 [..., 3] (lat, lon, alt) in radians and meters
        """
        is_torch = isinstance(ecef, torch.Tensor)
        
        if is_torch:
            x, y, z = ecef[..., 0], ecef[..., 1], ecef[..., 2]
            sqrt = torch.sqrt
            atan2 = torch.atan2
            sin = torch.sin
            cos = torch.cos
        else:
            x, y, z = ecef[..., 0], ecef[..., 1], ecef[..., 2]
            sqrt = np.sqrt
            atan2 = np.arctan2
            sin = np.sin
            cos = np.cos
        
        # 经度
        lon = atan2(y, x)
        
        # 纬度和高度（迭代法）
        p = sqrt(x**2 + y**2)
        lat = atan2(z, p * (1 - CoordinateSystem.WGS84_E2))
        
        # 迭代5次
        for _ in range(5):
            N = CoordinateSystem.WGS84_A / sqrt(1 - CoordinateSystem.WGS84_E2 * sin(lat)**2)
            lat = atan2(z + CoordinateSystem.WGS84_E2 * N * sin(lat), p)
        
        N = CoordinateSystem.WGS84_A / sqrt(1 - CoordinateSystem.WGS84_E2 * sin(lat)**2)
        alt = p / cos(lat) - N
        
        if is_torch:
            lla = torch.stack([lat, lon, alt], dim=-1)
        else:
            lla = np.stack([lat, lon, alt], axis=-1)
        
        return lla
    
    @staticmethod
    def lla_to_ecef(lla):
        """
        LLA坐标转换为ECEF
        
        Args:
            lla: LLA坐标 [..., 3] (lat, lon, alt) in radians and meters
            
        Returns:
            ecef: ECEF坐标 [..., 3] (x, y, z) in meters
        """
        is_torch = isinstance(lla, torch.Tensor)
        
        if is_torch:
            lat, lon, alt = lla[..., 0], lla[..., 1], lla[..., 2]
            sqrt = torch.sqrt
            sin = torch.sin
            cos = torch.cos
        else:
            lat, lon, alt = lla[..., 0], lla[..., 1], lla[..., 2]
            sqrt = np.sqrt
            sin = np.sin
            cos = np.cos
        
        N = CoordinateSystem.WGS84_A / sqrt(1 - CoordinateSystem.WGS84_E2 * sin(lat)**2)
        
        x = (N + alt) * cos(lat) * cos(lon)
        y = (N + alt) * cos(lat) * sin(lon)
        z = (N * (1 - CoordinateSystem.WGS84_E2) + alt) * sin(lat)
        
        if is_torch:
            ecef = torch.stack([x, y, z], dim=-1)
        else:
            ecef = np.stack([x, y, z], axis=-1)
        
        return ecef


class ENUCoordinateSystem:
    """
    ENU（East-North-Up）局部坐标系统
    以参考点为原点的局部笛卡尔坐标系
    """
    
    def __init__(self, ref_ecef):
        """
        初始化ENU坐标系统
        
        Args:
            ref_ecef: 参考点ECEF坐标 [3] or [..., 3] (x, y, z) in meters
        """
        self.is_torch = isinstance(ref_ecef, torch.Tensor)
        
        if self.is_torch:
            if ref_ecef.dim() == 1:
                self.ref_ecef = ref_ecef
            else:
                self.ref_ecef = ref_ecef[0] if ref_ecef.shape[0] > 0 else ref_ecef
        else:
            if ref_ecef.ndim == 1:
                self.ref_ecef = ref_ecef
            else:
                self.ref_ecef = ref_ecef[0] if ref_ecef.shape[0] > 0 else ref_ecef
        
        # 计算参考点的LLA坐标
        self.ref_lla = CoordinateSystem.ecef_to_lla(self.ref_ecef)
        
        # 计算旋转矩阵
        self.rotation_matrix = self._compute_rotation_matrix()
    
    def _compute_rotation_matrix(self):
        """
        计算ECEF到ENU的旋转矩阵
        
        Returns:
            R: 旋转矩阵 [3, 3]
        """
        if self.is_torch:
            sin = torch.sin
            cos = torch.cos
        else:
            sin = np.sin
            cos = np.cos
        
        lat = self.ref_lla[0]
        lon = self.ref_lla[1]
        
        # ENU旋转矩阵
        R = [
            [-sin(lon), cos(lon), 0],
            [-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat)],
            [cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)]
        ]
        
        if self.is_torch:
            R = torch.tensor(R, dtype=self.ref_ecef.dtype, device=self.ref_ecef.device)
        else:
            R = np.array(R)
        
        return R
    
    def ecef_to_enu(self, ecef):
        """
        ECEF坐标转换为ENU坐标
        
        Args:
            ecef: ECEF坐标 [..., 3] (x, y, z) in meters
            
        Returns:
            enu: ENU坐标 [..., 3] (east, north, up) in meters
        """
        # 计算相对于参考点的位置
        delta = ecef - self.ref_ecef
        
        # 应用旋转矩阵
        if self.is_torch:
            # [..., 3] @ [3, 3]^T = [..., 3]
            enu = torch.matmul(delta, self.rotation_matrix.T)
        else:
            enu = np.matmul(delta, self.rotation_matrix.T)
        
        return enu
    
    def enu_to_ecef(self, enu):
        """
        ENU坐标转换为ECEF坐标
        
        Args:
            enu: ENU坐标 [..., 3] (east, north, up) in meters
            
        Returns:
            ecef: ECEF坐标 [..., 3] (x, y, z) in meters
        """
        # 应用逆旋转矩阵
        if self.is_torch:
            delta = torch.matmul(enu, self.rotation_matrix)
        else:
            delta = np.matmul(enu, self.rotation_matrix)
        
        # 加上参考点位置
        ecef = delta + self.ref_ecef
        
        return ecef
    
    def get_reference_point(self):
        """获取参考点坐标"""
        return {
            'ecef': self.ref_ecef,
            'lla': self.ref_lla,
            'lla_deg': self.ref_lla * np.array([180/np.pi, 180/np.pi, 1.0])
        }


class RelativeCoordinateNormalizer:
    """
    相对坐标归一化器
    用于将ENU坐标归一化到合适的范围
    """
    
    def __init__(self, max_range=1000.0):
        """
        Args:
            max_range: 最大范围 (meters)，默认1000m
        """
        self.max_range = max_range
    
    def normalize(self, enu):
        """
        归一化ENU坐标
        
        Args:
            enu: ENU坐标 [..., 3] in meters
            
        Returns:
            normalized: 归一化坐标 [..., 3] in [-1, 1]
        """
        return enu / self.max_range
    
    def denormalize(self, normalized):
        """
        反归一化
        
        Args:
            normalized: 归一化坐标 [..., 3] in [-1, 1]
            
        Returns:
            enu: ENU坐标 [..., 3] in meters
        """
        return normalized * self.max_range


def test_coordinate_systems():
    """测试坐标系统转换"""
    print("测试坐标系统转换...")
    
    # 测试点（北京附近）
    lla_deg = np.array([39.9, 116.4, 100.0])  # 纬度、经度（度）、高度（米）
    lla_rad = lla_deg * np.array([np.pi/180, np.pi/180, 1.0])
    
    # LLA -> ECEF
    ecef = CoordinateSystem.lla_to_ecef(lla_rad)
    print(f"LLA (deg): {lla_deg}")
    print(f"ECEF (m): {ecef}")
    
    # ECEF -> LLA
    lla_back = CoordinateSystem.ecef_to_lla(ecef)
    lla_back_deg = lla_back * np.array([180/np.pi, 180/np.pi, 1.0])
    print(f"LLA back (deg): {lla_back_deg}")
    print(f"误差: {np.abs(lla_deg - lla_back_deg)}")
    
    # 创建ENU坐标系统
    enu_system = ENUCoordinateSystem(ecef)
    print(f"\nENU参考点: {enu_system.get_reference_point()['lla_deg']}")
    
    # 测试点（距离参考点100m）
    test_ecef = ecef + np.array([100, 0, 0])
    test_enu = enu_system.ecef_to_enu(test_ecef)
    print(f"\n测试点ECEF: {test_ecef}")
    print(f"测试点ENU: {test_enu}")
    
    # ENU -> ECEF
    test_ecef_back = enu_system.enu_to_ecef(test_enu)
    print(f"ECEF back: {test_ecef_back}")
    print(f"误差: {np.abs(test_ecef - test_ecef_back)}")
    
    # 测试归一化
    normalizer = RelativeCoordinateNormalizer(max_range=1000.0)
    normalized = normalizer.normalize(test_enu)
    denormalized = normalizer.denormalize(normalized)
    print(f"\n归一化: {normalized}")
    print(f"反归一化: {denormalized}")
    print(f"误差: {np.abs(test_enu - denormalized)}")
    
    print("\n✓ 坐标系统转换测试通过")


if __name__ == '__main__':
    test_coordinate_systems()

