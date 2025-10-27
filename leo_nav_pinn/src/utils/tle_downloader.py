"""
TLE数据下载器
从Celestrak等公开源下载真实的LEO卫星TLE数据
"""

import requests
import numpy as np
from datetime import datetime
from pathlib import Path
from skyfield.api import load, EarthSatellite, wgs84
import json


class TLEDownloader:
    """TLE数据下载器"""
    
    # Celestrak TLE数据源
    TLE_SOURCES = {
        'starlink': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle',
        'oneweb': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=oneweb&FORMAT=tle',
        'iridium': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium&FORMAT=tle',
        'globalstar': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=globalstar&FORMAT=tle',
        'gps': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=gps-ops&FORMAT=tle',
        'galileo': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=galileo&FORMAT=tle',
        'beidou': 'https://celestrak.org/NORAD/elements/gp.php?GROUP=beidou&FORMAT=tle',
    }
    
    def __init__(self, data_dir='../data/tle_data'):
        """
        初始化TLE下载器
        
        Args:
            data_dir: TLE数据保存目录
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_tle(self, constellation='starlink', max_sats=50):
        """
        下载TLE数据
        
        Args:
            constellation: 星座名称
            max_sats: 最大卫星数量
            
        Returns:
            tle_data: TLE数据字典
        """
        print(f"\n=== 下载 {constellation.upper()} TLE数据 ===")
        
        if constellation not in self.TLE_SOURCES:
            print(f"⚠ 不支持的星座: {constellation}")
            print(f"支持的星座: {list(self.TLE_SOURCES.keys())}")
            return None
        
        try:
            # 下载TLE数据
            url = self.TLE_SOURCES[constellation]
            print(f"正在从 Celestrak 下载...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # 解析TLE数据
            lines = response.text.strip().split('\n')
            tle_data = {}
            
            i = 0
            count = 0
            while i < len(lines) and count < max_sats:
                if i + 2 < len(lines):
                    name = lines[i].strip()
                    line1 = lines[i + 1].strip()
                    line2 = lines[i + 2].strip()
                    
                    # 验证TLE格式
                    if line1.startswith('1 ') and line2.startswith('2 '):
                        tle_data[name] = [name, line1, line2]
                        count += 1
                    
                    i += 3
                else:
                    break
            
            print(f"✓ 成功下载 {len(tle_data)} 颗卫星的TLE数据")
            
            # 保存到文件
            self._save_tle(tle_data, constellation)
            
            return tle_data
            
        except Exception as e:
            print(f"✗ 下载失败: {e}")
            return None
    
    def _save_tle(self, tle_data, constellation):
        """保存TLE数据到文件"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = self.data_dir / f'{constellation}_{timestamp}.txt'
        
        with open(filename, 'w') as f:
            for name, tle in tle_data.items():
                f.write(f"{tle[0]}\n")
                f.write(f"{tle[1]}\n")
                f.write(f"{tle[2]}\n")
        
        print(f"✓ TLE数据已保存到: {filename}")
    
    def load_tle(self, filename):
        """从文件加载TLE数据"""
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            print(f"✗ 文件不存在: {filepath}")
            return None
        
        tle_data = {}
        with open(filepath, 'r') as f:
            lines = f.readlines()
            
        i = 0
        while i < len(lines):
            if i + 2 < len(lines):
                name = lines[i].strip()
                line1 = lines[i + 1].strip()
                line2 = lines[i + 2].strip()
                
                if line1.startswith('1 ') and line2.startswith('2 '):
                    tle_data[name] = [name, line1, line2]
                
                i += 3
            else:
                break
        
        print(f"✓ 从文件加载了 {len(tle_data)} 颗卫星的TLE数据")
        return tle_data
    
    def compute_satellite_positions(self, tle_data, time_range, observer_lat=None, 
                                    observer_lon=None, observer_alt=0):
        """
        计算卫星位置
        
        Args:
            tle_data: TLE数据字典
            time_range: 时间序列（秒）
            observer_lat: 观测者纬度（弧度）
            observer_lon: 观测者经度（弧度）
            observer_alt: 观测者高度（米）
            
        Returns:
            sat_positions: 卫星位置字典 (ECEF坐标)
            sat_velocities: 卫星速度字典
            visible_sats: 可见卫星列表（如果提供观测者位置）
        """
        print(f"\n=== 计算卫星位置 ===")
        
        # 加载时间系统
        ts = load.timescale()
        
        # 创建卫星对象
        satellites = {}
        for name, tle in tle_data.items():
            try:
                satellites[name] = EarthSatellite(tle[1], tle[2], tle[0], ts)
            except Exception as e:
                print(f"⚠ 跳过卫星 {name}: {e}")
                continue
        
        # 计算位置
        sat_positions = {}
        sat_velocities = {}
        
        # 参考时间
        ref_time = datetime(2024, 10, 6, 12, 0, 0)
        
        for name, sat in satellites.items():
            positions = []
            velocities = []
            
            for t in time_range:
                # 转换为Skyfield时间
                from datetime import timedelta
                dt = ref_time + timedelta(seconds=float(t))
                skyfield_time = ts.utc(dt.year, dt.month, dt.day, 
                                      dt.hour, dt.minute, dt.second)
                
                # 计算位置和速度
                geocentric = sat.at(skyfield_time)
                pos = geocentric.position.km * 1000  # 转换为米
                vel = geocentric.velocity.km_per_s * 1000  # 转换为m/s
                
                positions.append(pos)
                velocities.append(vel)
            
            sat_positions[name] = np.array(positions)
            sat_velocities[name] = np.array(velocities)
        
        print(f"✓ 计算了 {len(satellites)} 颗卫星的轨迹")
        print(f"✓ 时间点数: {len(time_range)}")
        
        # 如果提供了观测者位置，计算可见卫星
        visible_sats = None
        if observer_lat is not None and observer_lon is not None:
            visible_sats = self._compute_visible_satellites(
                sat_positions, observer_lat, observer_lon, observer_alt
            )
            print(f"✓ 平均可见卫星数: {np.mean([len(v) for v in visible_sats]):.1f}")
        
        return sat_positions, sat_velocities, visible_sats
    
    def _compute_visible_satellites(self, sat_positions, observer_lat, 
                                    observer_lon, observer_alt, 
                                    elevation_mask=10.0):
        """
        计算可见卫星
        
        Args:
            sat_positions: 卫星位置字典
            observer_lat: 观测者纬度（弧度）
            observer_lon: 观测者经度（弧度）
            observer_alt: 观测者高度（米）
            elevation_mask: 高度角掩码（度）
            
        Returns:
            visible_sats: 每个时刻的可见卫星列表
        """
        from ..utils import CoordinateTransform
        
        # 观测者ECEF位置
        obs_x, obs_y, obs_z = CoordinateTransform.lla_to_ecef(
            observer_lat, observer_lon, observer_alt
        )
        obs_pos = np.array([obs_x, obs_y, obs_z])
        
        # 获取时间点数
        first_sat = list(sat_positions.keys())[0]
        num_times = len(sat_positions[first_sat])
        
        visible_sats = []
        
        for t in range(num_times):
            visible_at_t = []
            
            for name, positions in sat_positions.items():
                sat_pos = positions[t]
                
                # 计算卫星到观测者的向量
                sat_to_obs = sat_pos - obs_pos
                distance = np.linalg.norm(sat_to_obs)
                
                # 计算高度角
                # 简化计算：使用向量夹角
                obs_zenith = obs_pos / np.linalg.norm(obs_pos)
                cos_zenith = np.dot(sat_to_obs, obs_zenith) / distance
                elevation = 90 - np.rad2deg(np.arccos(np.clip(cos_zenith, -1, 1)))
                
                # 检查是否可见
                if elevation > elevation_mask:
                    visible_at_t.append(name)
            
            visible_sats.append(visible_at_t)
        
        return visible_sats
    
    def get_satellite_info(self, tle_data):
        """获取卫星信息"""
        ts = load.timescale()
        
        info = {}
        for name, tle in tle_data.items():
            try:
                sat = EarthSatellite(tle[1], tle[2], tle[0], ts)
                
                # 提取轨道参数
                info[name] = {
                    'name': name,
                    'norad_id': sat.model.satnum,
                    'epoch': sat.epoch.utc_iso(),
                    'inclination': sat.model.inclo * 180 / np.pi,  # 度
                    'eccentricity': sat.model.ecco,
                    'mean_motion': sat.model.no_kozai * 1440 / (2 * np.pi),  # 圈/天
                }
            except Exception as e:
                print(f"⚠ 无法解析卫星 {name}: {e}")
                continue
        
        return info


def main():
    """测试TLE下载器"""
    downloader = TLEDownloader()
    
    # 下载Starlink TLE数据
    tle_data = downloader.download_tle('starlink', max_sats=20)
    
    if tle_data:
        # 获取卫星信息
        info = downloader.get_satellite_info(tle_data)
        
        print("\n=== 卫星信息 ===")
        for name, sat_info in list(info.items())[:5]:
            print(f"\n{name}:")
            print(f"  NORAD ID: {sat_info['norad_id']}")
            print(f"  倾角: {sat_info['inclination']:.2f}°")
            print(f"  偏心率: {sat_info['eccentricity']:.6f}")
            print(f"  平均运动: {sat_info['mean_motion']:.2f} 圈/天")


if __name__ == '__main__':
    main()

