# tle_loader_robust.py

"""
TLE下载与加载工具（健壮版）
从 CelesTrak 或 Space-Track 下载 TLE，并提供本地缓存与失败回退功能。
"""

from typing import Dict, List
import os
from pathlib import Path
import datetime
import requests

from skyfield.api import load, EarthSatellite

CELESTRAK_API_URL = "https://celestrak.org/NORAD/elements/gp.php"

def load_tle_satellites(
    group: str = 'starlink', 
    limit: int = 8, 
    source: str = 'celestrak',
    cache_dir: str = './tle_cache',
    max_age_hours: int = 6
) -> Dict[str, EarthSatellite]:
    """从 CelesTrak 或 Space-Track 下载 TLE，并使用本地缓存。

    Args:
        group: TLE分组 (例如: 'starlink', 'gnss', 'active')
        limit: 返回卫星数量上限
        source: 'celestrak' 或 'spacetrack' (缓存仅对 celestrak 生效)
        cache_dir: 存放 TLE 缓存文件的目录
        max_age_hours: 缓存文件的最大有效时间（小时）

    Returns:
        一个字典，键是卫星名称，值是 EarthSatellite 对象
    """
    ts = load.timescale()
    
    if source == 'celestrak':
        cache_path = Path(cache_dir)
        cache_path.mkdir(exist_ok=True)
        tle_file = cache_path / f"{group}.tle"

        # 检查缓存文件是否存在且在有效期内
        use_cache = False
        if tle_file.exists():
            mod_time = datetime.datetime.fromtimestamp(tle_file.stat().st_mtime)
            age_seconds = (datetime.datetime.now() - mod_time).total_seconds()
            if age_seconds < max_age_hours * 3600:
                print(f"-> 正在使用有效的本地 TLE 缓存: {tle_file}")
                use_cache = True
            else:
                print(f"-> TLE 缓存已过期 (存在时间: {age_seconds/3600:.1f} 小时)")

        tle_text = ""
        if use_cache:
            tle_text = tle_file.read_text()
        else:
            print(f"-> 正在从 CelesTrak API 下载最新的 '{group}' TLE 数据...")
            params = {'GROUP': group, 'FORMAT': 'tle'}
            try:
                resp = requests.get(CELESTRAK_API_URL, params=params, timeout=20)
                resp.raise_for_status()
                tle_text = resp.text
                with open(tle_file, 'w') as f:
                    f.write(tle_text)
                print(f"✓ 下载成功并更新缓存: {tle_file}")
            except requests.exceptions.RequestException as e:
                print(f"✗ TLE 下载失败: {e}")
                if tle_file.exists():
                    print("-> 将使用过期的缓存文件作为备用。")
                    tle_text = tle_file.read_text()
                else:
                    raise RuntimeError("网络请求失败且无本地缓存可用。") from e
        
        # 解析 TLE 文本
        lines = [ln.strip() for ln in tle_text.strip().split('\n') if ln.strip()]
        sats = {}
        for i in range(0, min(len(lines), limit*3), 3):
            name, l1, l2 = lines[i], lines[i+1], lines[i+2]
            if not (l1.startswith('1 ') and l2.startswith('2 ')): continue
            sats[name] = EarthSatellite(l1, l2, name, ts)
            
        if not sats:
            raise RuntimeError(f"未能从 TLE 数据源为 '{group}' 解析出任何卫星")
            
        print(f"✓ 成功加载了 {len(sats)} 颗卫星")
        return sats

    elif source == 'spacetrack':
        # Space-Track 部分逻辑保持不变
        return _load_from_spacetrack(limit, ts)

    else:
        raise ValueError(f'未知的 TLE 源: {source}')

def _load_from_spacetrack(limit: int, ts) -> Dict[str, EarthSatellite]:
    """从 Space-Track 加载数据的辅助函数"""
    print("-> 正在从 Space-Track API 下载 TLE 数据...")
    user = os.environ.get('SPACETRACK_USER')
    pwd = os.environ.get('SPACETRACK_PASS')
    if not user or not pwd:
        raise RuntimeError('环境变量 SPACETRACK_USER 或 SPACETRACK_PASS 未设置')
    
    session = requests.Session()
    login_url = 'https://www.space-track.org/ajaxauth/login'
    payload = {'identity': user, 'password': pwd}
    r = session.post(login_url, data=payload, timeout=20)
    r.raise_for_status()
    
    q = (
        'https://www.space-track.org/basicspacedata/query/'
        'class/tle_latest/OBJECT_NAME/STARLINK%25/ORDINAL/1/'
        f'limit/{limit}/orderby/NORAD_CAT_ID%20asc/format/json'
    )
    r = session.get(q, timeout=30)
    r.raise_for_status()
    data = r.json()
    
    if not data: raise RuntimeError('Space-Track API 返回了空数据集')
        
    sats = {}
    for d in data:
        name = d.get('OBJECT_NAME') or f"SAT-{d.get('NORAD_CAT_ID')}"
        l1, l2 = d.get('TLE_LINE1'), d.get('TLE_LINE2')
        if not (l1 and l2 and l1.startswith('1 ') and l2.startswith('2 ')): continue
        sats[name] = EarthSatellite(l1, l2, name, ts)
        
    if not sats: raise RuntimeError('未能从 Space-Track API 解析出 TLE 数据')

    print(f"✓ 成功加载了 {len(sats)} 颗卫星")
    return sats

if __name__ == '__main__':
    print("--- 测试 TLE 加载工具 (健壮版) ---")
    try:
        # 第一次运行会下载并创建缓存
        print("第一次运行:")
        sats1 = load_tle_satellites(group='starlink', limit=5)
        for name in sats1: print(f" - {name}")

        print("\n第二次运行 (应使用缓存):")
        sats2 = load_tle_satellites(group='starlink', limit=5)
        for name in sats2: print(f" - {name}")

    except (requests.exceptions.RequestException, RuntimeError) as e:
        print(f"\n错误: {e}")