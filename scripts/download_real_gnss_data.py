#!/usr/bin/env python3
"""
真实GNSS数据下载脚本
从多个IGS数据中心下载RINEX数据
"""

import os
import sys
import requests
import gzip
import shutil
from pathlib import Path
from datetime import datetime, timedelta
import time

class GNSSDataDownloader:
    """GNSS数据下载器"""

    def __init__(self, data_dir="./real_gnss_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # IGS数据中心列表（按优先级排序）
        self.data_centers = [
            {
                'name': 'CDDIS (NASA)',
                'base_url': 'https://cddis.nasa.gov/archive/gnss/data/daily',
                'requires_auth': True
            },
            {
                'name': 'IGN (France)',
                'base_url': 'ftp://igs.ensg.ign.fr/pub/igs/data',
                'requires_auth': False
            },
            {
                'name': 'SOPAC (UCSD)',
                'base_url': 'http://garner.ucsd.edu/pub/rinex',
                'requires_auth': False
            },
            {
                'name': 'WHU (China)',
                'base_url': 'ftp://igs.gnsswhu.cn/pub/gps/data/daily',
                'requires_auth': False
            }
        ]

        # 推荐的高质量IGS站点
        self.recommended_stations = [
            'algo',  # 加拿大，高纬度
            'zimm',  # 瑞士，中纬度，高精度
            'wtzr',  # 德国，稳定
            'usno',  # 美国，精密时频
            'onsa',  # 瑞典，北欧
            'kiru',  # 瑞典，极地
            'iisc',  # 印度，热带
            'darw',  # 澳大利亚
            'pots',  # 德国，GFZ
            'brux'   # 比利时，稳定
        ]

    def get_doy_year(self, date):
        """将日期转换为年份和年积日"""
        if isinstance(date, str):
            date = datetime.strptime(date, '%Y-%m-%d')

        year = date.year
        doy = date.timetuple().tm_yday

        return year, doy

    def build_rinex_filename(self, station, year, doy, file_type='obs'):
        """构建RINEX文件名"""
        # RINEX 2.x命名规则
        year_short = str(year)[-2:]

        if file_type == 'obs':
            return f"{station.lower()}{doy:03d}0.{year_short}o"
        elif file_type == 'nav':
            return f"{station.lower()}{doy:03d}0.{year_short}n"
        elif file_type == 'met':
            return f"{station.lower()}{doy:03d}0.{year_short}m"

        return None

    def download_file_with_retry(self, url, output_path, max_retries=3):
        """带重试的文件下载"""
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }

        for attempt in range(max_retries):
            try:
                print(f"尝试下载 {url} (尝试 {attempt + 1}/{max_retries})")

                response = requests.get(url, headers=headers, timeout=30, stream=True)

                if response.status_code == 200:
                    with open(output_path, 'wb') as f:
                        shutil.copyfileobj(response.raw, f)

                    print(f"✓ 下载成功: {output_path}")
                    return True
                else:
                    print(f"✗ HTTP {response.status_code}: {url}")

            except Exception as e:
                print(f"✗ 下载失败: {e}")

            if attempt < max_retries - 1:
                time.sleep(2)  # 等待2秒后重试

        return False

    def decompress_file(self, file_path):
        """解压缩文件"""
        if file_path.suffix == '.Z':
            # Unix compress格式
            try:
                import subprocess
                result = subprocess.run(['uncompress', str(file_path)],
                                      capture_output=True, text=True)
                if result.returncode == 0:
                    return file_path.with_suffix('')
            except:
                pass

        elif file_path.suffix == '.gz':
            # Gzip格式
            try:
                output_path = file_path.with_suffix('')
                with gzip.open(file_path, 'rb') as f_in:
                    with open(output_path, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
                return output_path
            except:
                pass

        return file_path

    def download_station_data(self, station, date, file_types=['obs', 'nav']):
        """下载指定站点的数据"""
        year, doy = self.get_doy_year(date)
        downloaded_files = []

        print(f"\n=== 下载站点 {station.upper()} 的数据 ({date}) ===")

        for file_type in file_types:
            filename = self.build_rinex_filename(station, year, doy, file_type)
            if not filename:
                continue

            # 尝试不同的压缩格式
            for ext in ['.Z', '.gz', '']:
                compressed_filename = filename + ext

                # 尝试不同的数据中心
                for center in self.data_centers:
                    if center['requires_auth']:
                        continue  # 跳过需要认证的数据中心

                    # 构建URL
                    if 'ftp://' in center['base_url']:
                        url = f"{center['base_url']}/{year}/{doy:03d}/{year}{doy:03d}{ext}/{compressed_filename}"
                    else:
                        url = f"{center['base_url']}/{year}/{doy:03d}/{year}{doy:03d}{ext}/{compressed_filename}"

                    output_path = self.data_dir / compressed_filename

                    if self.download_file_with_retry(url, output_path):
                        # 解压缩
                        decompressed_path = self.decompress_file(output_path)
                        downloaded_files.append(decompressed_path)

                        # 删除压缩文件
                        if decompressed_path != output_path and output_path.exists():
                            output_path.unlink()

                        break
                else:
                    continue  # 如果没有break，继续尝试下一个扩展名
                break  # 如果成功下载，跳出扩展名循环

        return downloaded_files

    def download_sample_dataset(self, num_days=3, stations=None):
        """下载示例数据集"""
        if stations is None:
            stations = self.recommended_stations[:3]  # 取前3个推荐站点

        print("=== 下载真实GNSS数据集 ===")
        print(f"站点: {stations}")
        print(f"天数: {num_days}")

        # 选择最近的日期（避免实时数据处理延迟）
        start_date = datetime.now() - timedelta(days=7)  # 7天前的数据

        all_downloaded_files = []

        for i in range(num_days):
            current_date = start_date + timedelta(days=i)
            date_str = current_date.strftime('%Y-%m-%d')

            for station in stations:
                files = self.download_station_data(station, date_str)
                all_downloaded_files.extend(files)

        print(f"\n=== 下载完成 ===")
        print(f"共下载 {len(all_downloaded_files)} 个文件")
        print(f"保存路径: {self.data_dir}")

        return all_downloaded_files

    def download_android_sample(self):
        """下载Android GNSS Logger示例数据"""
        # Android Raw GNSS数据示例
        android_urls = [
            "https://github.com/google/gps-measurement-tools/raw/master/GNSSLogger/app/src/main/assets/log_2017_05_25_20_25_07.txt",
            "https://github.com/google/gps-measurement-tools/raw/master/GNSSLogger/app/src/main/assets/log_2017_05_10_13_19_59.txt"
        ]

        android_dir = self.data_dir / "android_gnss"
        android_dir.mkdir(exist_ok=True)

        print("\n=== 下载Android GNSS Logger数据 ===")

        downloaded_files = []
        for url in android_urls:
            filename = url.split('/')[-1]
            output_path = android_dir / filename

            if self.download_file_with_retry(url, output_path):
                downloaded_files.append(output_path)

        return downloaded_files

    def create_data_info(self, downloaded_files):
        """创建数据信息文件"""
        info = {
            'download_time': datetime.now().isoformat(),
            'files': []
        }

        for file_path in downloaded_files:
            if file_path.exists():
                stat = file_path.stat()
                info['files'].append({
                    'name': file_path.name,
                    'size': stat.st_size,
                    'type': 'RINEX' if file_path.suffix in ['.o', '.n', '.m'] else 'other'
                })

        info_file = self.data_dir / "data_info.json"
        import json
        with open(info_file, 'w') as f:
            json.dump(info, f, indent=2)

        print(f"数据信息已保存: {info_file}")


def main():
    """主函数"""
    print("=== 真实GNSS数据下载工具 ===")

    # 创建下载器
    downloader = GNSSDataDownloader()

    try:
        # 下载RINEX数据
        print("\n1. 尝试下载IGS RINEX数据...")
        rinex_files = downloader.download_sample_dataset(
            num_days=2,
            stations=['algo', 'zimm']
        )

        # 下载Android数据
        print("\n2. 下载Android GNSS数据...")
        android_files = downloader.download_android_sample()

        # 合并文件列表
        all_files = rinex_files + android_files

        # 创建数据信息
        if all_files:
            downloader.create_data_info(all_files)

        print("\n=== 下载总结 ===")
        print(f"RINEX文件: {len(rinex_files)}")
        print(f"Android文件: {len(android_files)}")
        print(f"总计: {len(all_files)}")

        if all_files:
            print(f"\n数据保存在: {downloader.data_dir}")
            print("你现在可以使用这些真实数据进行PINN训练了！")
        else:
            print("\n⚠️ 没有成功下载任何文件")
            print("建议手动从以下网站下载:")
            print("- https://cddis.nasa.gov/Data_and_Derived_Products/GNSS/")
            print("- https://github.com/google/gps-measurement-tools")

    except KeyboardInterrupt:
        print("\n下载被用户中断")
    except Exception as e:
        print(f"\n下载过程出错: {e}")


if __name__ == "__main__":
    main()