#!/usr/bin/env python3
"""
将真实GNSS/IMU/真值转换为本项目训练所需的 dataset.npz

优先适配 HKUST UrbanNav（含 RINEX 观测 + 导航 + IMU + 参考真值），也可用于
任意含 RINEX 观测/导航的真实数据（通过参数指定文件路径）。

输出 data/train/urbannav_dataset.npz（可自定义），包含：
- observations: [N, S+6] = 伪距(前S颗卫星) + IMU窗口末帧(6维)
- pseudoranges: [N, S]
- sat_positions: [N, S, 3]（若未提供导航文件或未计算，则为0填充）
- imu_data: [N, W, 6]
- timestamps: [N]（秒，起点=0）
- ground_truth: [N, 10] = pos(3, ECEF米) + vel(3, m/s, 若无则0) + quat(4, 无姿态则单位四元数)
- num_samples: 标量N

注意：脚本尽量鲁棒地处理缺失项：
- 没有IMU：自动填零；
- 没有导航文件：sat_positions 置零，后续训练可关闭几何约束；
- 真值只有经纬高：自动转换为ECEF；
- 时间对齐按最邻近方式（±0.5秒窗口内）。

依赖：georinex, xarray, pandas, numpy, pymap3d
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Optional

# 第三方
try:
    import georinex as gr  # 读取RINEX
except Exception:
    gr = None

try:
    import pymap3d as pm
except Exception:
    pm = None


def _to_seconds(ts: np.ndarray) -> np.ndarray:
    """np.datetime64 -> float seconds (since first sample)."""
    ts = pd.to_datetime(ts).astype('int64') / 1e9  # ns -> s
    ts = ts - ts[0]
    return ts.astype(np.float64)


def _pick_code_field(ds) -> str:
    """根据可用字段选择一个常见的码观测字段（优先GPS L1 C/A: C1C）。"""
    candidates = [
        'C1C', 'C1W', 'C1P',  # GPS L1
        'C2W', 'C2P',         # GPS L2（备选）
        'C5Q',                # GPS L5（备选）
    ]
    for c in candidates:
        if c in ds.data_vars:
            return c
    # 兜底：选择第一个包含'C'的变量
    for name in ds.data_vars:
        if name.startswith('C'):
            return name
    raise RuntimeError("未在RINEX中找到可用的码观测字段（C1C/C1W/...）。")


def _load_rinex_observations(obs_path: Path, max_sats: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    读取RINEX观测，返回 (times_s, sv_list, pseudoranges, snr)
    - times_s: [T]
    - sv_list: [Ns] 卫星ID字符串（如 G01,G02,...）
    - pseudoranges: [T, Ns]（米）
    - snr: [T, Ns]（dB-Hz，若无则全NaN）
    """
    if gr is None:
        raise RuntimeError("缺少 georinex 依赖，请先安装：pip install georinex xarray netcdf4")
    ds = gr.load(str(obs_path))  # xarray.Dataset
    code = _pick_code_field(ds)

    # 仅保留GPS（G*）
    sv_all = ds.sv.values
    mask_gps = np.array([str(sv).startswith('G') for sv in sv_all])
    sv = sv_all[mask_gps]
    if len(sv) == 0:
        raise RuntimeError("RINEX观测中未找到GPS卫星（标识以'G'开头）")

    # 观测与时间
    pr = ds[code].sel(sv=sv)  # [time, sv]
    times = pr.time.values
    times_s = _to_seconds(times)

    # SNR（若有）
    snr = None
    for sn_field in ['S1C', 'S1W', 'S1P', 'S1', 'SNR']:
        if sn_field in ds.data_vars:
            try:
                snr = ds[sn_field].sel(sv=sv).values
            except Exception:
                snr = None
            break
    if snr is None:
        snr = np.full(pr.values.shape, np.nan, dtype=np.float32)

    # 选择信噪比最好的前 max_sats 颗卫星（按全时段平均SNR排序；若缺失SNR，按数据可用率排序）
    pr_np = pr.values.astype(np.float64)  # [T,Ns]
    valid_counts = np.isfinite(pr_np).sum(axis=0)
    if np.isfinite(snr).any():
        snr_mean = np.nanmean(snr, axis=0)
        order = np.argsort(-(np.nan_to_num(snr_mean, nan=0.0)))
    else:
        order = np.argsort(-valid_counts)
    keep = order[:max_sats]
    sv_keep = sv[keep]
    pr_keep = pr_np[:, keep]
    snr_keep = snr[:, keep]

    # 缺测线性插值/前向填充，仍缺失则用列中位数
    for j in range(pr_keep.shape[1]):
        col = pr_keep[:, j]
        idx = np.where(np.isfinite(col))[0]
        if len(idx) == 0:
            pr_keep[:, j] = np.nan
            continue
        # 前后填充
        first, last = idx[0], idx[-1]
        if first > 0:
            pr_keep[:first, j] = col[first]
        if last < len(col) - 1:
            pr_keep[last+1:, j] = col[last]
        # 线性插值
        bad = ~np.isfinite(col)
        if bad.any():
            x = idx
            y = col[idx]
            pr_keep[bad, j] = np.interp(np.where(bad)[0], x, y)
        # 仍有NaN，用中位数兜底
        m = np.nanmedian(pr_keep[:, j])
        pr_keep[:, j] = np.nan_to_num(pr_keep[:, j], nan=m)

    return times_s, sv_keep, pr_keep.astype(np.float32), snr_keep.astype(np.float32)


def _load_imu_csv(imu_path: Optional[Path]) -> Optional[pd.DataFrame]:
    if imu_path is None or not imu_path.exists():
        return None
    # 期望列名：timestamp(s or ns/ms/us), ax, ay, az, gx, gy, gz
    df = pd.read_csv(imu_path)
    cols = {c.lower(): c for c in df.columns}
    # 归一化时间列名
    tcol = None
    for k in ['time', 'timestamp', 'gps_time', 'utc', 'sec', 'unix']:
        if k in cols:
            tcol = cols[k]
            break
    if tcol is None:
        raise RuntimeError("IMU CSV 未找到时间列（time/timestamp/utc/...）")
    t = df[tcol].to_numpy().astype(np.float64)
    # 粗略归一化为秒
    # 若数值过大（>1e12）认为是ns；>1e9认为是s级Unix秒；>1e6认为是ms；>1e3认为是us
    tmax = float(np.nanmax(t)) if t.size else 0
    if tmax > 1e12:
        t = t / 1e9
    elif tmax > 1e9 + 1e6:
        # 认为已是Unix秒；对齐到相对时间由主流程完成
        pass
    elif tmax > 1e6:
        t = t / 1e3
    elif tmax > 1e3:
        t = t / 1e6
    # 传感器列
    def pick(*names):
        for n in names:
            if n in cols:
                return df[cols[n]].to_numpy().astype(np.float64)
        return None
    ax = pick('ax', 'acc_x', 'acce_x', 'accx')
    ay = pick('ay', 'acc_y', 'acce_y', 'accy')
    az = pick('az', 'acc_z', 'acce_z', 'accz')
    gx = pick('gx', 'gyro_x', 'gyrox')
    gy = pick('gy', 'gyro_y', 'gyroy')
    gz = pick('gz', 'gyro_z', 'gyroz')
    if any(v is None for v in [ax, ay, az, gx, gy, gz]):
        raise RuntimeError("IMU CSV 缺少所需列（ax,ay,az,gx,gy,gz）")
    imu_df = pd.DataFrame({
        't': t - t[0],
        'ax': ax, 'ay': ay, 'az': az,
        'gx': gx, 'gy': gy, 'gz': gz
    })
    return imu_df


def _load_gt(gt_path: Optional[Path]) -> Optional[pd.DataFrame]:
    if gt_path is None or not gt_path.exists():
        return None
    df = pd.read_csv(gt_path)
    cols = {c.lower(): c for c in df.columns}
    # 时间列
    tcol = None
    for k in ['time', 'timestamp', 'gps_time', 'utc', 'sec', 'unix']:
        if k in cols:
            tcol = cols[k]
            break
    if tcol is None:
        raise RuntimeError("真值 CSV 未找到时间列")
    t = df[cols[tcol]].to_numpy().astype(np.float64)
    t = t - t[0]
    # 位置列（优先ECEF x,y,z；否则lat,lon,h）
    def has(*names):
        return all(n in cols for n in names)
    if has('x', 'y', 'z'):
        x = df[cols['x']].to_numpy().astype(np.float64)
        y = df[cols['y']].to_numpy().astype(np.float64)
        z = df[cols['z']].to_numpy().astype(np.float64)
    elif has('lat', 'lon', 'h') or has('latitude', 'longitude', 'alt'):
        if pm is None:
            raise RuntimeError("需要 pymap3d 将经纬高转换为ECEF：pip install pymap3d")
        lat = df[cols.get('lat', cols.get('latitude'))].to_numpy().astype(np.float64)
        lon = df[cols.get('lon', cols.get('longitude'))].to_numpy().astype(np.float64)
        h = df[cols.get('h', cols.get('alt'))].to_numpy().astype(np.float64)
        # 若是度制
        if np.nanmax(np.abs(lat)) > 3.2:  # >~ 180deg
            lat = np.deg2rad(lat)
            lon = np.deg2rad(lon)
        x, y, z = pm.geodetic2ecef(lat, lon, h)
    else:
        raise RuntimeError("真值 CSV 需包含 (x,y,z) 或 (lat,lon,h/alt) 列")
    # 速度（若无则填0）
    vx = df[cols['vx']].to_numpy().astype(np.float64) if 'vx' in cols else np.zeros_like(x)
    vy = df[cols['vy']].to_numpy().astype(np.float64) if 'vy' in cols else np.zeros_like(y)
    vz = df[cols['vz']].to_numpy().astype(np.float64) if 'vz' in cols else np.zeros_like(z)
    gt = pd.DataFrame({'t': t, 'x': x, 'y': y, 'z': z, 'vx': vx, 'vy': vy, 'vz': vz})
    gt.sort_values('t', inplace=True)
    return gt


def _align_imu_windows(imu_df: Optional[pd.DataFrame], ref_t: np.ndarray, win: int, rate: float) -> Tuple[np.ndarray, np.ndarray]:
    """根据GNSS历元，构造 IMU 滑窗 [N, W, 6] 和“窗口末帧” [N,6]。
    若 imu_df 为 None，则返回零张量。
    """
    N = len(ref_t)
    if imu_df is None or imu_df.empty:
        return np.zeros((N, win, 6), dtype=np.float32), np.zeros((N, 6), dtype=np.float32)
    dt = 1.0 / rate
    imu_t = imu_df['t'].to_numpy().astype(np.float64)
    arr = imu_df[['ax', 'ay', 'az', 'gx', 'gy', 'gz']].to_numpy().astype(np.float64)
    out_seq = np.zeros((N, win, 6), dtype=np.float32)
    out_last = np.zeros((N, 6), dtype=np.float32)
    for i, t in enumerate(ref_t):
        start = t - (win - 1) * dt
        end = t + 1e-6
        sel = (imu_t >= start) & (imu_t <= end)
        seg = arr[sel]
        if seg.shape[0] == 0:
            continue
        # 若长度不足，前向填充
        if seg.shape[0] < win:
            pad = np.repeat(seg[0:1], win - seg.shape[0], axis=0)
            seg = np.vstack([pad, seg])
        else:
            seg = seg[-win:]
        out_seq[i] = seg.astype(np.float32)
        out_last[i] = seg[-1].astype(np.float32)
    return out_seq, out_last


def main():
    ap = argparse.ArgumentParser(description='准备真实GNSS/IMU数据为 dataset.npz')
    ap.add_argument('--obs', type=str, required=True, help='RINEX 观测文件路径 (rover.obs/xxO)')
    ap.add_argument('--nav', type=str, default=None, help='RINEX 导航文件路径 (brdc.nav/xxN)，可选')
    ap.add_argument('--imu', type=str, default=None, help='IMU CSV 文件（含 time, ax,ay,az,gx,gy,gz）')
    ap.add_argument('--gt', type=str, default=None, help='真值 CSV（列包含 x,y,z 或 lat,lon,h/alt；可选 vx,vy,vz）')
    ap.add_argument('--max-sats', type=int, default=10, help='每历元最多保留卫星数')
    ap.add_argument('--imu-rate', type=float, default=100.0, help='IMU 采样率Hz（用于滑窗切片）')
    ap.add_argument('--imu-window', type=int, default=100, help='IMU 窗口长度（样本数）')
    ap.add_argument('--out', type=str, default='data/train/urbannav_dataset.npz', help='输出 npz 路径')
    args = ap.parse_args()

    obs_path = Path(args.obs)
    if not obs_path.exists():
        raise SystemExit(f"观测文件不存在: {obs_path}")

    # 1) 读取伪距，选择前S颗卫星
    times_s, sv_keep, pr_keep, snr_keep = _load_rinex_observations(obs_path, args.max_sats)
    N, S = pr_keep.shape

    # 2) 读取IMU并对齐为 [N,W,6] 和末帧 [N,6]
    imu_df = _load_imu_csv(Path(args.imu)) if args.imu else None
    imu_seq, imu_last = _align_imu_windows(imu_df, times_s, args.imu_window, args.imu_rate)

    # 3) 读取真值并按最邻近对齐
    gt_df = _load_gt(Path(args.gt)) if args.gt else None
    if gt_df is None or gt_df.empty:
        print("⚠ 未提供真值或无法解析，将 ground_truth 置零（训练仅作演示）")
        gt_pos = np.zeros((N, 3), dtype=np.float32)
        gt_vel = np.zeros((N, 3), dtype=np.float32)
    else:
        # 按最近邻（|Δt|<=0.5s）对齐
        gt_t = gt_df['t'].to_numpy().astype(np.float64)
        gt_xyz = gt_df[['x', 'y', 'z']].to_numpy().astype(np.float64)
        gt_v = gt_df[['vx', 'vy', 'vz']].to_numpy().astype(np.float64)
        gt_pos = np.zeros((N, 3), dtype=np.float32)
        gt_vel = np.zeros((N, 3), dtype=np.float32)
        j = 0
        for i, t in enumerate(times_s):
            while j + 1 < len(gt_t) and abs(gt_t[j+1] - t) <= abs(gt_t[j] - t):
                j += 1
            if abs(gt_t[j] - t) <= 0.5:
                gt_pos[i] = gt_xyz[j]
                gt_vel[i] = gt_v[j]
            else:
                # 缺失：用前值/0
                gt_pos[i] = gt_pos[i-1] if i > 0 else 0.0
                gt_vel[i] = gt_vel[i-1] if i > 0 else 0.0

    # 4) 组装 observations: 伪距(S) + IMU末帧(6)
    observations = np.concatenate([pr_keep, imu_last], axis=1).astype(np.float32)

    # 5) 卫星位置（可选，暂置零；若后续需要可扩展基于导航计算）
    sat_positions = np.zeros((N, S, 3), dtype=np.float32)

    # 6) ground_truth: pos(3)+vel(3)+quat(4)
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (N, 1))
    ground_truth = np.concatenate([gt_pos, gt_vel, quat], axis=1).astype(np.float32)

    # 7) 存盘
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path,
                        observations=observations,
                        ground_truth=ground_truth,
                        timestamps=times_s.astype(np.float32),
                        imu_data=imu_seq,
                        pseudoranges=pr_keep,
                        sat_positions=sat_positions,
                        sv=np.array(sv_keep, dtype='S4'),
                        snr=snr_keep,
                        num_samples=np.array([N], dtype=np.int32))
    print(f"✓ 已生成: {out_path}  (N={N}, S={S}, W={args.imu_window})")


if __name__ == '__main__':
    main()

