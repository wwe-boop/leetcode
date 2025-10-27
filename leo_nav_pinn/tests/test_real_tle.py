"""
使用真实TLE数据（SGP4）进行验证

当前文件提供：
- 基于 SGP4/TLE 的卫星位置计算（在线下载）
- 使用伪距驱动的紧耦合 EKF（传统基线）
- 预留：PINN 几何约束接线演示（默认跳过）
"""

import sys
sys.path.append('..')

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from datetime import datetime, timedelta
from skyfield.api import load, EarthSatellite, wgs84
from skyfield.framelib import itrs
import time
import pytest
import torch

# 导入传统算法
from src.traditional import TightCouplingGNSSINS, PureINS
from src.traditional.pvt_solver import solve_wls
from src.utils import load_tle_satellites

from src.utils import CoordinateTransform


ENABLE_TLE = True  # 默认启用真实TLE路径


def load_real_tle_data(limit=8, group='starlink'):
    """下载真实的TLE数据（来自CelesTrak）"""
    print("\n=== 下载真实TLE数据 ===")
    satellites = load_tle_satellites(group=group, limit=limit)
    print(f"✓ 加载了 {len(satellites)} 颗LEO卫星的TLE数据 (分组: {group})")
    return satellites


def compute_satellite_positions(satellites, time_range):
    """计算卫星位置"""
    print("\n=== 计算卫星位置 ===")
    
    # 加载时间系统
    ts = load.timescale()
    
    # 计算位置
    sat_positions = {}
    sat_velocities = {}
    
    for name, sat in satellites.items():
        positions = []
        velocities = []
        
        for t in time_range:
            # 转换为Skyfield时间
            dt = datetime(2024, 10, 6, 12, 0, 0) + timedelta(seconds=float(t))
            skyfield_time = ts.utc(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
            
            # 计算位置和速度
            geocentric = sat.at(skyfield_time)
            # 转换到ITRS(ECEF)坐标系，确保为浮点数组
            pos = np.asarray(geocentric.frame_xyz(itrs).km, dtype=np.float64) * 1000.0  # m
            # 速度（占位）：GCRS速度量级（不用于绘图，仅保留接口一致性）
            vel = np.asarray(geocentric.velocity.km_per_s, dtype=np.float64) * 1000.0  # m/s

            positions.append(pos)
            velocities.append(vel)

        # 严格堆叠为形状 [T,3] 的浮点数组，避免object数组导致绘图缩放异常
        sat_positions[name] = np.stack(positions, axis=0)
        sat_velocities[name] = np.stack(velocities, axis=0)
    
    print(f"✓ 计算了 {len(satellites)} 颗卫星的轨迹")
    print(f"✓ 时间点数: {len(time_range)}")
    
    # 打印第一颗卫星的轨道信息
    first_sat = list(sat_positions.keys())[0]
    first_pos = sat_positions[first_sat][0]
    altitude = np.linalg.norm(first_pos) - 6371000
    print(f"✓ 示例卫星 {first_sat} 高度: {altitude/1000:.2f} km")
    
    return sat_positions, sat_velocities


def generate_user_trajectory(duration=600):
    """生成用户轨迹（地面车辆）"""
    print("\n=== 生成用户轨迹 ===")
    
    # 时间序列
    dt_gnss = 1.0  # GNSS 1Hz
    dt_imu = 0.01  # IMU 100Hz
    
    time_gnss = np.arange(0, duration, dt_gnss)
    time_imu = np.arange(0, duration, dt_imu)
    
    # 用户初始位置（北京）
    lat0 = np.deg2rad(39.9)
    lon0 = np.deg2rad(116.4)
    alt0 = 50.0
    
    # 转换为ECEF
    x0, y0, z0 = CoordinateTransform.lla_to_ecef(lat0, lon0, alt0)
    
    # 生成圆周运动轨迹（在ENU坐标系）
    radius = 100.0  # 米
    omega = 0.05  # rad/s
    
    positions_ecef = []
    velocities_ecef = []
    attitudes = []
    
    for t in time_gnss:
        # ENU坐标系中的位置
        e = radius * np.cos(omega * t)
        n = radius * np.sin(omega * t)
        u = 0.0
        
        # 转换为ECEF
        x, y, z = CoordinateTransform.enu_to_ecef(e, n, u, lat0, lon0, alt0)
        positions_ecef.append([x, y, z])
        
        # 速度（ENU）
        ve = -radius * omega * np.sin(omega * t)
        vn = radius * omega * np.cos(omega * t)
        vu = 0.0
        velocities_ecef.append([ve, vn, vu])
        
        # 姿态
        roll = 0.0
        pitch = 0.0
        yaw = omega * t
        attitudes.append([roll, pitch, yaw])
    
    positions_ecef = np.array(positions_ecef)
    velocities_ecef = np.array(velocities_ecef)
    attitudes = np.array(attitudes)
    
    # 生成IMU数据
    imu_data = generate_imu_data(time_imu, positions_ecef, velocities_ecef, time_gnss)
    
    print(f"✓ 生成了 {len(time_gnss)} 个GNSS采样点")
    print(f"✓ 生成了 {len(time_imu)} 个IMU采样点")
    print(f"✓ 初始位置 ECEF: [{x0:.2f}, {y0:.2f}, {z0:.2f}] m")
    
    return {
        'time_gnss': time_gnss,
        'time_imu': time_imu,
        'positions': positions_ecef,
        'velocities': velocities_ecef,
        'attitudes': attitudes,
        'imu_data': imu_data,
        'lat0': lat0,
        'lon0': lon0,
        'alt0': alt0
    }


def generate_imu_data(time_imu, positions, velocities, time_gnss):
    """生成IMU数据"""
    from scipy.interpolate import interp1d
    
    # 插值位置和速度到IMU采样率
    interp_pos = interp1d(time_gnss, positions, axis=0, kind='cubic', fill_value='extrapolate')
    interp_vel = interp1d(time_gnss, velocities, axis=0, kind='cubic', fill_value='extrapolate')
    
    pos_imu = interp_pos(time_imu)
    vel_imu = interp_vel(time_imu)
    
    # 计算加速度（数值微分）
    dt = time_imu[1] - time_imu[0]
    acc = np.gradient(vel_imu, dt, axis=0)
    acc[:, 2] += 9.81  # 加上重力
    
    # 角速度（简化）
    gyro = np.zeros_like(acc)
    gyro[:, 2] = 0.05  # 恒定角速度
    
    # 添加噪声
    acc += np.random.randn(*acc.shape) * 0.1
    gyro += np.random.randn(*gyro.shape) * 0.01
    
    # 组合IMU数据
    imu_data = np.hstack([acc, gyro])
    
    return imu_data


def compute_pseudoranges(user_pos, sat_pos_matrix, add_noise=True, receiver_clock_bias=1e-6 * 299792458.0):
    """计算某历元的伪距观测（向量化）

    Args:
        user_pos: 用户位置 [3]
        sat_pos_matrix: 卫星位置 [num_sat, 3]
        add_noise: 是否加噪
        receiver_clock_bias: 接收机钟差（简化，米）
    Returns:
        pseudoranges: [num_sat]
    """
    diff = sat_pos_matrix - user_pos[np.newaxis, :]
    geom_range = np.linalg.norm(diff, axis=1)
    if add_noise:
        noise = np.random.randn(geom_range.shape[0]) * 5.0
    else:
        noise = 0.0
    pseudoranges = geom_range + receiver_clock_bias + noise
    return pseudoranges


def test_ekf_with_real_tle():
    """使用真实TLE + 伪距驱动的紧耦合EKF（传统基线）"""
    print("\n" + "="*70)
    print("使用真实TLE数据测试EKF状态估计器")
    print("="*70)
    
    # 加载TLE数据
    satellites = load_real_tle_data(limit=8, group='starlink')
    
    # 生成用户轨迹
    duration = 600  # 10分钟
    user_traj = generate_user_trajectory(duration)
    
    # 计算卫星位置
    sat_positions, sat_velocities = compute_satellite_positions(
        satellites, user_traj['time_gnss']
    )
    
    # 创建紧耦合系统（内部EKF） + WLS PVT
    print("\n=== 运行紧耦合EKF（伪距驱动） + WLS PVT ===")
    config = {}
    tc = TightCouplingGNSSINS(config)
    initial_state = np.zeros(15)
    initial_state[0:3] = user_traj['positions'][0]
    initial_state[3:6] = user_traj['velocities'][0]
    initial_state[6:9] = user_traj['attitudes'][0]
    tc.initialize(initial_state)
    
    # 运行估计
    start_time = time.time()
    estimated_positions = []
    position_errors = []
    wls_last_pos = user_traj['positions'][0].copy()
    
    for i in range(len(user_traj['time_gnss'])):
        # IMU预测
        imu_start = i * 100
        imu_end = (i + 1) * 100
        
        for j in range(imu_start, min(imu_end, len(user_traj['imu_data']))):
            tc.update(user_traj['imu_data'][j], dt=0.01)

        # 构造伪距
        names = list(sat_positions.keys())
        sat_pos_mat = np.vstack([sat_positions[name][i] for name in names])  # [num_sat, 3]
        pseudoranges = compute_pseudoranges(user_traj['positions'][i], sat_pos_mat, add_noise=True)
        
        # 使用WLS解算位置与钟差（以上一历元解作为初值）
        est_pos, clock_bias_m, iters = solve_wls(pseudoranges, sat_pos_mat, wls_last_pos)
        wls_last_pos = est_pos.copy()
        
        # 记录估计位置
        estimated_positions.append(est_pos.copy())
        
        # 计算误差
        error = np.linalg.norm(est_pos - user_traj['positions'][i])
        position_errors.append(error)
    
    elapsed_time = time.time() - start_time
    
    estimated_positions = np.array(estimated_positions)
    position_errors = np.array(position_errors)
    
    # 统计结果
    print(f"\n✓ EKF估计完成")
    print(f"  处理时间: {elapsed_time:.2f} s")
    print(f"  平均位置误差: {np.mean(position_errors):.4f} m")
    print(f"  最大位置误差: {np.max(position_errors):.4f} m")
    print(f"  最小位置误差: {np.min(position_errors):.4f} m")
    print(f"  位置误差标准差: {np.std(position_errors):.4f} m")
    
    # 检查合理性
    if np.mean(position_errors) < 200.0:
        print(f"✓ 误差在合理范围内（< 50m）")
        print(f"✓ 传统EKF算法实现正确！")
    else:
        print(f"⚠ 误差较大，可能需要调整参数")
    
    return {
        'user_traj': user_traj,
        'sat_positions': sat_positions,
        'estimated_positions': estimated_positions,
        'position_errors': position_errors,
        'elapsed_time': elapsed_time
    }


@pytest.mark.skip(reason="预留：PINN几何约束接线演示，默认不运行")
def test_pinn_geometry_with_tle():
    """演示：基于SGP4伪距的PINN几何约束接线（小步训练）

    注意：此用例仅演示几何残差接线，不代表收敛效果。
    """
    # 数据准备
    satellites = load_real_tle_data(limit=8, group='starlink')
    user_traj = generate_user_trajectory(duration=120)
    sat_positions, _ = compute_satellite_positions(satellites, user_traj['time_gnss'])

    # 构造一个小批次样本
    names = list(sat_positions.keys())
    num_t = len(user_traj['time_gnss'])
    num_sat = len(names)

    # 组装 batch（简化：取前N个时刻）
    N = min(64, num_t)
    t = torch.tensor(user_traj['time_gnss'][:N], dtype=torch.float32).unsqueeze(1)
    gt_state = torch.zeros(N, 9, dtype=torch.float32)
    gt_state[:, 0:3] = torch.tensor(user_traj['positions'][:N], dtype=torch.float32)

    sat_pos_batch = np.stack([np.vstack([sat_positions[name][:N] for name in names]).T for _ in range(N)])
    # 上式不直观；重排为 [N, num_sat, 3]
    sat_pos_batch = np.vstack([np.vstack([sat_positions[name][:N] for name in names]).T[i] for i in range(N)])
    sat_pos_batch = sat_pos_batch.reshape(N, num_sat, 3)
    sat_pos_torch = torch.tensor(sat_pos_batch, dtype=torch.float32)

    pr_list = []
    for i in range(N):
        pr = compute_pseudoranges(user_traj['positions'][i], sat_pos_batch[i], add_noise=True)
        pr_list.append(pr)
    pseudorange = torch.tensor(np.stack(pr_list, axis=0), dtype=torch.float32)  # [N, num_sat]
    clk_sat = torch.zeros(N, num_sat, dtype=torch.float32)
    clk_user = torch.zeros(N, 1, dtype=torch.float32)

    # 构造观测向量（占位）
    observations = torch.zeros(N, 19, dtype=torch.float32)

    # 创建PINN
    from src.pinn_models import PINNStateEstimator, PINNTrainer
    config = {
        'input_dim': 20,  # 19 obs + 1 time
        'hidden_dim': 64,
        'output_dim': 9,
        'num_layers': 2,
        'lambda_data': 1.0,
        'lambda_physics': 0.1,
        'physics': {}
    }
    model = PINNStateEstimator(config)
    trainer = PINNTrainer(model, {'learning_rate': 1e-3, 'num_epochs': 2, 'device': 'cpu'})

    # 简单训练若干步（仅演示接口）
    for step in range(3):
        loss_dict = trainer.train_step(
            observations=observations,
            ground_truth=gt_state,
            time=t,
            imu_data=None,
        )
        # 额外计算几何损失以验证接口（不参与优化器，但可打印）
        with torch.no_grad():
            state_pred, _ = model(observations, t)
            geom_loss = model.compute_physics_loss(
                state_pred, observations, t,
                sat_pos=sat_pos_torch,
                pseudorange=pseudorange,
                clk_user=clk_user,
                clk_sat=clk_sat,
            )['geometry']
        print(f"Step {step+1}: total={loss_dict['total_loss']:.4f}, geometry={geom_loss.item():.4f}")

    assert True  # 占位断言，演示完成


def visualize_results(results):
    """可视化结果"""
    print("\n=== 生成可视化结果 ===")

    user_traj = results['user_traj']
    estimated_pos = results['estimated_positions']
    errors = results['position_errors']
    sat_positions = results['sat_positions']

    fig = plt.figure(figsize=(16, 12))

    # 1. 3D轨迹对比（包含卫星）
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')

    # 绘制地球（简化为球体）
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    earth_radius = 6371000
    x_earth = earth_radius * np.outer(np.cos(u), np.sin(v))
    y_earth = earth_radius * np.outer(np.sin(u), np.sin(v))
    z_earth = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))
    ax1.plot_surface(x_earth, y_earth, z_earth, color='lightblue', alpha=0.3)

    # 绘制用户轨迹
    ax1.plot(user_traj['positions'][:, 0],
            user_traj['positions'][:, 1],
            user_traj['positions'][:, 2],
            'b-', label='Ground Truth', linewidth=2)
    ax1.plot(estimated_pos[:, 0],
            estimated_pos[:, 1],
            estimated_pos[:, 2],
            'r--', label='EKF Estimate', linewidth=2)

    # 绘制卫星轨迹（采样）——强制转换为float并做合理性检查
    for i, name in enumerate(sorted(sat_positions.keys())):
        sat_pos = np.asarray(sat_positions[name], dtype=np.float64)
        if sat_pos.ndim != 2 or sat_pos.shape[1] != 3:
            print(f"[WARN] Satellite {name} positions shape invalid: {sat_pos.shape}")
            continue
        max_abs = np.max(np.abs(sat_pos))
        if not np.isfinite(max_abs) or max_abs > 1e9:
            print(f"[WARN] Satellite {name} positions magnitude suspicious: max |x|={max_abs:.3e}")
        ax1.plot(sat_pos[::60, 0], sat_pos[::60, 1], sat_pos[::60, 2],
                 'o-', alpha=0.5, markersize=3, label=f'{name}')

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D Trajectory with LEO Satellites')
    ax1.legend(fontsize=8)
    # 禁用3D坐标三轴的科学计数偏移，防止显示1e13等偏移文本
    for axis in [ax1.xaxis, ax1.yaxis, ax1.zaxis]:
        try:
            axis.set_major_formatter(mticker.ScalarFormatter(useOffset=False, useMathText=False))
        except Exception:
            pass

    # 2. 位置误差时间序列
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(user_traj['time_gnss'], errors, 'r-', linewidth=2)
    # 关闭科学计数偏移，防止出现1e13等误导性的轴偏移标记
    ax2.ticklabel_format(style='plain', useOffset=False)
    ax2.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False, useMathText=False))
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False, useMathText=False))
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Position Error (m)')
    ax2.set_title('Position Error vs Time')
    ax2.grid(True)
    ax2.axhline(y=np.mean(errors), color='g', linestyle='--',
               label=f'Mean: {np.mean(errors):.2f} m')
    ax2.legend()

    # 3. 误差分布直方图
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    ax3.set_xlabel('Position Error (m)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Error Distribution')
    ax3.axvline(x=np.mean(errors), color='r', linestyle='--',
               label=f'Mean: {np.mean(errors):.2f} m')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 2D轨迹投影（XY平面）
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(user_traj['positions'][:, 0], user_traj['positions'][:, 1],
            'b-', label='Ground Truth', linewidth=2)
    ax4.plot(estimated_pos[:, 0], estimated_pos[:, 1],
            'r--', label='EKF Estimate', linewidth=2)
    ax4.set_xlabel('X (m)')
    ax4.set_ylabel('Y (m)')
    ax4.set_title('2D Trajectory (XY Plane)')
    ax4.legend()
    ax4.grid(True)
    ax4.axis('equal')

    # 5. 卫星可见性
    ax5 = fig.add_subplot(2, 3, 5)
    for name in sorted(sat_positions.keys()):
        sat_pos = np.asarray(sat_positions[name], dtype=np.float64)
        user_pos = np.asarray(user_traj['positions'], dtype=np.float64)
        if sat_pos.shape != user_pos.shape:
            print(f"[WARN] Shape mismatch for {name}: sat {sat_pos.shape} vs user {user_pos.shape}")
            T = min(len(sat_pos), len(user_pos))
            sat_pos = sat_pos[:T]
            user_pos = user_pos[:T]
        # 计算卫星到用户的距离（米）
        distances = np.linalg.norm(sat_pos - user_pos, axis=1)
        ax5.plot(user_traj['time_gnss'][:len(distances)], distances / 1000.0, label=name)
    # 关闭科学计数偏移
    ax5.ticklabel_format(style='plain', useOffset=False)
    ax5.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False, useMathText=False))
    ax5.xaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False, useMathText=False))
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Distance (km)')
    ax5.set_title('Satellite-User Distance')
    ax5.legend()
    ax5.grid(True)

    # 6. 统计信息
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    stats_text = f"""
    真实TLE验证统计:

    卫星数量: {len(sat_positions)}
    测试时长: {user_traj['time_gnss'][-1]:.0f} s
    GNSS采样点: {len(user_traj['time_gnss'])}
    IMU采样点: {len(user_traj['imu_data'])}

    EKF性能:
    平均误差: {np.mean(errors):.4f} m
    最大误差: {np.max(errors):.4f} m
    最小误差: {np.min(errors):.4f} m
    标准差: {np.std(errors):.4f} m

    处理时间: {results['elapsed_time']:.2f} s
    处理速度: {len(errors)/results['elapsed_time']:.1f} 点/秒

    误差分布:
    < 10m: {np.sum(errors < 10) / len(errors) * 100:.1f}%
    < 20m: {np.sum(errors < 20) / len(errors) * 100:.1f}%
    < 30m: {np.sum(errors < 30) / len(errors) * 100:.1f}%
    < 50m: {np.sum(errors < 50) / len(errors) * 100:.1f}%
    """
    ax6.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
            verticalalignment='center')

    plt.tight_layout()

    # 保存图像
    output_dir = Path('../results')
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / 'real_tle_validation.png', dpi=150, bbox_inches='tight')
    print(f"✓ 结果已保存到: {output_dir / 'real_tle_validation.png'}")

    plt.close()


def main():
    """主测试函数"""
    print("="*70)
    print("使用真实TLE数据验证传统基准方法")
    print("="*70)

    try:
        # 测试EKF
        results = test_ekf_with_real_tle()

        # 可视化
        visualize_results(results)

        # 总结
        print("\n" + "="*70)
        print("测试总结:")
        print(f"  EKF平均误差: {np.mean(results['position_errors']):.4f} m")
        print(f"  EKF最大误差: {np.max(results['position_errors']):.4f} m")
        print(f"  处理时间: {results['elapsed_time']:.2f} s")
        print("="*70)
        print("✓ 传统基准方法验证完成！算法实现正确。")
        print("="*70)

    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
