"""
PINN完整流程脚本：使用真实Starlink数据
==========================================

这个脚本使用真实的Starlink卫星TLE数据和物理建模的IMU数据进行PINN训练和推理。
包含完整的PINN模型定义、数据加载、训练和可视化功能。

主要功能：
- 加载真实LEO卫星导航数据
- ODE-PINN模型训练
- 轨迹预测和精度评估
- 结果可视化

使用方法：
python real_data_pinn.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from typing import Dict, List, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class ENUCoordinateSystem:
    """ENU坐标系转换器"""

    def __init__(self, ref_ecef):
        """
        初始化ENU坐标系
        Args:
            ref_ecef: 参考点ECEF坐标 [x, y, z] (米)
        """
        self.ref_ecef = np.array(ref_ecef)
        self.ref_lla = self._ecef_to_lla(ref_ecef)
        self.rotation_matrix = self._compute_rotation_matrix()

    def _ecef_to_lla(self, ecef):
        """ECEF转LLA坐标"""
        x, y, z = ecef

        # WGS84参数
        a = 6378137.0
        e2 = 6.69437999014e-3

        p = np.sqrt(x**2 + y**2)
        theta = np.arctan2(z * a, p * (1 - e2))

        lat = np.arctan2(z + e2 * a * np.sin(theta)**3,
                        p - e2 * a * np.cos(theta)**3)
        lon = np.arctan2(y, x)

        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)
        alt = p / np.cos(lat) - N

        return np.array([np.degrees(lat), np.degrees(lon), alt])

    def _compute_rotation_matrix(self):
        """计算ECEF到ENU的旋转矩阵"""
        lat_rad = np.radians(self.ref_lla[0])
        lon_rad = np.radians(self.ref_lla[1])

        cos_lat = np.cos(lat_rad)
        sin_lat = np.sin(lat_rad)
        cos_lon = np.cos(lon_rad)
        sin_lon = np.sin(lon_rad)

        # ECEF到ENU的旋转矩阵
        R = np.array([
            [-sin_lon, cos_lon, 0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
        ])

        return R

    def ecef_to_enu(self, ecef_coords):
        """ECEF坐标转ENU坐标"""
        if ecef_coords.ndim == 1:
            ecef_coords = ecef_coords.reshape(1, -1)

        # 平移到参考点
        delta_ecef = ecef_coords - self.ref_ecef

        # 旋转到ENU
        enu_coords = delta_ecef @ self.rotation_matrix.T

        return enu_coords

    def enu_to_ecef(self, enu_coords):
        """ENU坐标转ECEF坐标"""
        if enu_coords.ndim == 1:
            enu_coords = enu_coords.reshape(1, -1)

        # 旋转到ECEF
        delta_ecef = enu_coords @ self.rotation_matrix

        # 平移到全球坐标
        ecef_coords = delta_ecef + self.ref_ecef

        return ecef_coords


class ResidualAccelNet(nn.Module):
    """残差加速度神经网络"""

    def __init__(self, hidden_dim: int = 64, input_dim: int = 15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
            nn.Tanh(),  # 限制输出范围
        )
        # 输出缩放：固定较小幅度，避免训练初期发散
        self.register_buffer('scale', torch.tensor(0.05))

    def forward(self, x):
        return self.net(x) * self.scale


class ODEPINNModel(nn.Module):
    """ODE-PINN模型"""

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config

        # Fourier时间特征
        self.fourier_k = config.get('fourier_k', 4)

        # 上下文维度：Fourier(2k) + mean_u(3) + dop_w(1) + diag_HtH(3) = 2k+7
        ctx_dim = 2 * self.fourier_k + 7

        # 残差加速度网络
        self.acc_net = ResidualAccelNet(
            hidden_dim=config.get('hidden_dim', 64),
            input_dim=ctx_dim
        )

        # 损失参数（注意：几何量纲较大，建议做尺度归一）
        self.huber_delta = config.get('geometry_delta', 50.0)
        # 将几何残差做量纲缩放，避免Huber进入大残差线性区导致梯度不稳
        self.geometry_scale = config.get('geometry_scale', 1e6)

    def _fourier_time(self, t_norm):
        """计算Fourier时间特征"""
        if self.fourier_k <= 0:
            return t_norm

        # 创建频率
        freqs = torch.arange(1, self.fourier_k + 1,
                           device=t_norm.device, dtype=t_norm.dtype)

        # 计算Fourier特征
        phi = 2 * np.pi * t_norm * freqs
        return torch.cat([torch.sin(phi), torch.cos(phi)], dim=-1)

    def integrate_window(self, times, imu_acc, x0, v0, b0, bd0,
                        sat_w=None, time_weights=None):
        """窗口积分"""
        T = times.shape[0]
        dt = torch.clamp(times[1:] - times[:-1], min=1e-6)

        r = [x0]
        v = [v0]
        b = [b0]

        # 归一化时间
        t_norm = (times - times[0]) / (times[-1] - times[0] + 1e-6)
        t_norm = t_norm.unsqueeze(-1)

        for i in range(1, T):
            # 构建上下文
            if sat_w is not None:
                sat_i = sat_w[i-1]  # [S, 3]
                diff = sat_i - r[-1].unsqueeze(0)  # [S, 3]
                rng = torch.norm(diff, dim=-1, keepdim=True).clamp_min(1e-6)
                u = diff / rng  # [S, 3] 单位视线向量
                u_mean = u.mean(dim=0)  # [3]

                # H^T H的对角元素
                HtH = u.t() @ u
                diag_feat = torch.diag(HtH) / u.shape[0]
            else:
                u_mean = torch.zeros(3, device=times.device)
                diag_feat = torch.zeros(3, device=times.device)

            # DOP权重
            dop_w = time_weights[i-1:i] if time_weights is not None else torch.ones(1, device=times.device)

            # Fourier时间特征
            ft = self._fourier_time(t_norm[i-1:i])  # [1, 2k]

            # 拼接上下文
            ctx = torch.cat([ft.squeeze(0), u_mean, dop_w, diag_feat]).unsqueeze(0)

            # 预测残差加速度
            a_res = self.acc_net(ctx).squeeze(0)  # [3]

            # 动力学积分（只使用IMU加速度的前3维）
            a_meas = imu_acc[i-1, :3]  # 只取前3维加速度
            g_local = torch.tensor([0, 0, 9.81], device=times.device)
            a_total = a_meas - g_local + a_res
            # 数值保护，避免局部发散
            a_total = torch.clamp(a_total, min=-2.0, max=2.0)

            # 数值积分
            dt_i = dt[i-1]
            v_new = v[-1] + dt_i * a_total
            v_new = torch.clamp(v_new, min=-500.0, max=500.0)
            r_new = r[-1] + dt_i * v_new
            r_new = torch.clamp(r_new, min=-5e4, max=5e4)
            b_new = b[-1] + dt_i * bd0

            r.append(r_new)
            v.append(v_new)
            b.append(b_new)

        return torch.stack(r), torch.stack(v), torch.stack(b).squeeze(-1)

    def pseudorange_loss(self, r_user, b, sat_pos, pseudorange, time_weights=None):
        """伪距损失函数"""
        # 计算几何距离
        diff = sat_pos - r_user.unsqueeze(1)  # [T, S, 3]
        geom = torch.norm(diff, dim=-1)  # [T, S]

        # 预测伪距
        rho_pred = geom + b.unsqueeze(-1)  # [T, S]

        # 残差
        residual = (rho_pred - pseudorange) / self.geometry_scale

        # Huber损失
        abs_res = torch.abs(residual)
        huber_elems = torch.where(
            abs_res <= self.huber_delta,
            0.5 * residual**2 / self.huber_delta,
            abs_res - 0.5 * self.huber_delta
        )
        # 掩码无效观测（NaN/Inf）
        mask = torch.isfinite(pseudorange) & torch.isfinite(rho_pred)
        huber_elems = torch.where(mask, huber_elems, torch.zeros_like(huber_elems))
        # 加权平均
        if time_weights is not None:
            w_t = time_weights.unsqueeze(-1).clamp_min(1e-6)
            w = torch.where(mask, w_t.expand_as(huber_elems), torch.zeros_like(huber_elems))
            denom = w.sum().clamp_min(1e-6)
            return (w * huber_elems).sum() / denom
        return huber_elems.mean()


class ODEPINNTrainer:
    """PINN训练器"""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = config.get('device', 'cpu')
        self.model.to(self.device)

        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.get('learning_rate', 1e-3),
            weight_decay=1e-5
        )
        # 学习率调度：监控epoch损失上升时自适应降LR
        self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=1, threshold=1e-3
        )

        # 训练参数
        self.window_size = config.get('window_size', 16)
        self.inner_steps = config.get('inner_steps', 1)
        self.inner_lr = config.get('inner_lr', 5e-3)
        self.continuity_weight = float(config.get('continuity_weight', 0.5))
        self.use_pdop_weights = bool(config.get('use_pdop_weights', True))

    @staticmethod
    def _ecef_to_enu_rotation(ref_ecef: np.ndarray) -> np.ndarray:
        """生成 ECEF->ENU 的旋转矩阵（与 ENUCoordinateSystem 保持一致）。"""
        # 使用 ENUCoordinateSystem 确保与可视化/评估一致
        enu = ENUCoordinateSystem(ref_ecef)
        return enu.rotation_matrix

    def _pdop_weights(self, sat_w: torch.Tensor) -> torch.Tensor:
        """计算每个时刻的 1/PDOP 作为权重。输入/计算均在 ENU 下。"""
        T, S, _ = sat_w.shape
        w = []
        sat_np = sat_w.detach().cpu().numpy()
        for t in range(T):
            s = sat_np[t]  # [S,3]
            rng = np.linalg.norm(s, axis=1) + 1e-9
            u = -s / rng[:, None]  # 从用户(近似原点)指向卫星
            H = np.hstack([u, np.ones((S, 1))])  # [S,4]
            try:
                Q = np.linalg.inv(H.T @ H)
                pdop = float(np.sqrt(np.trace(Q[0:3, 0:3])))
            except np.linalg.LinAlgError:
                pdop = 100.0
            w.append(1.0 / max(pdop, 1e-3))
        w = torch.tensor(w, dtype=torch.float32, device=self.device)
        # 归一化到 [0.5, 1.5] 避免过度放大
        w = w / (w.mean() + 1e-6)
        return w.clamp(0.5, 1.5)

    @staticmethod
    def _wls_position(pr: np.ndarray, sat_pos: np.ndarray, max_iter: int = 10) -> Tuple[np.ndarray, float]:
        """简单 WLS 解算 (x, y, z, b)。输入/输出与 sat_pos 保持同一坐标系。"""
        x = sat_pos.mean(axis=0)
        b = 0.0
        S = sat_pos.shape[0]
        for _ in range(max_iter):
            rng = np.linalg.norm(sat_pos - x[None, :], axis=1) + 1e-9
            r = (rng + b) - pr
            H = np.zeros((S, 4))
            H[:, 0:3] = (x[None, :] - sat_pos) / rng[:, None]
            H[:, 3] = 1.0
            try:
                dx, *_ = np.linalg.lstsq(H, -r, rcond=None)
            except np.linalg.LinAlgError:
                break
            x = x + dx[0:3]
            b = b + dx[3]
            if np.linalg.norm(dx) < 1e-4:
                break
        return x, float(b)

    def train_on_trajectory(self, trajectory, epochs=300):
        """在单条轨迹上训练"""
        print(f"开始训练，共 {epochs} 轮次")

        # 数据准备
        times = torch.tensor(trajectory['time_gnss'], dtype=torch.float32, device=self.device)
        positions_ecef = torch.tensor(trajectory['positions'], dtype=torch.float32, device=self.device)
        imu_ecef_full = torch.tensor(trajectory['imu_data'], dtype=torch.float32, device=self.device)
        observations = torch.tensor(trajectory['observations'], dtype=torch.float32, device=self.device)
        sat_ecef = torch.tensor(trajectory['sat_positions_seq'], dtype=torch.float32, device=self.device)

        # 坐标系：以首个真值位置为 ENU 参考
        ref_ecef = positions_ecef[0].detach().cpu().numpy()
        R_e2n = torch.tensor(self._ecef_to_enu_rotation(ref_ecef), dtype=torch.float32, device=self.device)  # ECEF->ENU

        # 观测与卫星位置转换到 ENU
        sat_np = sat_ecef.detach().cpu().numpy()
        sat_enu_np = ENUCoordinateSystem(ref_ecef).ecef_to_enu(sat_np)
        sat_positions = torch.tensor(sat_enu_np, dtype=torch.float32, device=self.device)

        # IMU：假设给的是 ECEF 加速度（若为机体坐标，需要姿态旋转，这里近似处理）
        imu_acc_ecef = imu_ecef_full[:, :3]
        imu_acc_enu = torch.matmul(imu_acc_ecef, R_e2n.T)
        imu_data = torch.cat([imu_acc_enu, imu_ecef_full[:, 3:]], dim=-1)

        T = len(times)
        history = []

        for epoch in range(epochs):
            epoch_losses = []
            prev_end_r_epoch = None
            prev_end_v_epoch = None

            # 滑动窗口训练
            for start in range(0, T - self.window_size + 1, self.window_size // 2):
                end = start + self.window_size

                # 窗口数据
                t_w = times[start:end]
                imu_w = imu_data[start:end]
                obs_w = observations[start:end]
                sat_w = sat_positions[start:end]

                # 初值：用 WLS 在 ENU 中估计 (x0, b0)，v0=0，bd0=0
                pr0 = obs_w[0].detach().cpu().numpy()
                sat0 = sat_w[0].detach().cpu().numpy()
                try:
                    x0_np, b0_np = self._wls_position(pr0, sat0)
                except Exception:
                    x0_np, b0_np = (np.zeros(3, dtype=np.float32), 0.0)
                x0 = torch.tensor(x0_np, dtype=torch.float32, device=self.device, requires_grad=True)
                v0 = torch.zeros(3, dtype=torch.float32, device=self.device, requires_grad=True)
                b0 = torch.tensor([b0_np], dtype=torch.float32, device=self.device, requires_grad=True)
                bd0 = torch.tensor([0.0], dtype=torch.float32, device=self.device, requires_grad=True)

                x0.requires_grad_(True)
                v0.requires_grad_(True)
                b0.requires_grad_(True)
                bd0.requires_grad_(True)

                # 内循环优化初值
                for _ in range(self.inner_steps):
                    weights = self._pdop_weights(sat_w) if self.use_pdop_weights else None
                    r_pred, v_pred, b_pred = self.model.integrate_window(
                        t_w, imu_w, x0, v0, b0, bd0, sat_w, weights
                    )
                    loss_inner = self.model.pseudorange_loss(r_pred, b_pred, sat_w, obs_w, weights)

                    grads = torch.autograd.grad(loss_inner, [x0, v0, b0, bd0],
                                              create_graph=True, retain_graph=True)

                    with torch.no_grad():
                        x0 -= self.inner_lr * grads[0]
                        v0 -= self.inner_lr * grads[1]
                        b0 -= self.inner_lr * grads[2]
                        bd0 -= self.inner_lr * grads[3]

                    x0.requires_grad_(True)
                    v0.requires_grad_(True)
                    b0.requires_grad_(True)
                    bd0.requires_grad_(True)

                # 外循环更新网络
                self.optimizer.zero_grad()
                weights = self._pdop_weights(sat_w) if self.use_pdop_weights else None
                r_pred, v_pred, b_pred = self.model.integrate_window(
                    t_w, imu_w, x0, v0, b0, bd0, sat_w, weights
                )
                loss_data = self.model.pseudorange_loss(r_pred, b_pred, sat_w, obs_w, weights)
                # 跨窗连续性：弱约束起点与上个窗终点一致（同一 epoch 内）
                loss_cont = 0.0
                if prev_end_r_epoch is not None:
                    loss_cont = F.mse_loss(r_pred[0], prev_end_r_epoch.detach()) + 0.1 * F.mse_loss(v_pred[0], prev_end_v_epoch.detach())
                loss = loss_data + self.continuity_weight * loss_cont

                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    epoch_losses.append(loss.item())
                    prev_end_r_epoch = r_pred[-1].detach()
                    prev_end_v_epoch = v_pred[-1].detach()

            if epoch_losses:
                avg_loss = float(np.mean(epoch_losses))
                med_loss = float(np.median(epoch_losses))
                history.append(avg_loss)
                # 调度器步进（用中位数更鲁棒）
                self.lr_scheduler.step(med_loss)
                print(f"Epoch {epoch+1}/{epochs}, Loss(avg): {avg_loss:.6f}, Loss(med): {med_loss:.6f}, lr: {self.optimizer.param_groups[0]['lr']:.2e}")

        return history

    @torch.no_grad()
    def predict_trajectory(self, trajectory):
        """预测轨迹"""
        self.model.eval()

        times = torch.tensor(trajectory['time_gnss'], dtype=torch.float32, device=self.device)
        imu_ecef_full = torch.tensor(trajectory['imu_data'], dtype=torch.float32, device=self.device)
        observations = torch.tensor(trajectory['observations'], dtype=torch.float32, device=self.device)
        sat_ecef = torch.tensor(trajectory['sat_positions_seq'], dtype=torch.float32, device=self.device)
        # 坐标系
        ref_ecef = torch.tensor(trajectory['positions'][0], dtype=torch.float32, device=self.device)
        R_e2n = torch.tensor(self._ecef_to_enu_rotation(ref_ecef.detach().cpu().numpy()), dtype=torch.float32, device=self.device)
        sat_np = sat_ecef.detach().cpu().numpy()
        sat_enu_np = ENUCoordinateSystem(ref_ecef.detach().cpu().numpy()).ecef_to_enu(sat_np)
        sat_positions = torch.tensor(sat_enu_np, dtype=torch.float32, device=self.device)
        imu_acc_enu = torch.matmul(imu_ecef_full[:, :3], R_e2n.T)
        imu_data = torch.cat([imu_acc_enu, imu_ecef_full[:, 3:]], dim=-1)

        T = len(times)
        W = self.window_size

        # 多射平均
        pred_sum = torch.zeros((T, 3), device=self.device)
        pred_count = torch.zeros(T, device=self.device)

        for start in range(0, T - W + 1, W // 2):
            end = start + W

            t_w = times[start:end]
            imu_w = imu_data[start:end]
            obs_w = observations[start:end]
            sat_w = sat_positions[start:end]

            # 初值：WLS（在 ENU 中）
            pr0 = obs_w[0].detach().cpu().numpy()
            sat0 = sat_w[0].detach().cpu().numpy()
            try:
                x0_np, b0_np = self._wls_position(pr0, sat0)
            except Exception:
                x0_np, b0_np = (np.zeros(3, dtype=np.float32), 0.0)
            x0 = torch.tensor(x0_np, dtype=torch.float32, device=self.device)
            v0 = torch.zeros(3, dtype=torch.float32, device=self.device)
            b0 = torch.tensor([b0_np], dtype=torch.float32, device=self.device)
            bd0 = torch.tensor([0.0], dtype=torch.float32, device=self.device)

            weights = self._pdop_weights(sat_w)
            r_pred, _, _ = self.model.integrate_window(
                t_w, imu_w, x0, v0, b0, bd0, sat_w, weights
            )

            pred_sum[start:end] += r_pred
            pred_count[start:end] += 1

        # 平均
        pred_count = torch.clamp(pred_count, min=1)
        pred_positions_enu = pred_sum / pred_count.unsqueeze(-1)
        # ENU -> ECEF 输出
        enu = ENUCoordinateSystem(ref_ecef.detach().cpu().numpy())
        pred_ecef = enu.enu_to_ecef(pred_positions_enu.detach().cpu().numpy())
        return pred_ecef


class RealDataPINNPipeline:
    """真实数据PINN流程"""

    def __init__(self, data_file):
        self.data_file = Path(data_file)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path('output/real_data_pinn')
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print(f"🚀 真实数据PINN流程启动")
        print(f"📱 设备: {self.device}")
        print(f"📁 数据文件: {data_file}")
        print(f"📊 输出目录: {self.output_dir}")

    def load_real_data(self):
        """加载真实数据"""
        print(f"\n📂 加载真实数据...")

        with open(self.data_file, 'r') as f:
            data = json.load(f)

        metadata = data['metadata']
        print(f"  ✅ 数据系统: {metadata['system']}")
        print(f"  ⏰ 生成时间: {metadata['generation_time']}")
        print(f"  📊 数据点数: {metadata['num_epochs']}")
        print(f"  ⏱️ 持续时间: {metadata['duration_minutes']} 分钟")

        # 转换数据格式
        trajectory = self._convert_data_format(data)

        print(f"  ✅ 数据加载完成")
        print(f"    - 时间点数: {len(trajectory['time_gnss'])}")
        print(f"    - IMU数据: {trajectory['imu_data'].shape}")
        print(f"    - 观测数据: {trajectory['observations'].shape}")

        return trajectory

    def _convert_data_format(self, data):
        """转换数据格式为PINN所需格式"""
        # 提取轨迹信息
        trajectory = data['trajectory']
        lla_coords = np.array(trajectory['lla_coordinates'])

        # IMU数据在顶层
        imu_data_dict = data['imu_data']
        imu_accel = np.array(imu_data_dict['accelerometer'])
        imu_gyro = np.array(imu_data_dict['gyroscope'])

        # 时间序列
        times_str = data['times']
        times = []
        for t_str in times_str:
            # 处理ISO格式时间字符串
            if t_str.endswith('Z'):
                dt = datetime.fromisoformat(t_str[:-1] + '+00:00')
            else:
                dt = datetime.fromisoformat(t_str)
            times.append(dt.timestamp())

        # 转换为相对时间（秒）
        times = np.array(times)
        times = times - times[0]

        # LLA转ECEF
        positions_ecef = []
        for lla in lla_coords:
            ecef = self._lla_to_ecef(lla)
            positions_ecef.append(ecef)
        positions_ecef = np.array(positions_ecef)

        # 组合IMU数据
        imu_data = np.concatenate([imu_accel, imu_gyro], axis=1)

        # 使用真实的LEO观测数据
        leo_obs = data['leo_observations']
        observations, sat_positions_seq = self._process_leo_observations(leo_obs)

        return {
            'time_gnss': times,
            'positions': positions_ecef,
            'imu_data': imu_data,
            'observations': observations,
            'sat_positions_seq': sat_positions_seq
        }

    def _lla_to_ecef(self, lla):
        """LLA转ECEF坐标"""
        lat, lon, alt = np.radians(lla[0]), np.radians(lla[1]), lla[2]

        # WGS84参数
        a = 6378137.0
        e2 = 6.69437999014e-3

        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)

        x = (N + alt) * np.cos(lat) * np.cos(lon)
        y = (N + alt) * np.cos(lat) * np.sin(lon)
        z = (N * (1 - e2) + alt) * np.sin(lat)

        return np.array([x, y, z])

    def _process_leo_observations(self, leo_obs):
        """处理真实的LEO观测数据"""
        # LEO观测数据在epochs字段中
        epochs_data = leo_obs['epochs']

        # 提取观测数据
        observations_list = []
        sat_positions_list = []

        for epoch_data in epochs_data:
            # 获取伪距观测（在measurements字段中）
            pseudoranges = epoch_data['measurements']['pseudorange']

            # 获取卫星位置
            sat_positions_epoch = []
            for sat_data in epoch_data['satellites']:
                sat_positions_epoch.append(sat_data['position_ecef'])

            observations_list.append(pseudoranges)
            sat_positions_list.append(sat_positions_epoch)

        # 转换为numpy数组
        observations = np.array(observations_list)
        sat_positions_seq = np.array(sat_positions_list)

        return observations, sat_positions_seq

    def _generate_observations(self, positions, times, num_sats):
        """生成模拟观测数据"""
        T = len(positions)

        # 模拟LEO卫星位置
        sat_positions = np.zeros((T, num_sats, 3))
        orbit_radius = 6371e3 + 550e3  # 550km高度

        for sat_idx in range(num_sats):
            phase = sat_idx * 2 * np.pi / num_sats

            for t_idx, t in enumerate(times):
                # 简化轨道模型
                angle = 2 * np.pi * t / (90 * 60) + phase  # 90分钟周期

                x = orbit_radius * np.cos(angle)
                y = orbit_radius * np.sin(angle) * 0.8
                z = orbit_radius * np.sin(angle) * 0.6

                sat_positions[t_idx, sat_idx] = [x, y, z]

        # 生成伪距观测
        observations = np.zeros((T, num_sats))
        clock_bias = 500.0  # 500米钟差

        for t in range(T):
            for s in range(num_sats):
                # 几何距离
                distance = np.linalg.norm(sat_positions[t, s] - positions[t])
                # 添加钟差和噪声
                noise = np.random.normal(0, 3.0)
                observations[t, s] = distance + clock_bias + noise

        return observations, sat_positions

    def train_model(self, trajectory):
        """训练PINN模型"""
        print(f"\n🧠 训练PINN模型...")

        # 模型配置
        model_config = {
            'fourier_k': 4,
            'hidden_dim': 64,
            'geometry_delta': 20.0,
            'geometry_scale': 1e6,
        }

        # 创建模型
        model = ODEPINNModel(model_config)

        # 训练器配置
        trainer_config = {
            'device': str(self.device),
            'learning_rate': 3e-3,
            'window_size': 16,
            'inner_steps': 1,
            'inner_lr': 5e-3,
            'continuity_weight': 0.5,
            'use_pdop_weights': True,
        }

        # 创建训练器
        trainer = ODEPINNTrainer(model, trainer_config)

        # 训练
        start_time = time.time()
        history = trainer.train_on_trajectory(trajectory, epochs=150)
        training_time = time.time() - start_time

        print(f"  ✅ 训练完成")
        print(f"    - 训练时间: {training_time:.1f} 秒")
        print(f"    - 最终损失: {history[-1]:.6f}")

        return model, trainer, history

    def evaluate_model(self, trainer, trajectory):
        """评估模型性能"""
        print(f"\n📊 评估模型性能...")

        # 预测轨迹
        pred_positions = trainer.predict_trajectory(trajectory)
        true_positions = trajectory['positions']

        # 计算误差
        position_errors = np.linalg.norm(pred_positions - true_positions, axis=1)

        # 统计指标
        rmse = np.sqrt(np.mean(position_errors**2))
        mae = np.mean(position_errors)
        max_error = np.max(position_errors)
        p95 = np.percentile(position_errors, 95)

        print(f"  ✅ 评估完成")
        print(f"    - RMSE: {rmse:.2f} 米")
        print(f"    - MAE: {mae:.2f} 米")
        print(f"    - 最大误差: {max_error:.2f} 米")
        print(f"    - 95%分位数: {p95:.2f} 米")

        return {
            'pred_positions': pred_positions,
            'true_positions': true_positions,
            'position_errors': position_errors,
            'rmse': rmse,
            'mae': mae,
            'max_error': max_error,
            'p95': p95
        }

    def visualize_results(self, trajectory, training_history, eval_results):
        """可视化结果"""
        print(f"\n🎨 生成可视化图表...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('真实数据PINN结果', fontsize=16, fontweight='bold')

        # 1. 训练损失
        axes[0, 0].plot(training_history, 'b-', linewidth=2, marker='o', markersize=4)
        axes[0, 0].set_title('训练损失收敛', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('轮次')
        axes[0, 0].set_ylabel('损失值')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_yscale('log')

        # 2. 轨迹对比
        true_pos = eval_results['true_positions']
        pred_pos = eval_results['pred_positions']

        # 转换到ENU
        ref_ecef = true_pos[0]
        enu_sys = ENUCoordinateSystem(ref_ecef)
        true_enu = enu_sys.ecef_to_enu(true_pos)
        pred_enu = enu_sys.ecef_to_enu(pred_pos)

        axes[0, 1].plot(true_enu[:, 0], true_enu[:, 1], 'b-',
                       label='真实轨迹', linewidth=3, alpha=0.8)
        axes[0, 1].plot(pred_enu[:, 0], pred_enu[:, 1], 'r--',
                       label='PINN预测', linewidth=2)
        axes[0, 1].plot(true_enu[0, 0], true_enu[0, 1], 'go', markersize=8, label='起点')
        axes[0, 1].plot(true_enu[-1, 0], true_enu[-1, 1], 'rs', markersize=8, label='终点')

        axes[0, 1].set_title('轨迹对比 (ENU)', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('东向 (米)')
        axes[0, 1].set_ylabel('北向 (米)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axis('equal')

        # 3. 误差时间序列
        times = trajectory['time_gnss']
        errors = eval_results['position_errors']

        axes[1, 0].plot(times, errors, 'g-', linewidth=2)
        axes[1, 0].axhline(eval_results['rmse'], color='red', linestyle='--',
                          label=f"RMSE: {eval_results['rmse']:.2f}m")
        axes[1, 0].axhline(eval_results['p95'], color='orange', linestyle='--',
                          label=f"95%: {eval_results['p95']:.2f}m")

        axes[1, 0].set_title('位置误差时间序列', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('时间 (秒)')
        axes[1, 0].set_ylabel('位置误差 (米)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. 误差分布
        axes[1, 1].hist(errors, bins=20, alpha=0.7, color='lightblue',
                       edgecolor='black', density=True)
        axes[1, 1].axvline(eval_results['rmse'], color='red', linestyle='--', linewidth=2,
                          label=f"RMSE: {eval_results['rmse']:.2f}m")
        axes[1, 1].axvline(eval_results['mae'], color='blue', linestyle='--', linewidth=2,
                          label=f"MAE: {eval_results['mae']:.2f}m")

        axes[1, 1].set_title('误差分布', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('位置误差 (米)')
        axes[1, 1].set_ylabel('概率密度')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图表
        plot_file = self.output_dir / 'real_data_results.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"  ✅ 图表已保存: {plot_file}")

        # 显示图表
        try:
            plt.show()
        except:
            pass

    def run_full_pipeline(self):
        """运行完整流程"""
        print("="*60)
        print("    真实数据PINN流程 - 完整执行")
        print("="*60)

        try:
            # 步骤1: 加载真实数据
            trajectory = self.load_real_data()

            # 步骤2: 训练模型
            model, trainer, history = self.train_model(trajectory)

            # 步骤3: 评估性能
            results = self.evaluate_model(trainer, trajectory)

            # 步骤4: 可视化
            self.visualize_results(trajectory, history, results)

            # 保存结果
            results_file = self.output_dir / 'results_summary.json'
            with open(results_file, 'w') as f:
                json.dump({
                    'rmse': float(results['rmse']),
                    'mae': float(results['mae']),
                    'max_error': float(results['max_error']),
                    'p95': float(results['p95']),
                    'training_loss': history,
                    'data_file': str(self.data_file)
                }, f, indent=2)

            print(f"\n🎉 完整流程执行成功！")
            print(f"📁 结果已保存至: {self.output_dir}")
            print(f"🎯 最终精度: RMSE = {results['rmse']:.2f} 米")
            print("="*60)

            return results

        except Exception as e:
            print(f"\n❌ 流程执行失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """主函数"""
    print("真实数据PINN导航系统")
    print("====================")

    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)

    # 数据文件路径
    data_file = 'data/enhanced_leo_imu_navigation_dataset.json'

    # 检查数据文件是否存在
    if not Path(data_file).exists():
        print(f"❌ 数据文件不存在: {data_file}")
        print("请确保数据文件在正确位置")
        return

    # 创建并运行流程
    pipeline = RealDataPINNPipeline(data_file)
    results = pipeline.run_full_pipeline()

    if results:
        print(f"\n✅ 真实数据PINN测试成功完成！")
        print(f"📊 性能总结:")
        print(f"   - RMSE: {results['rmse']:.2f} 米")
        print(f"   - MAE: {results['mae']:.2f} 米")
        print(f"   - 95%分位数: {results['p95']:.2f} 米")


if __name__ == "__main__":
    main()
