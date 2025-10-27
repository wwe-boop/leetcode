"""
基于可微分时域积分的 PINN（简化版，多射/窗口化）
实现要点：
- 状态：r, v, 接收机钟差（米制）b 及其漂移 bd
- 动力学：r' = v, v' = a_meas - g + a_res(t)，b' = bd，bd' = 0
- 观测：伪距 rho = |r_sat - r| + b
- 学习：用 MLP 学习残差加速度 a_res(t)，以几何伪距残差为主损失
"""

from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from leo_nav_pinn.src.utils.coordinate_systems import ENUCoordinateSystem, CoordinateSystem
from leo_nav_pinn.src.utils.physics_utils import GravityModel, PhysicsConstants


class ResidualAccelNet(nn.Module):
    """残差加速度网络，支持简单的不确定度输出。

    说明：为了低改动快速落地，这里默认采用基于幅值的异方差近似：
    sigma^2 = (alpha * |mu| + beta)^2（逐轴）。
    如需学习型方差，可切换到 predict_var_head=True。
    """

    def __init__(self, hidden_dim: int = 64, input_dim: int = 1, predict_var_head: bool = False):
        super().__init__()
        self.core = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Sequential(
            nn.Linear(hidden_dim, 3),
            nn.Tanh(),  # 限幅到 [-1,1]
        )
        # 可选：单独的方差头
        self.predict_var_head = predict_var_head
        if predict_var_head:
            self.var_head = nn.Linear(hidden_dim, 3)
        # 全局尺度
        # 使用 buffer 而非可训练参数，避免训练中幅值失控
        self.register_buffer('scale', torch.tensor(0.05))  # m/s^2
        # 基于幅值的异方差参数（逐轴共享标量）
        self.uncert_alpha = nn.Parameter(torch.tensor(0.1))  # 默认 0.1
        self.uncert_beta = nn.Parameter(torch.tensor(0.05))  # 默认 0.05

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        # ctx: [..., input_dim]
        h = self.core(ctx)
        mu = self.mean_head(h) * self.scale
        return mu

    def forward_with_var(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (mu, sigma2)。sigma2逐轴非负。
        - predict_var_head=True: 用 softplus(var_head) + eps
        - 否则：sigma^2 = (alpha*|mu| + beta)^2
        """
        h = self.core(ctx)
        mu = self.mean_head(h) * self.scale
        if self.predict_var_head:
            logit = self.var_head(h)
            sigma2 = F.softplus(logit) + 1e-6
        else:
            sigma2 = (self.uncert_alpha.abs() * mu.abs() + self.uncert_beta.abs()) ** 2
        return mu, sigma2


class ODEPINNModel(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config or {}
        # Fourier time features: 2*k dims; context = [Fourier(2k), mean_u(3), dop_w(1), diag(H^T H)_3] = 2k+7
        self.fourier_k = int(self.config.get('fourier_k', 4))
        default_ctx = 2 * self.fourier_k + 7
        self.ctx_dim = int(self.config.get('context_dim', default_ctx))
        self.acc_net = ResidualAccelNet(
            hidden_dim=self.config.get('hidden_dim', 64),
            input_dim=self.ctx_dim,
            predict_var_head=bool(self.config.get('predict_var_head', False))
        )
        # 常数
        self.g_vec = torch.tensor([0.0, 0.0, 9.81], dtype=torch.float32)  # 从 a_meas 中减去该项
        self.huber_delta = float(self.config.get('geometry_delta', 50.0))
        self.geometry_scale = self.config.get('geometry_scale', 1.0)

    def _fourier_time(self, t_norm: torch.Tensor) -> torch.Tensor:
        """Compute Fourier features for normalized time.
        t_norm: [...,1] -> [..., 2*k]
        """
        k = self.fourier_k
        if k <= 0:
            return t_norm
        two_pi = 2.0 * np.pi
        # shape: [..., 1] -> [..., k]
        tn = t_norm
        # create freqs [1..k]
        freqs = torch.arange(1, k + 1, device=tn.device, dtype=tn.dtype).view(*(1 for _ in range(tn.dim()-1)), -1)
        phi = two_pi * tn * freqs  # broadcast
        sinf = torch.sin(phi)
        cosf = torch.cos(phi)
        return torch.cat([sinf, cosf], dim=-1)

    def integrate_window(self,
                         times: torch.Tensor,        # [T]
                         imu_acc: torch.Tensor,       # [T,3] m/s^2
                         x0: torch.Tensor,            # [3] 位置(m)
                         v0: torch.Tensor,            # [3] 速度(m/s)
                         b0: torch.Tensor,            # [1] 伪距偏置(m)
                         bd0: torch.Tensor,           # [1] 偏置漂移(m/s)
                         sat_w: torch.Tensor = None,  # [T,S,3] 可选 ENU 卫星位置
                         time_weights: torch.Tensor = None,  # [T] 可选 dop 权重
                         g_mag: float = 9.81  # 当地重力加速度标量
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """欧拉积分（可微）返回 r[t], v[t], b[t]"""
        T = times.shape[0]
        r = [x0]
        v = [v0]
        b = [b0]

        # 归一化时间到 [0,1]
        t0 = times[0]
        denom = (times[-1] - times[0]).clamp_min(1e-6)
        t_norm = ((times - t0) / denom).unsqueeze(-1)  # [T,1]

        # 逐步积分
        for i in range(1, T):
            dt = (times[i] - times[i-1])
            dt = torch.clamp(dt, min=1e-6)
            # 构造上下文：t_norm, mean_u(3), dop_w
            if sat_w is not None:
                sat_i = sat_w[i-1]  # [S,3]
                diff = sat_i - r[-1].unsqueeze(0)  # [S,3]
                rng = torch.norm(diff, dim=-1, keepdim=True).clamp_min(1e-6)
                u = diff / rng  # [S,3]
                u_mean = u.mean(dim=0)  # [3]
                HtH = (u.t() @ u)  # [3,3]
                diag_feat = torch.diag(HtH) / u.shape[0]
            else:
                u_mean = torch.zeros(3, dtype=torch.float32, device=times.device)
                diag_feat = torch.zeros(3, dtype=torch.float32, device=times.device)
            dop_w = time_weights[i-1:i] if time_weights is not None else torch.ones(1, dtype=torch.float32, device=times.device)
            ft = self._fourier_time(t_norm[i-1:i])  # [1, 2k]
            ctx = torch.cat([ft.squeeze(0), u_mean, dop_w, diag_feat], dim=-1).unsqueeze(0)  # [1, 2k+3+1+3]
            a_res = self.acc_net(ctx)  # [1,3]
            a_meas = imu_acc[i-1:i]  # [1,3]
            g_vec_local = torch.tensor([0.0, 0.0, g_mag], dtype=torch.float32, device=a_meas.device)
            a = a_meas - g_vec_local + a_res  # [1,3]
            # 数值保护：限制加速度/速度/位置幅值，避免个别窗口数值发散
            a = torch.clamp(a, min=-2.0, max=2.0)                   # m/s^2
            v_new = v[-1] + dt * a.squeeze(0)
            v_new = torch.clamp(v_new, min=-500.0, max=500.0)       # m/s
            r_new = r[-1] + dt * v_new
            r_new = torch.clamp(r_new, min=-5e4, max=5e4)           # ENU 位置约束（±50km）
            # 钟差随时间线性漂移
            b_new = b[-1] + dt * bd0
            r.append(r_new)
            v.append(v_new)
            b.append(b_new)

        r = torch.stack(r, dim=0)  # [T,3]
        v = torch.stack(v, dim=0)  # [T,3]
        b = torch.stack(b, dim=0).squeeze(-1)  # [T]
        return r, v, b

    def pseudorange_loss(self,
                         r_user: torch.Tensor,  # [T,3]
                         b: torch.Tensor,       # [T]
                         sat_pos: torch.Tensor, # [T,S,3]
                         pseudorange: torch.Tensor,  # [T,S]
                         times: torch.Tensor = None,  # [T]
                         pseudorange_rate: torch.Tensor = None,  # [T,S] 可选
                         time_weights: torch.Tensor = None,  # [T] 可选，基于DOP的时间权重
                         enu2ecef_R: torch.Tensor = None,   # [3,3] 可选，用于Sagnac
                         ref_ecef: torch.Tensor = None,     # [3]
                         sat_pos_ecef: torch.Tensor = None  # [T,S,3]
                         ) -> torch.Tensor:
        # 预测伪距
        diff = sat_pos - r_user.unsqueeze(1)  # [T,S,3]
        geom = torch.norm(diff, dim=-1)       # [T,S]
        rho_model = geom + b.unsqueeze(-1)    # [T,S]
        # 可选：Sagnac 改正（与数据生成一致时再启用）
        use_sagnac = bool(self.config.get('physics', {}).get('use_sagnac', False))
        if use_sagnac and enu2ecef_R is not None and ref_ecef is not None and sat_pos_ecef is not None:
            # r_user ENU -> ECEF
            r_ecef = torch.matmul(r_user, enu2ecef_R) + ref_ecef  # [T,3]
            x_sat = sat_pos_ecef[..., 0]
            y_sat = sat_pos_ecef[..., 1]
            x_usr = r_ecef[..., 0].unsqueeze(-1).expand_as(x_sat)
            y_usr = r_ecef[..., 1].unsqueeze(-1).expand_as(y_sat)
            omega = torch.tensor(PhysicsConstants.OMEGA_E, dtype=r_user.dtype, device=r_user.device)
            c = torch.tensor(PhysicsConstants.C, dtype=r_user.dtype, device=r_user.device)
            sagnac = (omega / c) * (x_sat * y_usr - y_sat * x_usr)
            rho_model = rho_model + sagnac
        # 鲁棒损失（缩放到稳定量纲）
        res = (rho_model - pseudorange) / self.geometry_scale
        # Huber 元素级
        abs_res = torch.abs(res)
        delta = self.huber_delta
        huber_elems = torch.where(
            abs_res <= delta,
            0.5 * (res ** 2) / delta,
            abs_res - 0.5 * delta
        )  # [T,S]
        # 伪距率（Doppler等效）约束（可选）
        rate_loss = None
        rate_weight = float(self.config.get('physics', {}).get('rate_weight', 0.0))
        if rate_weight > 0.0 and times is not None and pseudorange_rate is not None:
            # 有限差分估计模型伪距率，与测量匹配
            dt = torch.clamp(times[1:] - times[:-1], min=1e-6).unsqueeze(-1)  # [T-1,1]
            rho_model_rate = (rho_model[1:] - rho_model[:-1]) / dt  # [T-1,S]
            rho_rate_meas = pseudorange_rate[1:]  # 对齐
            # 尺度与Huber
            rate_scale = float(self.config.get('physics', {}).get('geometry_rate_scale', 1e4))
            rres = (rho_model_rate - rho_rate_meas) / rate_scale
            r_abs = torch.abs(rres)
            r_delta = max(1.0, self.huber_delta * 0.1)
            r_huber = torch.where(r_abs <= r_delta, 0.5 * (rres ** 2) / r_delta, r_abs - 0.5 * r_delta)  # [T-1,S]
            if time_weights is not None and time_weights.shape[0] == rho_model.shape[0]:
                w = time_weights[1:].unsqueeze(-1).clamp_min(1e-6)
                rate_loss = (w * r_huber).sum() / w.sum() / r_huber.shape[1]
            else:
                rate_loss = r_huber.mean()

        if time_weights is not None:
            # 广播到 [T,S]
            w = time_weights.unsqueeze(-1).clamp_min(1e-6)
            loss = (w * huber_elems).sum() / w.sum() / huber_elems.shape[1]
            if rate_loss is not None and rate_weight > 0.0:
                return loss + rate_weight * rate_loss
            return loss
        base = huber_elems.mean()
        if rate_loss is not None and rate_weight > 0.0:
            return base + rate_weight * rate_loss
        return base


def gnss_wls_position(pseudorange: np.ndarray, sat_pos: np.ndarray,
                      max_iter: int = 10) -> Tuple[np.ndarray, float]:
    """简单的 GNSS WLS 解算 (x, y, z, b)。返回 (pos_m, b_m)
    pseudorange: [S]
    sat_pos: [S,3]
    """
    # 初值：卫星质心附近
    x = np.mean(sat_pos, axis=0)
    b = 0.0
    S = sat_pos.shape[0]
    for _ in range(max_iter):
        range_i = np.linalg.norm(sat_pos - x[None, :], axis=1) + 1e-9
        # 残差 r = (|x-s| + b) - ρ
        r = (range_i + b) - pseudorange
        # 雅可比 H: [S,4]
        H = np.zeros((S, 4))
        H[:, 0:3] = (x[None, :] - sat_pos) / range_i[:, None]
        H[:, 3] = 1.0
        # WLS (单位权)
        # dx = - (H^T H)^{-1} H^T r
        try:
            dx, *_ = np.linalg.lstsq(H, -r, rcond=None)
        except np.linalg.LinAlgError:
            break
        x = x + dx[0:3]
        b = b + dx[3]
        if np.linalg.norm(dx) < 1e-4:
            break
    return x, float(b)


class ODEPINNTrainer:
    def __init__(self, model: ODEPINNModel, config: Dict):
        self.model = model
        self.config = config or {}
        self.device = self.config.get('device', 'cpu')
        self.model.to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.config.get('learning_rate', 1e-3), weight_decay=1e-5)
        self.window = self.config.get('window', 16)
        self.geometry_scale = self.config.get('physics', {}).get('geometry_scale', 1e7)
        self.inner_steps = self.config.get('inner_steps', 3)
        self.inner_lr = self.config.get('inner_lr', 1e-2)
        self.cont_weight = float(self.config.get('continuity_weight', 1.0))
        self.bd_reg_weight = float(self.config.get('bd_reg_weight', 1e-4))
        self.use_pdop_weights = bool(self.config.get('use_pdop_weights', True))

    def _pdop_weights(self, sat_w: torch.Tensor) -> torch.Tensor:
        """根据卫星几何计算每时刻权重（1/PDOP）。sat_w: [T,S,3] (ENU)"""
        T, S, _ = sat_w.shape
        w = []
        sat_np = sat_w.detach().cpu().numpy()
        for t in range(T):
            s = sat_np[t]
            # 线性化 H = [u_x u_y u_z 1], u = (x_user - x_sat)/range, 用用户在原点近似
            ranges = np.linalg.norm(s, axis=1) + 1e-9
            u = -s / ranges[:, None]  # 从用户指向卫星
            H = np.hstack([u, np.ones((S, 1))])
            try:
                Q = np.linalg.inv(H.T @ H)
                pdop = np.sqrt(np.trace(Q[0:3, 0:3]))
            except np.linalg.LinAlgError:
                pdop = 100.0
            w.append(1.0 / max(pdop, 1e-3))
        w = torch.tensor(w, dtype=torch.float32, device=self.device)
        # 归一化到 [0.5, 1.5] 范围避免过激
        w = w / (w.mean() + 1e-6)
        w = w.clamp(0.5, 1.5)
        return w

    def train_on_trajectories(self, trajectories: list, epochs: int = 10) -> Dict:
        history = {'loss': []}
        outer_every = int(self.config.get('outer_ls_every', 3))
        outer_boost = int(self.config.get('outer_ls_steps', 2))
        for ep in range(epochs):
            ep_losses = []
            for traj in trajectories:
                # ENU参考与旋转矩阵
                ref_ecef = traj['positions'][0]  # ECEF(m)
                enu_sys = ENUCoordinateSystem(ref_ecef)
                R = enu_sys.rotation_matrix  # [3,3], ECEF->ENU
                # 当地重力幅值（依纬度/高度）
                ref_lla = CoordinateSystem.ecef_to_lla(ref_ecef)
                lat = float(ref_lla[0])
                alt = float(ref_lla[2])
                g_vec = GravityModel.gravity_enu(lat, alt)  # [0,0,-g]
                g_mag = float(-g_vec[2])

                # 数据装载
                times = torch.tensor(traj['time_gnss'], dtype=torch.float32, device=self.device)  # [T]
                pr_obs = torch.tensor(traj['observations'][:, :10], dtype=torch.float32, device=self.device)  # [T,10]
                # 卫星位置 ECEF->ENU（使用 numpy 再转 torch）
                sat_seq_np = traj.get('sat_positions_seq')  # [T,10,3]
                sat_seq_enu = enu_sys.ecef_to_enu(sat_seq_np)  # numpy
                sat_seq = torch.tensor(sat_seq_enu, dtype=torch.float32, device=self.device)
                sat_seq_ecef = torch.tensor(sat_seq_np, dtype=torch.float32, device=self.device)
                # IMU加速度 ECEF->ENU (纯旋转)
                imu_ecef = traj['imu_data'][:, :3]
                imu_enu = np.matmul(imu_ecef, R.T)
                imu = torch.tensor(imu_enu, dtype=torch.float32, device=self.device)  # [T,3]

                T = times.shape[0]
                if T < self.window:
                    continue
                # 逐窗训练（步长 = window/2）
                step = max(1, self.window // 2)
                inner_steps_curr = self.inner_steps + (outer_boost if (outer_every > 0 and (ep % outer_every == 0)) else 0)
                prev_end_r = None
                prev_end_v = None
                prev_r_seq = None
                prev_v_seq = None
                for start in range(0, T - self.window + 1, step):
                    end = start + self.window
                    t_w = times[start:end]
                    imu_w = imu[start:end]
                    pr_w = pr_obs[start:end]
                    sat_w = sat_seq[start:end]

                    # 初值用 GNSS WLS（在 ENU 中解）
                    x0_np, b0_np = gnss_wls_position(pr_w[0].cpu().numpy(), sat_w[0].cpu().numpy())
                    x0 = torch.tensor(x0_np, dtype=torch.float32, device=self.device, requires_grad=True)
                    v0 = torch.zeros(3, dtype=torch.float32, device=self.device, requires_grad=True)
                    b0 = torch.tensor([b0_np], dtype=torch.float32, device=self.device, requires_grad=True)
                    bd0 = torch.tensor([0.0], dtype=torch.float32, device=self.device, requires_grad=True)

                    # 内循环微调初值（不更新网络参数）
                    # DOP 权重 (先算好)
                    w_t = self._pdop_weights(sat_w) if self.use_pdop_weights else None

                    for _ in range(inner_steps_curr):
                        r_pred_i, v_pred_i, b_pred_i = self.model.integrate_window(t_w, imu_w, x0, v0, b0, bd0, sat_w=sat_w, time_weights=w_t, g_mag=g_mag)
                        loss_i = self.model.pseudorange_loss(r_pred_i, b_pred_i, sat_w, pr_w,
                                                             enu2ecef_R=torch.tensor(R, dtype=torch.float32, device=self.device),
                                                             ref_ecef=torch.tensor(ref_ecef, dtype=torch.float32, device=self.device),
                                                             sat_pos_ecef=sat_seq_ecef[start:end])
                        grads = torch.autograd.grad(loss_i, [x0, v0, b0, bd0], create_graph=True, retain_graph=True)
                        with torch.no_grad():
                            x0 -= self.inner_lr * grads[0]
                            v0 -= self.inner_lr * grads[1]
                            b0 -= self.inner_lr * grads[2]
                            bd0 -= self.inner_lr * grads[3]
                        x0.requires_grad_()
                        v0.requires_grad_()
                        b0.requires_grad_()
                        bd0.requires_grad_()

                    # 前向积分与损失（用于更新网络参数）
                    self.opt.zero_grad()
                    r_pred, v_pred, b_pred = self.model.integrate_window(t_w, imu_w, x0, v0, b0, bd0, sat_w=sat_w, time_weights=w_t, g_mag=g_mag)
                    loss_data = self.model.pseudorange_loss(r_pred, b_pred, sat_w, pr_w, time_weights=w_t,
                                                            enu2ecef_R=torch.tensor(R, dtype=torch.float32, device=self.device),
                                                            ref_ecef=torch.tensor(ref_ecef, dtype=torch.float32, device=self.device),
                                                            sat_pos_ecef=sat_seq_ecef[start:end])
                    # 连续性（与上一窗拼接）
                    loss_cont = 0.0
                    if prev_end_r is not None:
                        loss_cont = F.mse_loss(r_pred[0], prev_end_r.detach()) + 0.1 * F.mse_loss(v_pred[0], prev_end_v.detach())
                    # 重叠区连续性（窗口重叠一半）
                    overlap = max(0, (prev_r_seq.shape[0] if prev_r_seq is not None else 0) - (self.window - step))
                    if prev_r_seq is not None and overlap > 0:
                        r_prev_overlap = prev_r_seq[-overlap:]
                        v_prev_overlap = prev_v_seq[-overlap:]
                        r_curr_overlap = r_pred[:overlap]
                        v_curr_overlap = v_pred[:overlap]
                        loss_cont = loss_cont + F.mse_loss(r_curr_overlap, r_prev_overlap.detach()) + 0.1 * F.mse_loss(v_curr_overlap, v_prev_overlap.detach())
                    # 钟差漂移正则
                    loss_bd = (bd0 ** 2).mean()
                    loss = loss_data + self.cont_weight * loss_cont + self.bd_reg_weight * loss_bd
                    if torch.isfinite(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        self.opt.step()
                        ep_losses.append(float(loss.item()))
                    else:
                        # 跳过异常窗口
                        continue
                    prev_end_r = r_pred[-1].detach()
                    prev_end_v = v_pred[-1].detach()
                    prev_r_seq = r_pred.detach()
                    prev_v_seq = v_pred.detach()

            if ep_losses:
                history['loss'].append(float(np.mean(ep_losses)))
            else:
                history['loss'].append(float('nan'))
        return history

    def refine_lbfgs(self, trajectories: list, iters: int = 20, sample_windows: int = 10, lr: float = 0.5):
        """对网络参数做 L-BFGS 精修（冻结初值内循环，仅优化 acc_net 权重）。"""
        self.model.train()
        optimizer = torch.optim.LBFGS(self.model.acc_net.parameters(), lr=lr, max_iter=iters, history_size=10, line_search_fn='strong_wolfe')

        # 采样若干短窗口
        samples = []
        for traj in trajectories:
            # ENU 参考
            ref_ecef = traj['positions'][0]
            enu_sys = ENUCoordinateSystem(ref_ecef)
            R = enu_sys.rotation_matrix
            times = torch.tensor(traj['time_gnss'], dtype=torch.float32, device=self.device)
            pr_obs = torch.tensor(traj['observations'][:, :10], dtype=torch.float32, device=self.device)
            sat_seq_np = traj.get('sat_positions_seq')
            sat_seq = torch.tensor(enu_sys.ecef_to_enu(sat_seq_np), dtype=torch.float32, device=self.device)
            imu_ecef = traj['imu_data'][:, :3]
            imu = torch.tensor(np.matmul(imu_ecef, R.T), dtype=torch.float32, device=self.device)
            T = times.shape[0]
            if T < self.window:
                continue
            start = 0
            end = start + self.window
            t_w = times[start:end]
            imu_w = imu[start:end]
            pr_w = pr_obs[start:end]
            sat_w = sat_seq[start:end]
            # 初值 WLS
            x0_np, b0_np = gnss_wls_position(pr_w[0].cpu().numpy(), sat_w[0].cpu().numpy())
            x0 = torch.tensor(x0_np, dtype=torch.float32, device=self.device)
            v0 = torch.zeros(3, dtype=torch.float32, device=self.device)
            b0 = torch.tensor([b0_np], dtype=torch.float32, device=self.device)
            bd0 = torch.tensor([0.0], dtype=torch.float32, device=self.device)
            samples.append((t_w, imu_w, pr_w, sat_w, x0, v0, b0, bd0))
            if len(samples) >= sample_windows:
                break

        if not samples:
            return

        def closure():
            optimizer.zero_grad()
            total = 0.0
            for (t_w, imu_w, pr_w, sat_w, x0, v0, b0, bd0) in samples:
                w_t = self._pdop_weights(sat_w) if self.use_pdop_weights else None
                r_pred, v_pred, b_pred = self.model.integrate_window(t_w, imu_w, x0, v0, b0, bd0, sat_w=sat_w, time_weights=w_t)
                loss = self.model.pseudorange_loss(r_pred, b_pred, sat_w, pr_w, time_weights=w_t)
                total = total + loss
            total.backward()
            return total

        optimizer.step(closure)

    @torch.no_grad()
    def predict_trajectory(self, traj: dict) -> np.ndarray:
        """多射：对整条轨迹滑窗积分，重叠处取平均，输出预测位置 [T,3]"""
        self.model.eval()
        # ENU参考与旋转
        ref_ecef = traj['positions'][0]
        enu_sys = ENUCoordinateSystem(ref_ecef)
        R = enu_sys.rotation_matrix

        times = torch.tensor(traj['time_gnss'], dtype=torch.float32, device=self.device)
        pr_obs = torch.tensor(traj['observations'][:, :10], dtype=torch.float32, device=self.device)
        sat_seq_np = traj.get('sat_positions_seq')
        sat_seq_enu = enu_sys.ecef_to_enu(sat_seq_np)
        sat_seq = torch.tensor(sat_seq_enu, dtype=torch.float32, device=self.device)
        imu_ecef = traj['imu_data'][:, :3]
        imu_enu = np.matmul(imu_ecef, R.T)
        imu = torch.tensor(imu_enu, dtype=torch.float32, device=self.device)

        T = times.shape[0]
        W = self.window
        pred_sum = torch.zeros((T, 3), dtype=torch.float32, device=self.device)
        pred_cnt = torch.zeros((T, 1), dtype=torch.float32, device=self.device)

        if T < W:
            return pred_sum.cpu().numpy()

        step = max(1, W // 2)
        for start in range(0, T - W + 1, step):
            end = start + W
            t_w = times[start:end]
            imu_w = imu[start:end]
            pr_w = pr_obs[start:end]
            sat_w = sat_seq[start:end]
            # 初值 WLS
            x0_np, b0_np = gnss_wls_position(pr_w[0].cpu().numpy(), sat_w[0].cpu().numpy())
            x0 = torch.tensor(x0_np, dtype=torch.float32, device=self.device)
            v0 = torch.zeros(3, dtype=torch.float32, device=self.device)
            b0 = torch.tensor([b0_np], dtype=torch.float32, device=self.device)
            bd0 = torch.tensor([0.0], dtype=torch.float32, device=self.device)
            # 局部重力
            ref_lla = enu_sys.ref_lla
            lat = float(ref_lla[0])
            alt = float(ref_lla[2])
            g_mag = float(-GravityModel.gravity_enu(lat, alt)[2])

            r_pred, _, _ = self.model.integrate_window(t_w, imu_w, x0, v0, b0, bd0, g_mag=g_mag)
            pred_sum[start:end] += r_pred
            pred_cnt[start:end] += 1.0

        pred_cnt[pred_cnt == 0] = 1.0
        r_avg = pred_sum / pred_cnt
        # ENU -> ECEF 输出
        r_avg_np = r_avg.cpu().numpy()
        r_ecef = enu_sys.enu_to_ecef(r_avg_np)
        return r_ecef

    @torch.no_grad()
    def predict_residual_acc(self, traj: dict) -> np.ndarray:
        """按整条轨迹计算 a_res(t, context)（ECEF），供 EKF 融合使用。

        返回：np.ndarray [T,3]
        """
        self.model.eval()
        # ENU参考与旋转
        ref_ecef = traj['positions'][0]
        enu_sys = ENUCoordinateSystem(ref_ecef)
        R = enu_sys.rotation_matrix  # ECEF->ENU

        times = torch.tensor(traj['time_gnss'], dtype=torch.float32, device=self.device)
        sat_seq_np = traj.get('sat_positions_seq')
        sat_seq = torch.tensor(enu_sys.ecef_to_enu(sat_seq_np), dtype=torch.float32, device=self.device)

        T = times.shape[0]
        if T < 2:
            return np.zeros((T, 3))

        # 归一化时间
        t0 = times[0]
        denom = (times[-1] - times[0]).clamp_min(1e-6)
        t_norm = ((times - t0) / denom).unsqueeze(-1)  # [T,1]
        # PDOP 权重
        w_t = self._pdop_weights(sat_seq) if self.use_pdop_weights else torch.ones(T, dtype=torch.float32, device=self.device)

        # 近似使用 r≈0 计算 LOS（用户在 ENU 原点），只用于上下文统计
        u_mean_list = []
        for i in range(T):
            s = sat_seq[i]
            rng = torch.norm(s, dim=-1, keepdim=True).clamp_min(1e-6)
            u = s / rng  # 从原点指向卫星
            u_mean_list.append(u.mean(dim=0))
        u_mean = torch.stack(u_mean_list, dim=0)  # [T,3]

        # Gram diag 特征（H^T H 的位置子块对角）
        diag_list = []
        for i in range(T):
            s = sat_seq[i]
            rng = torch.norm(s, dim=-1, keepdim=True).clamp_min(1e-6)
            u = s / rng
            # H_pos = -u，HtH = u^T u
            HtH = (u.t() @ u)
            diag = torch.diag(HtH) / u.shape[0]
            diag_list.append(diag)
        diag_feat = torch.stack(diag_list, dim=0)  # [T,3]

        # 构造上下文并推理 a_res（ENU） — 与训练一致：[Fourier(t), u_mean(3), w_t, diag(H^T H)_3]
        ft = self.model._fourier_time(t_norm)  # [T, 2k]
        ctx = torch.cat([ft, u_mean, w_t.unsqueeze(-1), diag_feat], dim=-1)  # [T, 2k+3+1+3]
        # 优先使用不确定度接口，保证与 forward 路径一致
        try:
            mu_enu, _sigma2_enu = self.model.acc_net.forward_with_var(ctx)  # [T,3] each
            a_res_enu = mu_enu
        except Exception:
            a_res_enu = self.model.acc_net(ctx)
        # ENU -> ECEF
        R_np = np.array(R)
        a_res_ecef = a_res_enu.cpu().numpy() @ R_np
        return a_res_ecef

    @torch.no_grad()
    def predict_trajectory_with_outage(self, traj: dict, outage_mask: np.ndarray) -> np.ndarray:
        """公平评估：在 outage 段禁用WLS初值（不使用伪距），仅用上一次预测作为初值。
        outage_mask: [T]，True=可用（非outage），False=outage
        """
        self.model.eval()
        from leo_nav_pinn.src.pinn_models.ode_pinn import gnss_wls_position as _wls

        # ENU参考与旋转
        ref_ecef = traj['positions'][0]
        enu_sys = ENUCoordinateSystem(ref_ecef)
        R = enu_sys.rotation_matrix

        times = torch.tensor(traj['time_gnss'], dtype=torch.float32, device=self.device)
        pr_obs = torch.tensor(traj['observations'][:, :10], dtype=torch.float32, device=self.device)
        sat_seq_np = traj.get('sat_positions_seq')
        sat_seq_enu = enu_sys.ecef_to_enu(sat_seq_np)
        sat_seq = torch.tensor(sat_seq_enu, dtype=torch.float32, device=self.device)

        # IMU ENU（与普通路径一致）
        imu_ecef = traj['imu_data'][:, :3]
        imu_enu = np.matmul(imu_ecef, R.T)
        imu = torch.tensor(imu_enu, dtype=torch.float32, device=self.device)

        T = times.shape[0]
        W = self.window
        pred_sum = torch.zeros((T, 3), dtype=torch.float32, device=self.device)
        pred_cnt = torch.zeros((T, 1), dtype=torch.float32, device=self.device)
        if T < W:
            return pred_sum.cpu().numpy()
        step = max(1, W // 2)
        last_r = None
        last_v = None
        for start in range(0, T - W + 1, step):
            end = start + W
            t_w = times[start:end]
            imu_w = imu[start:end]
            pr_w = pr_obs[start:end]
            sat_w = sat_seq[start:end]

            # 初值策略：若窗口起点非outage，使用WLS；否则使用上一段预测末值（若无则0、v=0）
            if bool(outage_mask[start]):
                try:
                    x0_np, b0_np = _wls(pr_w[0].cpu().numpy(), sat_w[0].cpu().numpy())
                except Exception:
                    x0_np, b0_np = (np.zeros(3, dtype=np.float32), 0.0)
                x0 = torch.tensor(x0_np, dtype=torch.float32, device=self.device)
                v0 = torch.zeros(3, dtype=torch.float32, device=self.device)
                b0 = torch.tensor([b0_np], dtype=torch.float32, device=self.device)
                bd0 = torch.tensor([0.0], dtype=torch.float32, device=self.device)
            else:
                if last_r is None:
                    x0 = torch.zeros(3, dtype=torch.float32, device=self.device)
                else:
                    x0 = last_r.detach()
                v0 = torch.zeros(3, dtype=torch.float32, device=self.device) if last_v is None else last_v.detach()
                b0 = torch.tensor([0.0], dtype=torch.float32, device=self.device)
                bd0 = torch.tensor([0.0], dtype=torch.float32, device=self.device)

            # 局部重力
            ref_lla = enu_sys.ref_lla
            lat = float(ref_lla[0]); alt = float(ref_lla[2])
            g_mag = float(-GravityModel.gravity_enu(lat, alt)[2])

            r_pred, v_pred, _ = self.model.integrate_window(t_w, imu_w, x0, v0, b0, bd0, g_mag=g_mag)
            pred_sum[start:end] += r_pred
            pred_cnt[start:end] += 1.0
            last_r = r_pred[-1]
            last_v = v_pred[-1]

        pred_cnt[pred_cnt == 0] = 1.0
        r_avg = pred_sum / pred_cnt
        r_avg_np = r_avg.cpu().numpy()
        r_ecef = enu_sys.enu_to_ecef(r_avg_np)
        return r_ecef

    @torch.no_grad()
    def predict_residual_acc_with_var(self, traj: dict) -> tuple[np.ndarray, np.ndarray]:
        """计算 (a_res, sigma2)（均为 ECEF 坐标）。
        - a_res: [T,3]
        - sigma2: [T,3]（逐轴方差）
        """
        self.model.eval()
        # ENU参考与旋转
        ref_ecef = traj['positions'][0]
        enu_sys = ENUCoordinateSystem(ref_ecef)
        R = enu_sys.rotation_matrix  # ECEF->ENU

        times = torch.tensor(traj['time_gnss'], dtype=torch.float32, device=self.device)
        sat_seq_np = traj.get('sat_positions_seq')
        sat_seq = torch.tensor(enu_sys.ecef_to_enu(sat_seq_np), dtype=torch.float32, device=self.device)

        T = times.shape[0]
        if T < 2:
            return np.zeros((T, 3)), np.ones((T, 3)) * 1e-3

        # 归一化时间
        t0 = times[0]
        denom = (times[-1] - times[0]).clamp_min(1e-6)
        t_norm = ((times - t0) / denom).unsqueeze(-1)  # [T,1]
        # PDOP 权重
        w_t = self._pdop_weights(sat_seq) if self.use_pdop_weights else torch.ones(T, dtype=torch.float32, device=self.device)

        # 近似使用 r≈0 计算 LOS（用户在 ENU 原点），只用于上下文统计
        u_mean_list = []
        for i in range(T):
            s = sat_seq[i]
            rng = torch.norm(s, dim=-1, keepdim=True).clamp_min(1e-6)
            u = s / rng  # 从原点指向卫星
            u_mean_list.append(u.mean(dim=0))
        u_mean = torch.stack(u_mean_list, dim=0)  # [T,3]

        # Gram diag 特征
        diag_list = []
        for i in range(T):
            s = sat_seq[i]
            rng = torch.norm(s, dim=-1, keepdim=True).clamp_min(1e-6)
            u = s / rng
            HtH = (u.t() @ u)
            diag = torch.diag(HtH) / u.shape[0]
            diag_list.append(diag)
        diag_feat = torch.stack(diag_list, dim=0)  # [T,3]

        # 构造上下文并推理 (mu, sigma2) — ENU
        ft = self.model._fourier_time(t_norm)  # [T, 2k]
        ctx = torch.cat([ft, u_mean, w_t.unsqueeze(-1), diag_feat], dim=-1)  # [T, 2k+3+1+3]
        if hasattr(self.model.acc_net, 'forward_with_var'):
            mu_enu, sigma2_enu = self.model.acc_net.forward_with_var(ctx)
        else:
            mu_enu = self.model.acc_net(ctx)
            sigma2_enu = (0.1 * mu_enu.abs() + 0.05) ** 2

        # ENU -> ECEF
        R_np = np.array(R)
        a_res_ecef = mu_enu.cpu().numpy() @ R_np
        sigma2_ecef = sigma2_enu.cpu().numpy() @ (R_np ** 2)  # 近似：对角假设+旋转分量平方
        return a_res_ecef, sigma2_ecef
