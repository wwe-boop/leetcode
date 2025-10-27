"""
PINN状态估计器（修复版）
物理信息神经网络用于鲁棒状态估计
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .physics_constraints import PhysicsConstraints


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, hidden_dim, dropout_rate=0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.activation = nn.SiLU()

    def forward(self, x):
        residual = x

        out = self.linear1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)

        out = self.linear2(out)
        out = self.norm2(out)

        # 残差连接
        out = out + residual
        out = self.activation(out)

        return out


class PINNStateEstimator(nn.Module):
    """PINN状态估计器（修复版）"""

    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        super().__init__()
        self.config = config

        # 网络参数
        self.input_dim = config.get('input_dim', 20)
        self.hidden_dim = config.get('hidden_dim', 128)
        # 修正输出维度: pos(3) + vel(3) + quat(4) = 10维（移除不必要的钟差项）
        self.output_dim = config.get('output_dim', 10)
        self.num_layers = config.get('num_layers', 4)  # 增加网络深度
        self.dropout_rate = config.get('dropout_rate', 0.1)

        # 特征提取网络（改进架构）
        layers = []
        layers.append(nn.Linear(self.input_dim, self.hidden_dim))
        layers.append(nn.LayerNorm(self.hidden_dim))  # 添加层归一化
        layers.append(nn.SiLU())  # 使用SiLU激活函数
        layers.append(nn.Dropout(self.dropout_rate))

        for i in range(self.num_layers - 1):
            # 使用残差连接
            layers.append(ResidualBlock(self.hidden_dim, self.dropout_rate))

        self.feature_net = nn.Sequential(*layers)

        # 状态输出网络（分别处理不同状态分量）
        self.position_net = nn.Linear(self.hidden_dim, 3)
        self.velocity_net = nn.Linear(self.hidden_dim, 3)
        self.quaternion_net = nn.Linear(self.hidden_dim, 4)

        # 不确定性估计网络
        self.uncertainty_net = nn.Linear(self.hidden_dim, self.output_dim)

        # 物理约束
        self.physics = PhysicsConstraints(config.get('physics', {}))

        # 损失权重（重新平衡，数据归一化后）
        self.lambda_data = config.get('lambda_data', 1.0)
        self.lambda_physics = config.get('lambda_physics', 0.01)  # 大幅降低物理损失权重
        self.lambda_geometry = config.get('lambda_geometry', 0.001)
        self.lambda_ins = config.get('lambda_ins', 0.001)  # 大幅降低惯导损失权重
        self.lambda_continuity = config.get('lambda_continuity', 0.001)
        self.lambda_smoothness = config.get('lambda_smoothness', 0.001)

        # 初始化权重
        self._initialize_weights()

        # 归一化参数（用于几何残差的反归一化）
        norm_cfg = config.get('normalization', None)
        if norm_cfg is not None:
            pos_mean = norm_cfg.get('pos_mean', None)
            pos_std = norm_cfg.get('pos_std', None)
            if pos_mean is not None and pos_std is not None:
                # 注册为buffer，随设备移动
                self.register_buffer('pos_mean', torch.tensor(pos_mean, dtype=torch.float32))
                self.register_buffer('pos_std', torch.tensor(pos_std, dtype=torch.float32))
            else:
                self.pos_mean = None
                self.pos_std = None
        else:
            self.pos_mean = None
            self.pos_std = None

    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 四元数输出层特殊初始化（输出接近单位四元数）
        with torch.no_grad():
            self.quaternion_net.weight.normal_(0, 0.01)
            self.quaternion_net.bias.data = torch.tensor([1.0, 0.0, 0.0, 0.0])  # [qw, qx, qy, qz]

    def forward(self, observations, t):
        """
        前向传播

        Args:
            observations: 观测数据 [batch, seq, obs_dim] 或 [batch, obs_dim]
            t: 时间 [batch, seq] 或 [batch, 1]

        Returns:
            state: 状态估计 [batch, seq, output_dim] 或 [batch, output_dim]
            uncertainty: 不确定性估计 [batch, seq, output_dim] 或 [batch, output_dim]
        """
        # 处理不同维度的输入
        if observations.dim() == 2:
            # [batch, obs_dim] -> [batch, 1, obs_dim]
            observations = observations.unsqueeze(1)
            # 规范化 t -> [batch, 1, 1]
            if t.dim() == 1:
                t = t.unsqueeze(-1)  # [batch, 1]
            if t.dim() == 2:
                t = t.unsqueeze(1)   # [batch, 1, 1]
            squeeze_output = True
        else:
            # [batch, seq, obs_dim]
            # 规范化 t -> [batch, seq, 1]
            if t.dim() == 1:
                t = t.unsqueeze(-1).unsqueeze(-1)
            elif t.dim() == 2:
                t = t.unsqueeze(-1)
            squeeze_output = False

        # 拼接观测和时间
        x_in = torch.cat([observations, t], dim=-1)

        # 特征提取
        features = self.feature_net(x_in)

        # 分别预测不同状态分量
        position = self.position_net(features)
        velocity = self.velocity_net(features)
        quaternion_raw = self.quaternion_net(features)

        # 归一化四元数
        quaternion = F.normalize(quaternion_raw, p=2, dim=-1)

        # 组合状态
        state = torch.cat([position, velocity, quaternion], dim=-1)

        # 不确定性估计 (使用softplus保证正值)
        uncertainty = F.softplus(self.uncertainty_net(features)) + 1e-6

        # 如果输入是2D，输出也应该是2D
        if squeeze_output:
            state = state.squeeze(1)
            uncertainty = uncertainty.squeeze(1)

        return state, uncertainty

    def compute_physics_loss(self, state, observations, t, imu_data=None,
                              sat_pos=None, pseudorange=None, state_prev=None, dt=None):
        """
        计算物理残差损失（修复版）

        Args:
            state: 状态 [batch, output_dim]
            observations: 观测数据 [batch, obs_dim]
            t: 时间 [batch, 1]
            imu_data: IMU数据 [batch, 6] (可选)
            sat_pos: 卫星位置 [batch, num_sat, 3] (可选)
            pseudorange: 伪距观测 [batch, num_sat] (可选)
            state_prev: 前一时刻状态 [batch, output_dim] (可选)

        Returns:
            loss_dict: 损失字典
        """
        # 确保时间需要梯度
        if not t.requires_grad:
            t = t.requires_grad_(True)

        # 计算状态关于时间的导数
        state_derivatives = self._compute_time_derivative(state, t)

        # 初始化损失
        loss_dict = {}

        # 惯导动力学损失（核心物理约束）
        if self.lambda_ins > 0 and imu_data is not None:
            loss_ins = self.physics.ins_dynamics_residual(state, state_derivatives, imu_data)
            loss_dict['ins'] = loss_ins
        else:
            loss_dict['ins'] = torch.tensor(0.0, device=state.device)

        # 几何约束损失（如果有卫星数据）
        if (self.lambda_geometry > 0 and sat_pos is not None and pseudorange is not None):
            # 几何残差使用反归一化后的用户位置（ECEF米）
            user_pos_norm = state[:, 0:3]
            if hasattr(self, 'pos_mean') and self.pos_mean is not None and hasattr(self, 'pos_std') and self.pos_std is not None:
                user_pos = user_pos_norm * self.pos_std + self.pos_mean
            else:
                user_pos = user_pos_norm
            loss_geometry = self.physics.geometry_residual(user_pos, sat_pos, pseudorange)
            loss_dict['geometry'] = loss_geometry
        else:
            loss_dict['geometry'] = torch.tensor(0.0, device=state.device)

        # 连续性约束损失
        if self.lambda_continuity > 0 and state_prev is not None:
            # 使用真实dt（标量或按样本），否则回退到1.0
            if dt is None:
                dt_val = 1.0
            else:
                # 支持tensor/标量
                if isinstance(dt, torch.Tensor):
                    dt_val = dt
                else:
                    dt_val = torch.tensor(dt, dtype=torch.float32, device=state.device)
            loss_continuity = self.physics.continuity_constraint(
                state_prev, state, dt_val
            )
            loss_dict['continuity'] = loss_continuity
        else:
            loss_dict['continuity'] = torch.tensor(0.0, device=state.device)

        # 速度平滑性约束（如果有序列数据）
        if self.lambda_smoothness > 0 and state.dim() == 3:  # [batch, seq, state_dim]
            velocities = state[:, :, 3:6]
            loss_smoothness = self.physics.velocity_smoothness_constraint(velocities)
            loss_dict['smoothness'] = loss_smoothness
        else:
            loss_dict['smoothness'] = torch.tensor(0.0, device=state.device)

        # 轨道动力学损失（禁用）
        loss_dict['orbit'] = torch.tensor(0.0, device=state.device)

        # 总物理损失
        total_physics = (
            self.lambda_ins * loss_dict['ins'] +
            self.lambda_geometry * loss_dict['geometry'] +
            self.lambda_continuity * loss_dict['continuity'] +
            self.lambda_smoothness * loss_dict['smoothness']
        )
        loss_dict['total_physics'] = total_physics

        return loss_dict

    def _compute_time_derivative(self, output, input_time):
        """
        计算输出关于时间的导数

        Args:
            output: 网络输出 [batch, output_dim]
            input_time: 时间输入 [batch, 1]

        Returns:
            derivative: 时间导数 [batch, output_dim]
        """
        # 计算每个输出维度关于时间的导数
        derivatives = []

        for i in range(output.shape[1]):
            grad = torch.autograd.grad(
                outputs=output[:, i],
                inputs=input_time,
                grad_outputs=torch.ones_like(output[:, i]),
                create_graph=True,
                retain_graph=True
            )[0]
            derivatives.append(grad)

        # 拼接所有导数
        derivative = torch.cat(derivatives, dim=-1)

        return derivative


class PINNTrainer:
    """PINN训练器（改进版）"""

    def __init__(self, model, config):
        """
        Args:
            model: PINN模型
            config: 配置字典
        """
        self.model = model
        self.config = config

        # 设备
        self.device = config.get('device', 'cpu')
        self.model.to(self.device)

        # 优化器（改进）
        lr = config.get('learning_rate', 1e-3)
        weight_decay = config.get('weight_decay', 1e-5)  # 添加正则化
        self.optimizer = torch.optim.AdamW(  # 使用AdamW
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('max_epochs', 100)
        )

        # 损失权重
        self.lambda_data = config.get('lambda_data', 1.0)
        self.lambda_physics = config.get('lambda_physics', 0.5)

        # Huber损失（更鲁棒）
        self.huber_loss = nn.HuberLoss(delta=1.0)
        self.huber_meter = nn.HuberLoss(delta=5.0)

    def train_step(self, observations, ground_truth, time, imu_data=None, sat_pos=None, pseudorange=None):
        """
        训练步骤

        Args:
            observations: 观测数据 [batch, obs_dim]
            ground_truth: 真实状态 [batch, output_dim]
            time: 时间 [batch, 1]
            imu_data: IMU数据 [batch, 6] (可选)

        Returns:
            loss_dict: 损失字典
        """
        # 转移到设备
        observations = observations.to(self.device)
        ground_truth = ground_truth.to(self.device)
        time = time.to(self.device).requires_grad_(True)

        if imu_data is not None:
            imu_data = imu_data.to(self.device)
        if sat_pos is not None:
            sat_pos = sat_pos.to(self.device)
        if pseudorange is not None:
            pseudorange = pseudorange.to(self.device)

        # 前向传播
        state_pred, uncertainty = self.model(observations, time)

        # 数据拟合损失（位置使用米制损失，提升物理尺度可达性）
        pos_pred_norm = state_pred[:, 0:3]
        pos_true_norm = ground_truth[:, 0:3]
        if hasattr(self.model, 'pos_mean') and self.model.pos_mean is not None and hasattr(self.model, 'pos_std') and self.model.pos_std is not None:
            pos_pred_m = pos_pred_norm * self.model.pos_std + self.model.pos_mean
            pos_true_m = pos_true_norm * self.model.pos_std + self.model.pos_mean
        else:
            pos_pred_m = pos_pred_norm
            pos_true_m = pos_true_norm
        L_data = self.huber_meter(pos_pred_m, pos_true_m)

        # 物理残差损失
        physics_losses = self.model.compute_physics_loss(
            state_pred, observations, time, imu_data, sat_pos=sat_pos, pseudorange=pseudorange
        )
        L_physics = physics_losses['total_physics']

        # 总损失
        L_total = self.lambda_data * L_data + self.lambda_physics * L_physics

        # 反向传播
        self.optimizer.zero_grad()
        L_total.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)

        self.optimizer.step()

        # 返回损失
        loss_dict = {
            'total_loss': L_total.item(),
            'data_loss': L_data.item(),
            'physics_loss': L_physics.item(),
            'orbit_loss': physics_losses['orbit'].item(),
            'geometry_loss': physics_losses['geometry'].item(),
            'ins_loss': physics_losses['ins'].item(),
            'continuity_loss': physics_losses['continuity'].item(),
            'smoothness_loss': physics_losses['smoothness'].item()
        }

        return loss_dict

    def train_epoch(self, dataloader):
        """
        训练一个epoch

        Args:
            dataloader: 数据加载器

        Returns:
            avg_losses: 平均损失字典
        """
        self.model.train()

        epoch_losses = {
            'total_loss': 0.0,
            'data_loss': 0.0,
            'physics_loss': 0.0,
            'orbit_loss': 0.0,
            'geometry_loss': 0.0,
            'ins_loss': 0.0,
            'continuity_loss': 0.0,
            'smoothness_loss': 0.0
        }

        num_batches = 0

        for batch in dataloader:
            # 提取数据
            observations = batch['gnss_obs']
            ground_truth = batch['ground_truth']
            time = batch['timestamp']
            imu_data = batch.get('imu_data', None)
            sat_pos = batch.get('sat_pos', None)
            pseudorange = batch.get('pseudorange', None)

            # 训练步骤
            loss_dict = self.train_step(observations, ground_truth, time, imu_data, sat_pos, pseudorange)

            # 累积损失
            for key in epoch_losses:
                epoch_losses[key] += loss_dict[key]

            num_batches += 1

        # 计算平均损失
        avg_losses = {key: value / num_batches for key, value in epoch_losses.items()}

        # 更新学习率
        self.scheduler.step()

        return avg_losses

    def evaluate(self, dataloader):
        """
        评估模型

        Args:
            dataloader: 数据加载器

        Returns:
            eval_metrics: 评估指标
        """
        self.model.eval()

        total_loss = 0.0
        total_error = 0.0
        num_samples = 0

        with torch.no_grad():
            for batch in dataloader:
                # 提取数据
                observations = batch['gnss_obs'].to(self.device)
                ground_truth = batch['ground_truth'].to(self.device)
                time = batch['timestamp'].to(self.device)

                # 前向传播
                state_pred, uncertainty = self.model(observations, time)

                # 计算损失（仍在归一化空间）
                loss = F.mse_loss(state_pred, ground_truth)
                total_loss += loss.item()

                # 计算位置误差（物理单位米）：反归一化
                pos_pred_norm = state_pred[:, 0:3]
                pos_true_norm = ground_truth[:, 0:3]
                if hasattr(self.model, 'pos_mean') and self.model.pos_mean is not None and hasattr(self.model, 'pos_std') and self.model.pos_std is not None:
                    pos_pred_m = pos_pred_norm * self.model.pos_std + self.model.pos_mean
                    pos_true_m = pos_true_norm * self.model.pos_std + self.model.pos_mean
                else:
                    pos_pred_m = pos_pred_norm
                    pos_true_m = pos_true_norm
                error = torch.norm(pos_pred_m - pos_true_m, dim=1)
                total_error += error.sum().item()

                num_samples += observations.shape[0]

        avg_loss = total_loss / len(dataloader)
        avg_error = total_error / num_samples

        return {
            'loss': avg_loss,
            'position_error': avg_error
        }

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config
        }, path)

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return checkpoint['config']
