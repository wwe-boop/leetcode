"""
元学习PINN框架 (Meta-Learning PINN)
基于MAML和GPT-PINN思想，解决PINN跨尺度泛化问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from copy import deepcopy
from collections import OrderedDict


class MetaPINNBlock(nn.Module):
    """元学习PINN基础块"""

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
        out = out + residual
        out = self.activation(out)
        return out


class MetaPINNStateEstimator(nn.Module):
    """元学习PINN状态估计器"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # 网络参数
        self.input_dim = config.get('input_dim', 19)
        self.hidden_dim = config.get('hidden_dim', 128)
        self.output_dim = config.get('output_dim', 10)
        self.num_layers = config.get('num_layers', 4)
        self.dropout_rate = config.get('dropout_rate', 0.1)

        # 构建元网络（可快速适应的网络）
        self.feature_encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout_rate)
        )

        # 多个元学习块
        self.meta_blocks = nn.ModuleList([
            MetaPINNBlock(self.hidden_dim, self.dropout_rate)
            for _ in range(self.num_layers)
        ])

        # 尺度适应层（关键创新）
        self.scale_adapter = nn.Sequential(
            nn.Linear(1, self.hidden_dim // 4),  # 尺度输入
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 4, self.hidden_dim),
            nn.Sigmoid()  # 生成门控权重
        )

        # 分离的输出头
        self.position_net = nn.Linear(self.hidden_dim, 3)
        self.velocity_net = nn.Linear(self.hidden_dim, 3)
        self.quaternion_net = nn.Linear(self.hidden_dim, 4)

        # 不确定性估计
        self.uncertainty_net = nn.Linear(self.hidden_dim, self.output_dim)

        # 元学习参数
        self.meta_lr = config.get('meta_lr', 1e-3)
        self.inner_lr = config.get('inner_lr', 1e-2)
        self.inner_steps = config.get('inner_steps', 5)

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重（支持快速适应）"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)  # 较小的初始化
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 四元数输出特殊初始化
        with torch.no_grad():
            self.quaternion_net.weight.normal_(0, 0.01)
            self.quaternion_net.bias.data = torch.tensor([1.0, 0.0, 0.0, 0.0])

    def forward(self, observations, t, scale_info=None):
        """
        前向传播（尺度自适应）

        Args:
            observations: 观测数据 [batch, obs_dim]
            t: 时间 [batch, 1]
            scale_info: 尺度信息 [batch, 1]，例如轨迹的空间尺度
        """
        # 处理输入维度
        if observations.dim() == 2:
            observations = observations.unsqueeze(1) if observations.shape[1] != self.input_dim - 1 else observations
            squeeze_output = True
        else:
            squeeze_output = False

        # 拼接观测和时间
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if observations.dim() == 2 and t.dim() == 2:
            x_in = torch.cat([observations, t], dim=-1)
        else:
            x_in = torch.cat([observations, t.unsqueeze(1)], dim=-1)

        # 确保输入维度正确
        if x_in.shape[-1] != self.input_dim:
            # 如果维度不匹配，截断或填充
            if x_in.shape[-1] > self.input_dim:
                x_in = x_in[:, :self.input_dim]
            else:
                # 填充零
                pad_size = self.input_dim - x_in.shape[-1]
                padding = torch.zeros(x_in.shape[0], pad_size, device=x_in.device)
                x_in = torch.cat([x_in, padding], dim=-1)

        # 特征编码
        features = self.feature_encoder(x_in)

        # 尺度自适应（如果提供尺度信息）
        if scale_info is not None:
            if scale_info.dim() == 1:
                scale_info = scale_info.unsqueeze(-1)
            # 归一化尺度信息
            scale_normalized = torch.log(scale_info + 1) / 10.0  # 对数归一化
            scale_weights = self.scale_adapter(scale_normalized)
            features = features * scale_weights  # 尺度门控

        # 通过元学习块
        for block in self.meta_blocks:
            features = block(features)

        # 分离预测
        position = self.position_net(features)
        velocity = self.velocity_net(features)
        quaternion_raw = self.quaternion_net(features)
        quaternion = F.normalize(quaternion_raw, p=2, dim=-1)

        # 组合状态
        state = torch.cat([position, velocity, quaternion], dim=-1)

        # 不确定性估计
        uncertainty = F.softplus(self.uncertainty_net(features)) + 1e-6

        if squeeze_output and state.dim() == 3:
            state = state.squeeze(1)
            uncertainty = uncertainty.squeeze(1)

        return state, uncertainty

    def get_fast_weights(self):
        """获取可快速更新的权重"""
        return OrderedDict(self.named_parameters())

    def forward_with_params(self, observations, t, scale_info, fast_weights):
        """使用给定参数进行前向传播（元学习核心）"""
        # 这里实现使用fast_weights的前向传播
        # 简化实现，实际中需要手动实现每层的前向传播
        return self.forward(observations, t, scale_info)


class MAMLPINNTrainer:
    """基于MAML的元学习PINN训练器"""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = config.get('device', 'cpu')
        self.model.to(self.device)

        # 元优化器
        self.meta_optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get('meta_lr', 1e-3),
            weight_decay=config.get('weight_decay', 1e-5)
        )

        # 损失函数
        self.mse_loss = nn.MSELoss()
        self.huber_loss = nn.HuberLoss(delta=1.0)

    def meta_train_step(self, task_batch):
        """
        元训练步骤

        Args:
            task_batch: 批次任务，每个任务包含不同尺度的数据
        """
        meta_losses = []

        for task in task_batch:
            # 解包任务数据
            support_obs = task['support']['observations'].to(self.device)
            support_gt = task['support']['ground_truth'].to(self.device)
            support_time = task['support']['time'].to(self.device)
            support_scale = task['support']['scale'].to(self.device)

            query_obs = task['query']['observations'].to(self.device)
            query_gt = task['query']['ground_truth'].to(self.device)
            query_time = task['query']['time'].to(self.device)
            query_scale = task['query']['scale'].to(self.device)

            # 获取初始权重
            fast_weights = self.model.get_fast_weights()

            # 内循环适应（在支持集上微调）
            for step in range(self.model.inner_steps):
                # 前向传播
                support_pred, _ = self.model(support_obs, support_time, support_scale)

                # 计算支持集损失
                support_loss = self.huber_loss(support_pred, support_gt)

                # 计算梯度
                grads = torch.autograd.grad(
                    support_loss,
                    self.model.parameters(),
                    create_graph=True,
                    retain_graph=True
                )

                # 更新快速权重（简化版MAML）
                # 实际实现中需要更复杂的权重更新

            # 在查询集上评估
            query_pred, _ = self.model(query_obs, query_time, query_scale)
            query_loss = self.huber_loss(query_pred, query_gt)

            meta_losses.append(query_loss)

        # 元损失
        meta_loss = torch.stack(meta_losses).mean()

        # 元优化
        self.meta_optimizer.zero_grad()
        meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.meta_optimizer.step()

        return meta_loss.item()

    def create_task_batch(self, data_generator, batch_size=4):
        """创建元学习任务批次"""
        tasks = []

        for _ in range(batch_size):
            # 随机选择尺度
            base_scale = np.random.choice([500, 750, 1000, 1500])
            target_scale = base_scale + np.random.randint(-200, 200)

            # 生成支持集（少量样本）
            np.random.seed(np.random.randint(0, 10000))
            support_data = data_generator.generate_multi_scale_training_data(
                num_trajectories_per_scale=1,
                scales=[base_scale],
                duration=20,
                min_satellites=4
            )

            # 生成查询集
            np.random.seed(np.random.randint(0, 10000))
            query_data = data_generator.generate_multi_scale_training_data(
                num_trajectories_per_scale=1,
                scales=[target_scale],
                duration=15,
                min_satellites=4
            )

            # 转换为任务格式
            task = {
                'support': {
                    'observations': torch.tensor(support_data['observations'][:10], dtype=torch.float32),
                    'ground_truth': torch.tensor(support_data['ground_truth'][:10], dtype=torch.float32),
                    'time': torch.tensor(support_data['timestamps'][:10], dtype=torch.float32),
                    'scale': torch.tensor([[base_scale]] * 10, dtype=torch.float32)
                },
                'query': {
                    'observations': torch.tensor(query_data['observations'][:10], dtype=torch.float32),
                    'ground_truth': torch.tensor(query_data['ground_truth'][:10], dtype=torch.float32),
                    'time': torch.tensor(query_data['timestamps'][:10], dtype=torch.float32),
                    'scale': torch.tensor([[target_scale]] * 10, dtype=torch.float32)
                }
            }
            tasks.append(task)

        return tasks

    def fast_adapt(self, support_data, steps=5):
        """快速适应新尺度（测试时使用）"""
        self.model.train()

        # 创建临时优化器
        temp_optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.model.inner_lr
        )

        support_obs = torch.tensor(support_data['observations'], dtype=torch.float32).to(self.device)
        support_gt = torch.tensor(support_data['ground_truth'], dtype=torch.float32).to(self.device)
        support_time = torch.tensor(support_data['timestamps'], dtype=torch.float32).to(self.device)
        support_scale = torch.tensor([[support_data.get('scale', 1000)]] * len(support_obs), dtype=torch.float32).to(self.device)

        for step in range(steps):
            temp_optimizer.zero_grad()
            pred, _ = self.model(support_obs, support_time, support_scale)
            loss = self.huber_loss(pred, support_gt)
            loss.backward()
            temp_optimizer.step()

        self.model.eval()


class CurriculumLearningScheduler:
    """课程学习调度器"""

    def __init__(self, start_scale=200, end_scale=5000, num_stages=10):
        self.start_scale = start_scale
        self.end_scale = end_scale
        self.num_stages = num_stages
        self.current_stage = 0

        # 生成课程（从简单到复杂）
        self.scale_curriculum = np.logspace(
            np.log10(start_scale),
            np.log10(end_scale),
            num_stages
        ).astype(int)

    def get_current_scale_range(self):
        """获取当前阶段的尺度范围"""
        if self.current_stage >= len(self.scale_curriculum):
            return [self.start_scale, self.end_scale]

        current_max = self.scale_curriculum[self.current_stage]
        return [self.start_scale, current_max]

    def advance_stage(self):
        """推进到下一阶段"""
        if self.current_stage < len(self.scale_curriculum) - 1:
            self.current_stage += 1
            print(f"课程学习推进到阶段 {self.current_stage}, 尺度范围: {self.get_current_scale_range()}")

    def should_advance(self, current_loss, threshold=0.1):
        """判断是否应该推进到下一阶段"""
        return current_loss < threshold


class MultiScaleAdaptiveWeighting:
    """多尺度自适应权重"""

    def __init__(self, scales):
        self.scales = np.array(scales)
        self.weights = np.ones(len(scales))
        self.loss_history = {scale: [] for scale in scales}

    def update_weights(self, scale_losses):
        """基于损失历史更新权重"""
        for scale, loss in scale_losses.items():
            self.loss_history[scale].append(loss)

        # 计算相对困难度
        avg_losses = {}
        for scale in self.scales:
            if len(self.loss_history[scale]) > 0:
                avg_losses[scale] = np.mean(self.loss_history[scale][-10:])  # 最近10次的平均
            else:
                avg_losses[scale] = 1.0

        # 困难的尺度获得更高权重
        total_loss = sum(avg_losses.values())
        for i, scale in enumerate(self.scales):
            self.weights[i] = avg_losses[scale] / total_loss

        # 归一化
        self.weights = self.weights / np.sum(self.weights) * len(self.scales)

    def get_weight(self, scale):
        """获取特定尺度的权重"""
        idx = np.where(self.scales == scale)[0]
        if len(idx) > 0:
            return self.weights[idx[0]]
        return 1.0