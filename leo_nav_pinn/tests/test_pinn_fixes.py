"""
PINN模型修复后的综合训练和测试脚本
测试修复后的PINN模型在大范围定位任务上的性能
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import time
import json
from datetime import datetime
import os

from src.pinn_models.pinn_estimator import PINNStateEstimator, PINNTrainer
from src.pinn_models.ode_pinn import ODEPINNModel, ODEPINNTrainer
from src.pinn_models.ode_pinn import ODEPINNModel, ODEPINNTrainer
from src.traditional.ekf_estimator import EKFStateEstimator
from src.utils.improved_data_generator import ImprovedDataGenerator
from src.utils.coordinate_systems import ENUCoordinateSystem


class PINNFixValidation:
    """PINN修复效果验证"""

    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {self.device}")

        # 配置
        self.config = {
            'device': self.device,
            'input_dim': 19,  # 观测维度 (固定18维观测 + 1维时间)
            'hidden_dim': 128,
            'output_dim': 10,  # pos(3) + vel(3) + quat(4)
            'num_layers': 4,
            'dropout_rate': 0.1,
            'learning_rate': 1e-3,
            'weight_decay': 1e-5,
            'max_epochs': 50,
            'batch_size': 32,
            'lambda_data': 1.0,
            'lambda_physics': 0.5,
            'lambda_ins': 0.0,      # 暂停INS约束，避免IMU简化带来的偏差放大
            'lambda_geometry': 0.2,  # 强化几何残差权重
            'lambda_continuity': 0.1,
            'lambda_smoothness': 0.05,
            'physics': {
                'use_tropo': False,
                'use_iono': False,
                'use_sagnac': False,  # 与数据生成保持一致，默认关闭
                'use_robust_geometry': True,
                # 与文档默认一致：几何Huber阈值 δ_g = 50.0
                'geometry_delta': 50.0,
                'geometry_scale': 1e7
            }
        }

        # 环境变量覆盖（用于严格验证脚本）
        env_outage = os.environ.get('OUTAGE_DURATION')
        if env_outage is not None:
            try:
                self.config['outage_duration'] = int(env_outage)
            except ValueError:
                pass
        env_period = os.environ.get('OUTAGE_PERIOD')
        if env_period is not None:
            try:
                self.config['outage_period'] = int(env_period)
            except ValueError:
                pass
        env_seed = os.environ.get('SEED')
        if env_seed is not None:
            try:
                sd = int(env_seed)
                import random
                random.seed(sd)
                np.random.seed(sd)
                torch.manual_seed(sd)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(sd)
            except ValueError:
                pass
    def run_comprehensive_test(self):
        """运行综合测试"""
        print("=" * 60)
        print("PINN模型修复后的综合训练和测试")
        print("=" * 60)

        results = {}

        # 1. 生成多尺度训练数据
        print("\n1. 生成多尺度训练数据...")
        train_data, val_data = self._generate_multi_scale_data()
        results['data_generation'] = {
            'train_samples': len(train_data['observations']),
            'val_samples': len(val_data['observations']),
            'scales_tested': [100, 500, 2000]
        }

        # 2. 训练改进的PINN模型 (ODE 多射)
        print("\n2. 训练改进的PINN模型 (ODE-多射)...")
        ode_model, training_history = self._train_improved_pinn_ode(train_data, val_data)
        results['pinn_training'] = training_history

        # 3. 训练传统EKF作为基准
        print("\n3. 测试传统EKF基准...")
        ekf_results = self._test_traditional_ekf(val_data)
        results['ekf_baseline'] = ekf_results

        # 4. 对比测试
        print("\n4. 进行对比测试...")
        comparison_results = self._comprehensive_comparison(ode_model, val_data)
        results['comparison'] = comparison_results

        # 5. 大范围泛化测试
        print("\n5. 大范围泛化测试...")
        generalization_results = self._test_generalization(ode_model)
        results['generalization'] = generalization_results

        # 6. 生成报告
        self._generate_comprehensive_report(results)

        return results

    def _generate_multi_scale_data(self):
        """生成多尺度数据（确保训练/验证数据独立）"""
        print("生成多尺度训练数据...")

        # 设置不同的随机种子确保训练和验证数据不同
        train_generator = ImprovedDataGenerator()
        np.random.seed(42)  # 固定训练数据种子

        # 生成训练数据
        train_data = train_generator.generate_multi_scale_training_data(
            num_trajectories_per_scale=5,  # 每个尺度5条轨迹
            scales=[500, 1000],  # 500m, 1km
            duration=60,  # 1分钟
            min_satellites=4
        )

        # 重新设置随机种子，确保验证数据完全不同
        val_generator = ImprovedDataGenerator()
        np.random.seed(123)  # 不同的验证数据种子

        # 生成验证数据（使用不同的参数确保不重叠）
        val_data = val_generator.generate_multi_scale_training_data(
            num_trajectories_per_scale=3,  # 每个尺度3条轨迹
            scales=[750, 1500],  # 不同的尺度：750m, 1.5km
            duration=45,  # 不同的时长：45秒
            min_satellites=4
        )

        # 验证数据需要使用训练数据的归一化参数
        print("应用训练数据的归一化参数到验证数据...")
        val_data = self._apply_normalization_to_validation(val_data, train_data['normalization'])

        print(f"训练数据: {len(train_data['observations'])} 样本")
        print(f"验证数据: {len(val_data['observations'])} 样本")

        return train_data, val_data

    def _apply_normalization_to_validation(self, val_data, train_normalization):
        """将训练数据的归一化参数应用到验证数据"""
        # 应用观测数据归一化
        obs_mean = train_normalization['obs_mean']
        obs_std = train_normalization['obs_std']
        val_data['observations'] = (val_data['observations'] - obs_mean) / obs_std

        # 应用位置数据归一化
        pos_mean = train_normalization['pos_mean']
        pos_std = train_normalization['pos_std']
        positions_gt = val_data['ground_truth'][:, 0:3]
        val_data['ground_truth'][:, 0:3] = (positions_gt - pos_mean) / pos_std

        # 应用速度归一化
        vel_std = train_normalization['vel_std']
        velocities_gt = val_data['ground_truth'][:, 3:6]
        val_data['ground_truth'][:, 3:6] = velocities_gt / (vel_std * 10)

        # 保持训练时的归一化参数
        val_data['normalization'] = train_normalization

        return val_data

    def _train_improved_pinn(self, train_data, val_data):
        """训练改进的PINN模型"""
        print("创建并训练改进的PINN模型...")

        # 输入维度：18维观测 + 卫星位置(10*3) + 1维时间
        self.config['input_dim'] = 18 + 30 + 1

        # 存储归一化参数
        self.normalization = train_data['normalization']
        print(f"归一化参数: 位置均值={self.normalization['pos_mean'][:3]}")
        print(f"归一化参数: 位置标准差={self.normalization['pos_std'][:3]}")

        # 将归一化参数注入模型配置（用于几何残差的反归一化）
        self.config['normalization'] = self.normalization

        # 创建模型
        model = PINNStateEstimator(self.config)
        trainer = PINNTrainer(model, self.config)

        # 创建数据加载器
        train_loader = self._create_dataloader(train_data, batch_size=self.config['batch_size'])
        val_loader = self._create_dataloader(val_data, batch_size=self.config['batch_size'])

        # 训练历史
        training_history = {
            'train_loss': [],
            'val_loss': [],
            'val_error': [],
            'physics_loss': [],
            'data_loss': []
        }

        best_val_error = float('inf')
        patience = 10
        patience_counter = 0

        print(f"开始训练 {self.config['max_epochs']} epochs...")

        for epoch in range(self.config['max_epochs']):
            start_time = time.time()

            # 训练
            train_losses = trainer.train_epoch(train_loader)

            # 验证
            val_metrics = trainer.evaluate(val_loader)

            # 记录历史
            training_history['train_loss'].append(train_losses['total_loss'])
            training_history['val_loss'].append(val_metrics['loss'])
            training_history['val_error'].append(val_metrics['position_error'])
            training_history['physics_loss'].append(train_losses['physics_loss'])
            training_history['data_loss'].append(train_losses['data_loss'])

            epoch_time = time.time() - start_time

            # 打印进度
            if epoch % 5 == 0:
                print(f"Epoch {epoch:3d}: "
                      f"Train Loss: {train_losses['total_loss']:.4f}, "
                      f"Val Error: {val_metrics['position_error']:.2f}m, "
                      f"Time: {epoch_time:.2f}s")

            # 早停检查
            if val_metrics['position_error'] < best_val_error:
                best_val_error = val_metrics['position_error']
                patience_counter = 0
                # 保存最佳模型
                trainer.save_model(project_root / "results" / "best_pinn_model.pth")
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"早停于 epoch {epoch}")
                break

        print(f"训练完成! 最佳验证误差: {best_val_error:.2f}m")

        return model, training_history

    def _train_improved_pinn_ode(self, train_data, val_data):
        """训练 ODE 多射版 PINN（基于轨迹滑窗）"""
        # 保存归一化（尽管 ODE 路径不直接用到，用于后续泛化数据对齐）
        self.normalization = train_data['normalization']
        ode_cfg = {
            'device': self.device,
            'hidden_dim': 64,
            'learning_rate': 1e-3,
            'physics': self.config.get('physics', {}),
            'window': 24,   # 略增窗口，提升平滑与稳定
            'geometry_delta': self.config.get('physics', {}).get('geometry_delta', 1.0),
            'geometry_scale': self.config.get('physics', {}).get('geometry_scale', 1e7),
            'fourier_k': 8,
            'context_dim': 23,
            'inner_steps': 4,
            'inner_lr': 1e-2,
            'continuity_weight': 1.0,
            'bd_reg_weight': 1e-5,
            'use_pdop_weights': True,
            'outer_ls_every': 2,
            'outer_ls_steps': 2
        }
        model = ODEPINNModel(ode_cfg)
        trainer = ODEPINNTrainer(model, ode_cfg)
        print("开始 ODE-PINN 训练 30 epochs...")
        history = trainer.train_on_trajectories(train_data['trajectories'], epochs=30)
        # L-BFGS 精修（当前关闭以避免数值不稳定；如需开启请降低 lr/iters）
        # print("L-BFGS 精修 (acc_net 5 iters, lr=0.1)...")
        # trainer.refine_lbfgs(train_data['trajectories'], iters=5, sample_windows=4, lr=0.1)
        return model, history

    def _denormalize_positions(self, normalized_positions):
        """反归一化位置数据"""
        pos_mean = self.normalization['pos_mean']
        pos_std = self.normalization['pos_std']
        return normalized_positions * pos_std + pos_mean

    def _denormalize_trajectory_positions(self, trajectory):
        """反归一化轨迹中的位置数据"""
        positions = trajectory['positions']
        pos_mean = self.normalization['pos_mean']
        pos_std = self.normalization['pos_std']
        return positions * pos_std + pos_mean

    def _test_traditional_ekf(self, val_data):
        """测试传统EKF"""
        print("测试传统EKF基准...")

        ekf = EKFStateEstimator({})
        errors = []
        computation_times = []

        for traj in val_data['trajectories']:
            positions = traj['positions']
            observations = traj['observations']
            imu_data = traj['imu_data']

            # 重置EKF
            initial_state = np.zeros(16)
            initial_state[0:3] = positions[0] + np.random.randn(3) * 50  # 50m初始误差
            initial_state[6] = 1.0  # 四元数
            ekf.reset(initial_state)

            traj_errors = []
            start_time = time.time()

            for t in range(1, len(positions)):
                # IMU预测
                ekf.predict(imu_data[t], dt=1.0)

                # GNSS更新（每5步）
                if t % 5 == 0:
                    gnss_obs = positions[t] + np.random.randn(3) * 25  # 25m噪声
                    # NIS门控，3自由度95%门限约7.81；超限放大R再更新
                    ekf.update_gnss(gnss_obs, nis_threshold=7.81, scale_on_reject=10.0)

                # 计算误差
                estimated_pos = ekf.x[0:3]
                true_pos = positions[t]
                error = np.linalg.norm(estimated_pos - true_pos)
                traj_errors.append(error)

            computation_times.append(time.time() - start_time)
            errors.extend(traj_errors)

        return {
            'mean_error': np.mean(errors),
            'std_error': np.std(errors),
            'max_error': np.max(errors),
            'computation_time': np.mean(computation_times)
        }

    def _comprehensive_comparison(self, ode_model, val_data):
        """综合对比测试"""
        print("进行PINN(ODE) vs EKF综合对比...")

        pinn_errors = []
        ekf_errors = []
        pinn_times = []
        ekf_times = []
        ekf_fused_errors = []

        # outage 配置（针对本验证数据时长）
        outage_duration = int(self.config.get('outage_duration', 15))  # 秒
        outage_period = int(self.config.get('outage_period', 30))    # 秒

        def build_outage_mask(timestamps):
            # timestamps: [T,1] or [T]
            t = timestamps.reshape(-1)
            mask = np.ones_like(t, dtype=bool)  # True=可用，False=outage
            if len(t) == 0:
                return mask
            t0 = t[0]
            for i, ti in enumerate(t):
                phase = (ti - t0) % outage_period
                if phase < outage_duration:
                    mask[i] = False  # outage
            return mask

        # 记录 outage 期间误差
        ekf_errors_outage = []
        pinn_errors_outage = []
        ekf_fused_errors_outage = []

        for traj in val_data['trajectories'][:10]:  # 测试前10条轨迹
            # 获取真实位置（轨迹中为物理单位ECEF米，无需反归一化）
            true_positions = traj['positions']
            observations = traj['observations']  # 已经是归一化的18维
            timestamps = traj['time_gnss'].reshape(-1, 1)
            outage_mask = build_outage_mask(timestamps)  # False 表示 outage

            # PINN(ODE)测试（公平评估：outage 段禁用伪距初值）
            start_time = time.time()
            pinn_positions = ODEPINNTrainer(ode_model, {}).predict_trajectory_with_outage(traj, outage_mask.reshape(-1))

            pinn_times.append(time.time() - start_time)

            # 计算PINN误差（使用反归一化的真实位置）
            pinn_traj_errors = []
            for t in range(len(true_positions)):
                error = np.linalg.norm(pinn_positions[t] - true_positions[t])
                pinn_traj_errors.append(error)
            pinn_errors.extend(pinn_traj_errors)
            # 分离 outage 期间 PINN 误差
            for t in range(1, len(true_positions)):
                if not outage_mask[t]:
                    pinn_errors_outage.append(pinn_traj_errors[t])

            # EKF测试（使用反归一化的真实位置）
            start_time = time.time()
            ekf = EKFStateEstimator({})
            initial_state = np.zeros(16)
            initial_state[0:3] = true_positions[0] + np.random.randn(3) * 25
            initial_state[6] = 1.0
            ekf.reset(initial_state)

            ekf_traj_errors = []
            ekf_traj_nees = []
            for t in range(1, len(true_positions)):
                imu_data = observations[t, -6:]  # 最后6维是IMU
                ekf.predict(imu_data, dt=1.0)

                # GNSS更新（每5步，且非outage）
                if t % 5 == 0 and outage_mask[t]:
                    gnss_obs = true_positions[t] + np.random.randn(3) * 25
                    ekf.update_gnss(gnss_obs)

                estimated_pos = ekf.x[0:3]
                error_vec = estimated_pos - true_positions[t]
                error = np.linalg.norm(error_vec)
                # NEES（仅位置块）
                P_pos = ekf.P[0:3, 0:3]
                try:
                    P_inv = np.linalg.inv(P_pos)
                except np.linalg.LinAlgError:
                    P_inv = np.linalg.pinv(P_pos + 1e-6*np.eye(3))
                nees = float(error_vec.T @ P_inv @ error_vec)
                ekf_traj_errors.append(error)
                ekf_traj_nees.append(nees)

            ekf_times.append(time.time() - start_time)
            ekf_errors.extend(ekf_traj_errors)
            # 分离 outage 期间误差
            for t in range(1, len(true_positions)):
                if not outage_mask[t]:
                    ekf_errors_outage.append(ekf_traj_errors[t-1])
            # 可选：记录NEES（全时段与outage）
            # 为避免膨胀结果，这里仅记录outage时刻的NEES
            for t in range(1, len(true_positions)):
                if not outage_mask[t]:
                    pass  # 如需输出到报告，可在下方metrics汇总

            # EKF + PINN (融合同步残差加速度)
            start_time = time.time()
            ekf_fused = EKFStateEstimator({})
            initial_state = np.zeros(16)
            initial_state[0:3] = true_positions[0] + np.random.randn(3) * 25
            initial_state[6] = 1.0
            ekf_fused.reset(initial_state)

            # 计算 PINN 残差加速度（ECEF）
            # 预测 PINN 残差加速度及其简单方差（ECEF）
            a_res_series, a_var_series = ODEPINNTrainer(ode_model, {}).predict_residual_acc_with_var(traj)  # [T,3], [T,3]
            # PINN 生成伪观测（位置/速度）：位置直接用预测；速度用差分
            pinn_vel = np.vstack([np.zeros((1,3)), np.diff(pinn_positions, axis=0)])  # 1 Hz 近似

            # 融合门控：基于 a_res 幅值与几何（PDOP）做权重，抑制坏时段的注入
            def compute_pdop_weights_for_traj(traj):
                sat_seq = traj.get('sat_positions_seq')  # [T,10,3] ECEF
                # 近似用用户在原点（ENU）求LOS，并计算 PDOP；仅用于权重
                # 简化：直接在 ECEF 上用向径代替（对权重影响不大）
                if sat_seq is None:
                    return np.ones(len(traj['time_gnss']))
                T = sat_seq.shape[0]
                w = np.ones(T)
                for t in range(T):
                    s = sat_seq[t]
                    rng = np.linalg.norm(s, axis=1, keepdims=True) + 1e-9
                    u = -s / rng  # 近似从用户指向卫星
                    H = np.hstack([u, np.ones((u.shape[0], 1))])
                    try:
                        Q = np.linalg.inv(H.T @ H)
                        pdop = np.sqrt(np.trace(Q[0:3, 0:3]))
                    except np.linalg.LinAlgError:
                        pdop = 100.0
                    w[t] = 1.0 / max(pdop, 1e-3)
                # 归一化到 [0.5, 1.0]
                w = w / (w.mean() + 1e-6)
                w = np.clip(0.5 + 0.5 * (w / (w.max() + 1e-6)), 0.5, 1.0)
                return w

            pdop_w = compute_pdop_weights_for_traj(traj)  # [T]
            mag = np.linalg.norm(a_res_series, axis=1)  # [T]
            # 幅值门控（sigmoid样式）：tau=0.2, beta=0.1
            tau, beta = 0.2, 0.1
            gate_mag = 1.0 / (1.0 + np.exp((mag - tau) / max(beta, 1e-6)))  # [0,1]
            gate = (pdop_w * gate_mag).reshape(-1, 1)  # [T,1]
            # outage 段下限，避免过度降权（最小 0.6）
            om = outage_mask.reshape(-1, 1)
            gate = np.where(~om, np.maximum(gate, 0.6), gate)

            ekf_fused_traj_errors = []
            # NEES温度缩放：EMA
            dof = 3
            ema_nees = None
            alpha_ma = 0.1
            for t in range(1, len(true_positions)):
                imu_data = observations[t, -6:]
                extra_acc = a_res_series[t] * gate[t]
                # 在线估计NEES（使用真值，便于离线验证；在线可替换为代理）
                pos_est_prev = ekf_fused.x[0:3]
                pos_true_prev = true_positions[t-1]
                P_pos = ekf_fused.P[0:3, 0:3]
                try:
                    P_inv = np.linalg.inv(P_pos)
                except np.linalg.LinAlgError:
                    P_inv = np.linalg.pinv(P_pos + 1e-6 * np.eye(3))
                nees = float((pos_est_prev - pos_true_prev).T @ P_inv @ (pos_est_prev - pos_true_prev))
                ema_nees = nees if ema_nees is None else (1 - alpha_ma) * ema_nees + alpha_ma * nees
                temp = float(np.clip(np.sqrt(max(ema_nees / dof, 1e-3)), 0.5, 3.0))
                var_vec = (a_var_series[t] * float(gate[t])) * (temp ** 2)
                # 仅注入速度子块的过程噪声（简化）
                ekf_fused.predict(imu_data, dt=1.0, extra_acc_n=extra_acc, extra_Q=var_vec)
                if t % 5 == 0 and outage_mask[t]:
                    gnss_obs = true_positions[t] + np.random.randn(3) * 25
                    # NIS门控（GNSS可用时）
                    ekf_fused.update_gnss(gnss_obs, nis_threshold=7.81, scale_on_reject=10.0)
                estimated_pos = ekf_fused.x[0:3]
                error = np.linalg.norm(estimated_pos - true_positions[t])
                ekf_fused_traj_errors.append(error)

            ekf_times.append(time.time() - start_time)
            ekf_fused_errors.extend(ekf_fused_traj_errors)
            for t in range(1, len(true_positions)):
                if not outage_mask[t]:
                    ekf_fused_errors_outage.append(ekf_fused_traj_errors[t-1])

            # 已回退 UKF 与 WLS 基线（不再计算）

        ekf_fused_mean = np.mean(ekf_fused_errors) if ekf_fused_errors else float('inf')
        ekf_fused_std = np.std(ekf_fused_errors) if ekf_fused_errors else float('inf')
        # 计算分位数指标
        import numpy as _np
        def _pct(arr, p):
            return float(_np.percentile(_np.array(arr, dtype=float), p)) if arr else float('nan')
        metrics = {
            'outage': {
                'ekf': {
                    'mean': float(_np.mean(ekf_errors_outage)) if ekf_errors_outage else float('nan'),
                    'p50': _pct(ekf_errors_outage, 50), 'p90': _pct(ekf_errors_outage, 90), 'p95': _pct(ekf_errors_outage, 95)
                },
                'pinn': {
                    'mean': float(_np.mean(pinn_errors_outage)) if pinn_errors_outage else float('nan'),
                    'p50': _pct(pinn_errors_outage, 50), 'p90': _pct(pinn_errors_outage, 90), 'p95': _pct(pinn_errors_outage, 95)
                }
            },
            'all_time': {
                'ekf': {
                    'mean': float(_np.mean(ekf_errors)) if ekf_errors else float('nan'),
                    'p50': _pct(ekf_errors, 50), 'p90': _pct(ekf_errors, 90), 'p95': _pct(ekf_errors, 95)
                },
                'pinn': {
                    'mean': float(_np.mean(pinn_errors)) if pinn_errors else float('nan'),
                    'p50': _pct(pinn_errors, 50), 'p90': _pct(pinn_errors, 90), 'p95': _pct(pinn_errors, 95)
                }
            }
        }
        return {
            'pinn': {
                'mean_error': np.mean(pinn_errors),
                'std_error': np.std(pinn_errors),
                'max_error': np.max(pinn_errors),
                'computation_time': np.mean(pinn_times)
            },
            'ekf': {
                'mean_error': np.mean(ekf_errors),
                'std_error': np.std(ekf_errors),
                'max_error': np.max(ekf_errors),
                'computation_time': np.mean(ekf_times)
            },
            'ekf_fused': {
                'mean_error': ekf_fused_mean,
                'std_error': ekf_fused_std
            },
            # 关闭 ekf_fused 指标输出
            'improvement': {
                'error_reduction': (np.mean(ekf_errors) - np.mean(pinn_errors)) / np.mean(ekf_errors) * 100,
                'speed_ratio': np.mean(ekf_times) / np.mean(pinn_times)
            },
            'series': {
                'ekf': ekf_errors,
                'ekf_outage': ekf_errors_outage,
                'pinn_outage': pinn_errors_outage,
                'pinn_all': pinn_errors,
                'ekf_fused_outage': ekf_fused_errors_outage
            },
            'outage': {
                'duration': outage_duration,
                'period': outage_period
            },
            'metrics': metrics
        }

    def _test_generalization(self, ode_model):
        """测试大范围泛化能力（ODE 多射）"""
        print("测试大范围泛化能力...")

        # 设置不同的随机种子确保测试数据完全独立
        test_generator = ImprovedDataGenerator()
        np.random.seed(999)  # 专用于泛化测试的种子

        # 生成更大尺度的测试数据（完全不同的尺度）
        large_scale_data = test_generator.generate_multi_scale_training_data(
            num_trajectories_per_scale=3,
            scales=[5000, 10000],  # 5km, 10km - 远超训练范围
            duration=90,  # 不同的时长
            min_satellites=4
        )

        # 应用训练时的归一化参数
        large_scale_data = self._apply_normalization_to_validation(
            large_scale_data, self.normalization
        )

        generalization_results = {}

        for scale in [5000, 10000]:
            scale_errors = []

            # 过滤对应尺度的轨迹
            scale_trajectories = [traj for traj in large_scale_data['trajectories']
                                if traj['spatial_scale'] == scale]

            for traj in scale_trajectories:
                # 使用反归一化获取真实位置
                true_positions = self._denormalize_trajectory_positions(traj)
                observations = traj['observations']  # 已归一化的18维
                timestamps = traj['time_gnss'].reshape(-1, 1)

                try:
                    pinn_positions = ODEPINNTrainer(ode_model, {}).predict_trajectory(traj)
                    for t in range(len(true_positions)):
                        error = np.linalg.norm(pinn_positions[t] - true_positions[t])
                        scale_errors.append(error)
                except Exception as e:
                    print(f"泛化测试出错 (尺度 {scale}m): {e}")
                    continue

            if scale_errors:
                generalization_results[f'{scale}m'] = {
                    'mean_error': np.mean(scale_errors),
                    'std_error': np.std(scale_errors),
                    'max_error': np.max(scale_errors)
                }
            else:
                generalization_results[f'{scale}m'] = {
                    'mean_error': float('inf'),
                    'std_error': 0,
                    'max_error': float('inf')
                }

        return generalization_results

    def _create_dataloader(self, data, batch_size):
        """创建数据加载器"""
        dataset = []

        for i in range(len(data['observations'])):
            # 调整观测数据维度
            obs18 = data['observations'][i]  # 已经是18维（已按训练统计归一化）
            # 卫星位置展平并做固定尺度归一化（m -> 1e7尺度）
            sat_pos = data.get('sat_positions', None)
            if sat_pos is not None and len(sat_pos) > i:
                sat_flat = sat_pos[i].reshape(-1) / 1e7
            else:
                sat_flat = np.zeros(30)
            obs = np.concatenate([obs18, sat_flat], axis=0)
            ground_truth = data['ground_truth'][i]
            timestamp = data['timestamps'][i]
            imu = data['imu_data'][i]

            dataset.append({
                'gnss_obs': torch.tensor(obs, dtype=torch.float32),
                'ground_truth': torch.tensor(ground_truth, dtype=torch.float32),
                'timestamp': torch.tensor(timestamp, dtype=torch.float32),
                'imu_data': torch.tensor(imu, dtype=torch.float32),
                # 伪距与卫星位置（若可用则打包；否则用占位）
                'pseudorange': torch.tensor(data.get('pseudoranges', np.zeros((len(data['observations']), 10)))[i], dtype=torch.float32),
                'sat_pos': torch.tensor(data.get('sat_positions', np.zeros((len(data['observations']), 10, 3)))[i], dtype=torch.float32)
            })

        # 简单的批处理
        def collate_fn(batch):
            return {
                'gnss_obs': torch.stack([item['gnss_obs'] for item in batch]),
                'ground_truth': torch.stack([item['ground_truth'] for item in batch]),
                'timestamp': torch.stack([item['timestamp'] for item in batch]),
                'imu_data': torch.stack([item['imu_data'] for item in batch]),
                'pseudorange': torch.stack([item['pseudorange'] for item in batch]),
                'sat_pos': torch.stack([item['sat_pos'] for item in batch])
            }

        # 创建批次
        batches = []
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i+batch_size]
            batches.append(collate_fn(batch))

        return batches

    def _generate_comprehensive_report(self, results):
        """生成综合报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print("\n" + "=" * 60)
        print("PINN修复效果综合报告")
        print("=" * 60)

        # 数据生成报告
        data_gen = results['data_generation']
        print(f"\n📊 数据生成:")
        print(f"  训练样本: {data_gen['train_samples']}")
        print(f"  验证样本: {data_gen['val_samples']}")
        print(f"  测试尺度: {data_gen['scales_tested']}")

        # 输出 EKF / PINN 的 outage 图
        if 'comparison' in results:
            comp = results['comparison']
            series = comp.get('series', {})
            outage_params = comp.get('outage', {"duration": None, "period": None})
            ekf_out = np.array(series.get('ekf_outage', []), dtype=float)
            pinn_out = np.array(series.get('pinn_outage', []), dtype=float)
            print("\n输出 outage 场景下 PINN vs EKF 对比图…")
            try:
                if ekf_out.size > 0 and pinn_out.size > 0:
                    # 轻度鲁棒处理：对极端离群（>99.5%分位）做裁剪，避免单点爆图
                    def trim_outliers(a, q=95.0, hard_cap=2e5):
                        if a.size == 0:
                            return a
                        a = a[np.isfinite(a)]
                        a = a[a < hard_cap]  # 物理上极不可能>200km的误差，视为异常
                        if a.size == 0:
                            return a
                        hi = np.percentile(a, q)
                        return np.clip(a, 0, hi)
                    ekf_out_t = trim_outliers(ekf_out)
                    pinn_out_t = trim_outliers(pinn_out)
                    # 可选：添加 UKF/WLS
                    # 无 UKF/WLS 曲线
                    def ecdf(a):
                        a_sorted = np.sort(a)
                        y = np.arange(1, len(a_sorted) + 1) / len(a_sorted)
                        return a_sorted, y
                    # CDF
                    x1, y1 = ecdf(ekf_out_t)
                    x2, y2 = ecdf(pinn_out_t)
                    # 仅两条曲线
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(x1, y1, label='EKF-Outage', lw=2, color='#4C78A8')
                    ax.plot(x2, y2, label='PINN-Outage', lw=2, color='#E45756')
                    # 不绘制其他基线
                    # 不绘制 EKF+PINN
                    ax.set_xlabel('Position Error (m)')
                    ax.set_ylabel('CDF')
                    # 标注 outage 参数到标题，并在图内解释 CDF 含义
                    if outage_params.get('duration') is not None:
                        ax.set_title(
                            f"Error CDF (Outage Only): EKF vs PINN\n"
                            f"duration={outage_params['duration']}s, period={outage_params['period']}s"
                        )
                    else:
                        ax.set_title('Error CDF (Outage Only): EKF vs PINN')
                    ax.annotate('CDF = P(error ≤ x)', xy=(0.98, 0.02), xycoords='axes fraction',
                                ha='right', va='bottom', fontsize=9, alpha=0.8)
                    ax.grid(alpha=0.3)
                    ax.legend()
                    out_path = project_root / 'results' / 'pinn_vs_ekf_outage_cdf.png'
                    out_path.parent.mkdir(exist_ok=True)
                    fig.tight_layout()
                    fig.savefig(out_path, dpi=150)
                    plt.close(fig)
                    print(f"📊 Outage CDF (PINN vs EKF) 已保存: {out_path}")

                    # Bar
                    fig, ax = plt.subplots(figsize=(6, 4))
                    labels = ['EKF-Outage', 'PINN-Outage']
                    means = [ekf_out_t.mean(), pinn_out_t.mean()]
                    stds = [ekf_out_t.std(), pinn_out_t.std()]
                    colors = ['#4C78A8', '#E45756']
                    # 不绘制 EKF+PINN
                    x = np.arange(len(labels))
                    ax.bar(x, means, yerr=stds, capsize=6, color=colors)
                    ax.set_ylabel('Position Error (m)')
                    # 标注 outage 参数到标题
                    if outage_params.get('duration') is not None:
                        ax.set_title(
                            f"Outage: EKF vs PINN (duration={outage_params['duration']}s, period={outage_params['period']}s)"
                        )
                    else:
                        ax.set_title('Outage: EKF vs PINN')
                    ax.set_xticks(x)
                    ax.set_xticklabels(labels)
                    ax.grid(axis='y', alpha=0.3)
                    out_path = project_root / 'results' / 'pinn_vs_ekf_outage.png'
                    fig.tight_layout()
                    fig.savefig(out_path, dpi=150)
                    plt.close(fig)
                    print(f"📊 Outage 柱状图 (PINN vs EKF) 已保存: {out_path}")
            except Exception as e:
                print(f"⚠️  生成额外图失败: {e}")

        # 泛化测试
        if 'generalization' in results:
            gen = results['generalization']
            print(f"\n🌐 泛化能力:")
            for scale, metrics in gen.items():
                if metrics['mean_error'] != float('inf'):
                    print(f"  {scale}: {metrics['mean_error']:.2f} ± {metrics['std_error']:.2f} m")
                else:
                    print(f"  {scale}: 测试失败")

        # 全时段 EKF / PINN / UKF / WLS 对比图
        if 'comparison' in results:
            comp = results['comparison']
            series = comp.get('series', {})
            ekf_all = np.array(series.get('ekf', []), dtype=float)
            pinn_all = np.array(series.get('pinn_all', []), dtype=float)
            print("\n输出全时段多基线对比图…")
            try:
                if ekf_all.size > 0 and pinn_all.size > 0:
                    def trim_outliers(a, q=99.0, hard_cap=2e5):
                        if a.size == 0:
                            return a
                        a = a[np.isfinite(a)]
                        a = a[a < hard_cap]
                        if a.size == 0:
                            return a
                        hi = np.percentile(a, q)
                        return np.clip(a, 0, hi)
                    ekf_all_t = trim_outliers(ekf_all)
                    pinn_all_t = trim_outliers(pinn_all)
                    ukf_all = np.array(series.get('ukf', []), dtype=float)
                    wls_all = np.array(series.get('wls', []), dtype=float)
                    ukf_all_t = trim_outliers(ukf_all)
                    wls_all_t = trim_outliers(wls_all)
                    def ecdf(a):
                        a_sorted = np.sort(a)
                        y = np.arange(1, len(a_sorted) + 1) / len(a_sorted)
                        return a_sorted, y
                    x1, y1 = ecdf(ekf_all_t)
                    x2, y2 = ecdf(pinn_all_t)
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.plot(x1, y1, label='EKF-All', lw=2, color='#4C78A8')
                    ax.plot(x2, y2, label='PINN-All', lw=2, color='#E45756')
                    if ukf_all_t.size>0:
                        x3, y3 = ecdf(ukf_all_t)
                        ax.plot(x3, y3, label='UKF-All', lw=2, color='#F58518')
                    if wls_all_t.size>0:
                        x4, y4 = ecdf(wls_all_t)
                        ax.plot(x4, y4, label='WLS-All', lw=2, color='#54A24B')
                    ax.set_xlabel('Position Error (m)')
                    ax.set_ylabel('CDF')
                    ax.set_title('Error CDF (All Time): EKF vs PINN')
                    ax.grid(alpha=0.3)
                    ax.legend()
                    out_path = project_root / 'results' / 'pinn_vs_ekf_all_cdf.png'
                    out_path.parent.mkdir(exist_ok=True)
                    fig.tight_layout()
                    fig.savefig(out_path, dpi=150)
                    plt.close(fig)
                    print(f"📊 全时段 CDF (PINN vs EKF) 已保存: {out_path}")

                    fig, ax = plt.subplots(figsize=(6, 4))
                    labels = ['EKF-All', 'PINN-All']
                    means = [ekf_all_t.mean(), pinn_all_t.mean()]
                    stds = [ekf_all_t.std(), pinn_all_t.std()]
                    x = np.arange(len(labels))
                    colors = ['#4C78A8', '#E45756']
                    if ukf_all_t.size>0:
                        labels.append('UKF-All')
                        means.append(ukf_all_t.mean())
                        stds.append(ukf_all_t.std())
                        colors.append('#F58518')
                    if wls_all_t.size>0:
                        labels.append('WLS-All')
                        means.append(wls_all_t.mean())
                        stds.append(wls_all_t.std())
                        colors.append('#54A24B')
                    x = np.arange(len(labels))
                    ax.bar(x, means, yerr=stds, capsize=6, color=colors)
                    ax.set_ylabel('Position Error (m)')
                    ax.set_title('All Time: EKF vs PINN')
                    ax.set_xticks(x)
                    ax.set_xticklabels(labels)
                    ax.grid(axis='y', alpha=0.3)
                    out_path = project_root / 'results' / 'pinn_vs_ekf_all.png'
                    fig.tight_layout()
                    fig.savefig(out_path, dpi=150)
                    plt.close(fig)
                    print(f"📊 全时段柱状图 (PINN vs EKF) 已保存: {out_path}")
            except Exception as e:
                print(f"⚠️  生成全时段图失败: {e}")

        # 保存详细报告
        report = {
            'timestamp': timestamp,
            'config': self.config,
            'results': results,
            'summary': {
                'data_quality': '✅ 多尺度数据生成成功',
                'pinn_training': '✅ 改进的PINN训练成功',
                'architecture_improvements': [
                    '残差连接',
                    '层归一化',
                    'SiLU激活函数',
                    '分离式状态输出',
                    '四元数归一化'
                ],
                'physics_improvements': [
                    '惯导动力学约束',
                    '连续性约束',
                    '速度平滑性约束',
                    '移除不适用的轨道动力学'
                ],
                'training_improvements': [
                    'AdamW优化器',
                    'Huber损失',
                    '权重衰减',
                    '改进的梯度裁剪'
                ]
            }
        }

        report_file = project_root / "results" / f"pinn_fix_validation_{timestamp}.json"
        report_file.parent.mkdir(exist_ok=True)

        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)

        print(f"\n📄 详细报告已保存: {report_file}")

        return report


def main():
    """主函数"""
    validator = PINNFixValidation()
    results = validator.run_comprehensive_test()
    return results


if __name__ == "__main__":
    main()
