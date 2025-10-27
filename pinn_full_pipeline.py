"""
PINN完整流程脚本：从数据生成到训练到推理
===============================================

本脚本演示了PINN（Physics-Informed Neural Networks）在LEO卫星导航中的完整应用流程：
1. 数据准备和预处理
2. PINN模型初始化
3. 训练过程
4. 推理和结果评估

主要功能：
- 使用ODE-PINN模型学习残差加速度
- 基于物理约束的多窗口训练
- 伪距观测的几何损失优化
- 轨迹预测和精度评估
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
import json
import time
from typing import Dict, List, Tuple
from scipy import signal

# 配置matplotlib中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 导入项目模块
from leo_nav_pinn.src.pinn_models.ode_pinn import ODEPINNModel, ODEPINNTrainer
from leo_nav_pinn.src.utils.data_loader import SimulationDataGenerator
from leo_nav_pinn.src.utils.coordinate_systems import ENUCoordinateSystem, CoordinateSystem
from leo_nav_pinn.src.utils.physics_utils import GravityModel


class PINNPipeline:
    """PINN完整流程管理类"""

    def __init__(self, config: Dict):
        """
        初始化PINN流程

        Args:
            config: 配置字典，包含训练参数、模型参数等
        """
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        print(f"使用设备: {self.device}")

        # 设置输出目录
        self.output_dir = Path(config.get('output_dir', 'output/pinn_results'))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化模型
        self.model = None
        self.trainer = None
        self.training_history = None

    def step1_data_preparation(self) -> List[Dict]:
        """
        步骤1：数据准备和预处理

        功能：
        - 生成仿真的GNSS/IMU数据
        - 创建卫星轨道数据
        - 数据格式转换和归一化

        Returns:
            List[Dict]: 处理后的轨迹数据列表
        """
        print("\n" + "="*50)
        print("步骤1：数据准备和预处理")
        print("="*50)

        # 配置数据生成参数
        data_config = self.config.get('data', {})

        # 创建数据生成器
        generator = SimulationDataGenerator({
            'sampling_rate_gnss': data_config.get('gnss_rate', 1.0),  # GNSS采样率1Hz
            'sampling_rate_imu': data_config.get('imu_rate', 100.0),  # IMU采样率100Hz
            'duration_hours': data_config.get('duration_hours', 0.5),  # 数据时长30分钟
            'noise_level': data_config.get('noise_level', 0.1),  # 噪声水平
        })

        print("正在生成仿真轨迹数据...")
        # 生成多条轨迹用于训练
        trajectories = []
        num_trajectories = data_config.get('num_trajectories', 3)

        for i in range(num_trajectories):
            print(f"  生成轨迹 {i+1}/{num_trajectories}")

            # 生成基础轨迹数据
            traj_data = generator.generate_trajectory()

            # 转换为PINN模型所需格式
            formatted_traj = self._format_trajectory_data(traj_data, i)
            trajectories.append(formatted_traj)

        # 保存原始数据
        data_file = self.output_dir / 'raw_trajectories.json'
        with open(data_file, 'w') as f:
            json.dump({
                'config': data_config,
                'num_trajectories': len(trajectories),
                'data_info': f"Generated {len(trajectories)} trajectories"
            }, f, indent=2)

        print(f"✓ 数据准备完成，共生成 {len(trajectories)} 条轨迹")
        print(f"  - GNSS采样率: {data_config.get('gnss_rate', 1.0)} Hz")
        print(f"  - IMU采样率: {data_config.get('imu_rate', 100.0)} Hz")
        print(f"  - 轨迹时长: {data_config.get('duration_hours', 0.5)} 小时")

        return trajectories

    def _format_trajectory_data(self, raw_data: Dict, traj_id: int) -> Dict:
        """
        将原始轨迹数据转换为PINN模型所需格式

        Args:
            raw_data: 原始轨迹数据
            traj_id: 轨迹ID

        Returns:
            Dict: 格式化后的轨迹数据
        """
        # 提取状态数据
        states = raw_data['states']  # [T, 9] (x,y,z,vx,vy,vz,roll,pitch,yaw)

        # 模拟ECEF坐标系位置（假设在地面附近）
        earth_radius = 6371000  # 地球半径（米）
        positions_ecef = np.zeros((len(states), 3))
        positions_ecef[:, 0] = earth_radius + states[:, 0]  # X坐标
        positions_ecef[:, 1] = states[:, 1]  # Y坐标
        positions_ecef[:, 2] = earth_radius + states[:, 2]  # Z坐标

        # 生成模拟的卫星位置（10颗卫星）
        num_sats = 10
        sat_positions = self._generate_satellite_positions(
            raw_data['timestamps_gnss'], num_sats
        )

        # 生成伪距观测（基于几何距离加噪声）
        observations = self._generate_pseudorange_observations(
            positions_ecef, sat_positions
        )

        # 创建格式化的轨迹字典
        formatted_traj = {
            'trajectory_id': traj_id,
            'time_gnss': raw_data['timestamps_gnss'],  # GNSS时间戳
            'positions': positions_ecef,  # ECEF位置 [T, 3]
            'imu_data': raw_data['imu_data'],  # IMU数据 [T_imu, 6]
            'observations': observations,  # 伪距观测 [T, num_sats]
            'sat_positions_seq': sat_positions,  # 卫星位置序列 [T, num_sats, 3]
        }

        return formatted_traj

    def _generate_satellite_positions(self, timestamps: np.ndarray, num_sats: int) -> np.ndarray:
        """
        生成模拟的卫星位置序列

        Args:
            timestamps: 时间戳数组
            num_sats: 卫星数量

        Returns:
            np.ndarray: 卫星位置 [T, num_sats, 3] (ECEF坐标)
        """
        # LEO卫星轨道参数
        orbit_altitude = 550e3  # 550km高度
        earth_radius = 6371e3
        orbit_radius = earth_radius + orbit_altitude

        # 创建卫星位置数组
        sat_positions = np.zeros((len(timestamps), num_sats, 3))

        for sat_idx in range(num_sats):
            # 每颗卫星不同的轨道相位
            phase_offset = sat_idx * 2 * np.pi / num_sats
            inclination = np.radians(53)  # Starlink类似轨道倾角

            for t_idx, t in enumerate(timestamps):
                # 简化的圆形轨道模型
                orbital_period = 90 * 60  # 90分钟轨道周期
                angle = 2 * np.pi * t / orbital_period + phase_offset

                # 计算卫星位置（简化模型）
                x = orbit_radius * np.cos(angle)
                y = orbit_radius * np.sin(angle) * np.cos(inclination)
                z = orbit_radius * np.sin(angle) * np.sin(inclination)

                sat_positions[t_idx, sat_idx] = [x, y, z]

        return sat_positions

    def _generate_pseudorange_observations(self, user_pos: np.ndarray, sat_pos: np.ndarray) -> np.ndarray:
        """
        基于几何距离生成伪距观测

        Args:
            user_pos: 用户位置 [T, 3]
            sat_pos: 卫星位置 [T, num_sats, 3]

        Returns:
            np.ndarray: 伪距观测 [T, num_sats]
        """
        T, num_sats, _ = sat_pos.shape
        observations = np.zeros((T, num_sats))

        # 模拟接收机钟差
        clock_bias = 1000.0  # 1000米等效钟差

        for t in range(T):
            for s in range(num_sats):
                # 计算几何距离
                distance = np.linalg.norm(sat_pos[t, s] - user_pos[t])

                # 添加钟差和噪声
                noise = np.random.normal(0, 3.0)  # 3米噪声
                observations[t, s] = distance + clock_bias + noise

        return observations

    def step2_model_initialization(self):
        """
        步骤2：PINN模型初始化

        功能：
        - 创建ODE-PINN模型
        - 配置网络架构和物理约束
        - 初始化训练器
        """
        print("\n" + "="*50)
        print("步骤2：PINN模型初始化")
        print("="*50)

        # 模型配置
        model_config = self.config.get('model', {})

        # 创建PINN模型
        pinn_config = {
            'fourier_k': model_config.get('fourier_k', 4),  # Fourier特征维度
            'hidden_dim': model_config.get('hidden_dim', 64),  # 隐藏层维度
            'predict_var_head': model_config.get('predict_var_head', False),  # 是否预测方差
            'geometry_delta': model_config.get('geometry_delta', 50.0),  # Huber损失参数
            'geometry_scale': model_config.get('geometry_scale', 1.0),  # 几何损失缩放
            'physics': {
                'use_sagnac': model_config.get('use_sagnac', False),  # 是否使用Sagnac改正
                'rate_weight': model_config.get('rate_weight', 0.0),  # 伪距率权重
            }
        }

        self.model = ODEPINNModel(pinn_config)
        print(f"✓ PINN模型创建完成")


        # 创建训练器
        trainer_config = {
            'device': str(self.device),
            'learning_rate': self.config.get('training', {}).get('learning_rate', 1e-3),
            'window': self.config.get('training', {}).get('window_size', 16),  # 窗口大小
            'inner_steps': self.config.get('training', {}).get('inner_steps', 3),  # 内循环步数
            'inner_lr': self.config.get('training', {}).get('inner_lr', 1e-2),  # 内循环学习率
            'continuity_weight': self.config.get('training', {}).get('continuity_weight', 1.0),
            'bd_reg_weight': self.config.get('training', {}).get('bd_reg_weight', 1e-4),
            'use_pdop_weights': self.config.get('training', {}).get('use_pdop_weights', True),
            'physics': pinn_config['physics']
        }

        self.trainer = ODEPINNTrainer(self.model, trainer_config)
        print(f"✓ 训练器初始化完成")


        # 打印模型参数数量
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  - 总参数数量: {total_params:,}")
        print(f"  - 可训练参数: {trainable_params:,}")

    def step3_model_training(self, trajectories: List[Dict]):
        """
        步骤3：模型训练

        功能：
        - 执行多轮次训练
        - 监控损失变化
        - 保存训练历史

        Args:
            trajectories: 训练轨迹数据
        """
        print("\n" + "="*50)
        print("步骤3：模型训练")
        print("="*50)

        if self.trainer is None:
            raise ValueError("训练器未初始化，请先执行step2_model_initialization()")

        # 训练配置
        training_config = self.config.get('training', {})
        epochs = training_config.get('epochs', 20)
        use_lbfgs_refine = training_config.get('use_lbfgs_refine', True)

        print(f"开始训练，共 {epochs} 轮次")
        print(f"训练轨迹数量: {len(trajectories)}")

        # 记录训练开始时间
        start_time = time.time()

        # 执行训练
        print("\n执行Adam优化训练...")
        self.training_history = self.trainer.train_on_trajectories(
            trajectories, epochs=epochs
        )

        # 可选：LBFGS精细调优
        if use_lbfgs_refine:
            print("\n执行LBFGS精细调优...")
            lbfgs_iters = training_config.get('lbfgs_iters', 10)
            self.trainer.refine_lbfgs(
                trajectories,
                iters=lbfgs_iters,
                sample_windows=training_config.get('lbfgs_sample_windows', 5)
            )
            print(f"✓ LBFGS优化完成 ({lbfgs_iters} 次迭代)")

        # 计算训练时间
        training_time = time.time() - start_time

        print(f"\n 训练完成！")
        print(f"  - 总训练时间: {training_time:.2f} 秒")
        print(f"  - 最终损失: {self.training_history['loss'][-1]:.6f}")

        # 保存训练历史
        history_file = self.output_dir / 'training_history.json'
        with open(history_file, 'w') as f:
            json.dump({
                'loss': self.training_history['loss'],
                'epochs': epochs,
                'training_time': training_time,
                'config': training_config
            }, f, indent=2)

        # 保存模型
        model_file = self.output_dir / 'pinn_model.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'training_history': self.training_history
        }, model_file)
        print(f"  - 模型已保存: {model_file}")

    def step4_inference_and_evaluation(self, trajectories: List[Dict]):
        """
        步骤4：推理和结果评估

        功能：
        - 轨迹预测
        - 残差加速度推理
        - 精度评估和可视化

        Args:
            trajectories: 测试轨迹数据
        """
        print("\n" + "="*50)
        print("步骤4：推理和结果评估")
        print("="*50)

        if self.trainer is None:
            raise ValueError("训练器未初始化，请先完成训练")

        # 对每条轨迹进行推理
        results = {}

        for i, traj in enumerate(trajectories):
            print(f"\n处理轨迹 {i+1}/{len(trajectories)}")

            # 1. 轨迹预测
            print("  执行轨迹预测...")
            pred_positions = self.trainer.predict_trajectory(traj)

            # 2. 残差加速度推理
            print("  推理残差加速度...")
            pred_accel, pred_var = self.trainer.predict_residual_acc_with_var(traj)

            # 3. 计算评估指标
            true_positions = traj['positions']  # ECEF坐标
            position_errors = np.linalg.norm(pred_positions - true_positions, axis=1)

            # 统计指标
            rmse = np.sqrt(np.mean(position_errors**2))
            mae = np.mean(position_errors)
            max_error = np.max(position_errors)

            results[f'trajectory_{i}'] = {
                'position_errors': position_errors.tolist(),
                'rmse': float(rmse),
                'mae': float(mae),
                'max_error': float(max_error),
                'pred_positions': pred_positions.tolist(),
                'pred_accel': pred_accel.tolist(),
                'pred_var': pred_var.tolist()
            }

            print(f"    RMSE: {rmse:.2f} 米")
            print(f"    MAE: {mae:.2f} 米")
            print(f"    最大误差: {max_error:.2f} 米")

        # 计算总体统计
        all_rmse = [results[f'trajectory_{i}']['rmse'] for i in range(len(trajectories))]
        avg_rmse = np.mean(all_rmse)

        print(f"\n✓ 推理评估完成")
        print(f"  - 平均RMSE: {avg_rmse:.2f} 米")
        print(f"  - RMSE范围: {min(all_rmse):.2f} - {max(all_rmse):.2f} 米")

        # 保存结果
        results_file = self.output_dir / 'inference_results.json'
        with open(results_file, 'w') as f:
            json.dump({
                'summary': {
                    'num_trajectories': len(trajectories),
                    'average_rmse': float(avg_rmse),
                    'rmse_range': [float(min(all_rmse)), float(max(all_rmse))]
                },
                'detailed_results': results
            }, f, indent=2)

        return results

    def step5_visualization(self, trajectories: List[Dict], results: Dict):
        """
        步骤5：结果可视化（仅保留必要图表）

        功能（精简版）：
        - 训练损失收敛曲线
        - 轨迹预测对比（ENU平面）
        - 位置误差时间序列

        Args:
            trajectories: 轨迹数据
            results: 推理结果
        """
        print("\n" + "="*50)
        print("步骤5：结果可视化（精简）")
        print("="*50)

        # 仅生成必要图表
        self._create_basic_plots(trajectories, results)

        print(f"✓ 必要图表已保存至: {self.output_dir}")

    def _create_basic_plots(self, trajectories: List[Dict], results: Dict):
        """创建必要图表（训练损失、轨迹对比、误差时间序列）"""
        print("   生成必要图表...")

        # 仅保留三张关键图：采用3行1列布局
        fig, axes = plt.subplots(3, 1, figsize=(14, 14))
        fig.suptitle('PINN关键图表', fontsize=16, fontweight='bold')

        # 1. 训练损失曲线（增强版）
        if self.training_history is not None:
            loss_values = self.training_history['loss']
            epochs = range(1, len(loss_values) + 1)

            axes[0].plot(epochs, loss_values, 'b-', linewidth=2, marker='o', markersize=3)
            axes[0].set_title('训练损失收敛曲线', fontsize=14, fontweight='bold')
            axes[0].set_xlabel('训练轮次')
            axes[0].set_ylabel('损失值')
            axes[0].grid(True, alpha=0.3)
            axes[0].set_yscale('log')

            # 添加收敛趋势线
            if len(loss_values) > 5:
                z = np.polyfit(epochs[-10:], loss_values[-10:], 1)
                p = np.poly1d(z)
                axes[0].plot(epochs[-10:], p(epochs[-10:]), "r--", alpha=0.8, label='趋势线')
                axes[0].legend()

        # 2. 轨迹预测对比（增强版）
        if len(trajectories) > 0:
            traj_idx = 0
            true_pos = np.array(trajectories[traj_idx]['positions'])
            pred_pos = np.array(results[f'trajectory_{traj_idx}']['pred_positions'])

            # 转换为ENU坐标
            ref_ecef = true_pos[0]
            enu_sys = ENUCoordinateSystem(ref_ecef)
            true_enu = enu_sys.ecef_to_enu(true_pos)
            pred_enu = enu_sys.ecef_to_enu(pred_pos)

            # 绘制轨迹
            axes[1].plot(true_enu[:, 0], true_enu[:, 1], 'b-', label='真实轨迹', linewidth=2.5, alpha=0.85)
            axes[1].plot(pred_enu[:, 0], pred_enu[:, 1], 'r--', label='PINN预测', linewidth=2, alpha=0.9)

            # 标记起点和终点
            axes[1].plot(true_enu[0, 0], true_enu[0, 1], 'go', markersize=6, label='起点')
            axes[1].plot(true_enu[-1, 0], true_enu[-1, 1], 'rs', markersize=6, label='终点')

            axes[1].set_title('轨迹预测对比 (ENU坐标)', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('东向距离 (米)')
            axes[1].set_ylabel('北向距离 (米)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            axes[1].axis('equal')

        # 3. 位置误差时间序列（增强版）
        if len(trajectories) > 0:
            traj_idx = 0
            position_errors = np.array(results[f'trajectory_{traj_idx}']['position_errors'])
            time_gnss = trajectories[traj_idx]['time_gnss']

            axes[2].plot(time_gnss, position_errors, 'g-', linewidth=1.8, alpha=0.85)

            # 添加统计线
            mean_error = np.mean(position_errors)
            p95 = np.percentile(position_errors, 95)
            axes[2].axhline(mean_error, color='orange', linestyle='--', label=f'平均误差: {mean_error:.2f}m')
            axes[2].axhline(p95, color='red', linestyle='--', label=f'95%: {p95:.2f}m')

            axes[2].set_title('位置误差时间序列', fontsize=14, fontweight='bold')
            axes[2].set_xlabel('时间 (秒)')
            axes[2].set_ylabel('位置误差 (米)')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_file = self.output_dir / 'basic_analysis.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

    def _create_advanced_plots(self, trajectories: List[Dict], results: Dict):
        """创建高级分析图表"""
        print("   生成高级分析图表...")

        fig = plt.figure(figsize=(20, 15))
        fig.suptitle('PINN高级分析图表', fontsize=18, fontweight='bold')

        # 1. 3D轨迹可视化
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        if len(trajectories) > 0:
            traj_idx = 0
            true_pos = np.array(trajectories[traj_idx]['positions'])
            pred_pos = np.array(results[f'trajectory_{traj_idx}']['pred_positions'])

            ref_ecef = true_pos[0]
            enu_sys = ENUCoordinateSystem(ref_ecef)
            true_enu = enu_sys.ecef_to_enu(true_pos)
            pred_enu = enu_sys.ecef_to_enu(pred_pos)

            ax1.plot(true_enu[:, 0], true_enu[:, 1], true_enu[:, 2], 'b-',
                    linewidth=3, label='真实轨迹', alpha=0.8)
            ax1.plot(pred_enu[:, 0], pred_enu[:, 1], pred_enu[:, 2], 'r--',
                    linewidth=2, label='PINN预测', alpha=0.9)

            ax1.set_title('3D轨迹对比', fontsize=12, fontweight='bold')
            ax1.set_xlabel('东向 (m)')
            ax1.set_ylabel('北向 (m)')
            ax1.set_zlabel('高程 (m)')
            ax1.legend()

        # 2. 残差加速度分析
        ax2 = fig.add_subplot(2, 3, 2)
        if len(trajectories) > 0:
            traj_idx = 0
            pred_accel = np.array(results[f'trajectory_{traj_idx}']['pred_accel'])
            time_gnss = trajectories[traj_idx]['time_gnss']

            # 绘制三轴残差加速度
            ax2.plot(time_gnss, pred_accel[:, 0], 'r-', label='X轴', alpha=0.8)
            ax2.plot(time_gnss, pred_accel[:, 1], 'g-', label='Y轴', alpha=0.8)
            ax2.plot(time_gnss, pred_accel[:, 2], 'b-', label='Z轴', alpha=0.8)

            ax2.set_title('PINN学习的残差加速度', fontsize=12, fontweight='bold')
            ax2.set_xlabel('时间 (秒)')
            ax2.set_ylabel('残差加速度 (m/s²)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        # 3. 误差累积分布函数
        ax3 = fig.add_subplot(2, 3, 3)
        all_errors = []
        for i in range(len(trajectories)):
            errors = results[f'trajectory_{i}']['position_errors']
            all_errors.extend(errors)

        all_errors = np.array(all_errors)
        sorted_errors = np.sort(all_errors)
        p = np.arange(len(sorted_errors)) / float(len(sorted_errors))

        ax3.plot(sorted_errors, p * 100, 'b-', linewidth=2)
        ax3.axvline(np.percentile(all_errors, 50), color='red', linestyle='--',
                   label=f'50%: {np.percentile(all_errors, 50):.2f}m')
        ax3.axvline(np.percentile(all_errors, 95), color='orange', linestyle='--',
                   label=f'95%: {np.percentile(all_errors, 95):.2f}m')

        ax3.set_title('误差累积分布函数', fontsize=12, fontweight='bold')
        ax3.set_xlabel('位置误差 (米)')
        ax3.set_ylabel('累积概率 (%)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 不确定度分析
        ax4 = fig.add_subplot(2, 3, 4)
        if len(trajectories) > 0:
            traj_idx = 0
            pred_var = np.array(results[f'trajectory_{traj_idx}']['pred_var'])
            time_gnss = trajectories[traj_idx]['time_gnss']

            # 计算总不确定度
            total_uncertainty = np.sqrt(np.sum(pred_var, axis=1))

            ax4.plot(time_gnss, total_uncertainty, 'purple', linewidth=2, label='总不确定度')
            ax4.fill_between(time_gnss, 0, total_uncertainty, alpha=0.3, color='purple')

            ax4.set_title('PINN预测不确定度', fontsize=12, fontweight='bold')
            ax4.set_xlabel('时间 (秒)')
            ax4.set_ylabel('不确定度 (m)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        # 5. 轨迹间误差对比
        ax5 = fig.add_subplot(2, 3, 5)
        rmse_values = []
        traj_names = []
        for i in range(len(trajectories)):
            rmse = results[f'trajectory_{i}']['rmse']
            rmse_values.append(rmse)
            traj_names.append(f'轨迹{i+1}')

        bars = ax5.bar(traj_names, rmse_values, color='skyblue', alpha=0.8, edgecolor='black')
        ax5.axhline(np.mean(rmse_values), color='red', linestyle='--',
                   label=f'平均RMSE: {np.mean(rmse_values):.2f}m')

        # 在柱状图上添加数值标签
        for bar, rmse in zip(bars, rmse_values):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{rmse:.2f}m', ha='center', va='bottom')

        ax5.set_title('各轨迹RMSE对比', fontsize=12, fontweight='bold')
        ax5.set_ylabel('RMSE (米)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 6. 速度误差分析
        ax6 = fig.add_subplot(2, 3, 6)
        if len(trajectories) > 0:
            traj_idx = 0
            true_pos = np.array(trajectories[traj_idx]['positions'])
            pred_pos = np.array(results[f'trajectory_{traj_idx}']['pred_positions'])
            time_gnss = trajectories[traj_idx]['time_gnss']

            # 计算速度（数值微分）
            dt = np.diff(time_gnss)
            true_vel = np.diff(true_pos, axis=0) / dt[:, np.newaxis]
            pred_vel = np.diff(pred_pos, axis=0) / dt[:, np.newaxis]

            vel_errors = np.linalg.norm(pred_vel - true_vel, axis=1)

            ax6.plot(time_gnss[1:], vel_errors, 'orange', linewidth=2)
            ax6.set_title('速度误差分析', fontsize=12, fontweight='bold')
            ax6.set_xlabel('时间 (秒)')
            ax6.set_ylabel('速度误差 (m/s)')
            ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_file = self.output_dir / 'advanced_analysis.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

    def _create_statistical_plots(self, trajectories: List[Dict], results: Dict):
        """创建统计分析图表"""
        print("  📊 生成统计分析图表...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('PINN统计分析图表', fontsize=16, fontweight='bold')

        # 1. 误差箱线图
        all_traj_errors = []
        traj_labels = []
        for i in range(len(trajectories)):
            errors = results[f'trajectory_{i}']['position_errors']
            all_traj_errors.append(errors)
            traj_labels.append(f'轨迹{i+1}')

        box_plot = axes[0, 0].boxplot(all_traj_errors, labels=traj_labels, patch_artist=True)

        # 美化箱线图
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 'lightpink']
        for patch, color in zip(box_plot['boxes'], colors[:len(all_traj_errors)]):
            patch.set_facecolor(color)

        axes[0, 0].set_title('各轨迹误差分布箱线图', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('位置误差 (米)')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 误差热力图（时间-误差）
        if len(trajectories) > 0:
            traj_idx = 0
            position_errors = np.array(results[f'trajectory_{traj_idx}']['position_errors'])
            time_gnss = trajectories[traj_idx]['time_gnss']

            # 创建时间窗口的误差统计
            window_size = max(1, len(position_errors) // 20)
            windowed_errors = []
            time_windows = []

            for i in range(0, len(position_errors) - window_size, window_size):
                window_error = position_errors[i:i+window_size]
                windowed_errors.append([np.mean(window_error), np.std(window_error),
                                      np.min(window_error), np.max(window_error)])
                time_windows.append(time_gnss[i])

            windowed_errors = np.array(windowed_errors).T

            im = axes[0, 1].imshow(windowed_errors, aspect='auto', cmap='RdYlBu_r')
            axes[0, 1].set_title('误差统计热力图', fontsize=12, fontweight='bold')
            axes[0, 1].set_xlabel('时间窗口')
            axes[0, 1].set_ylabel('统计量')
            axes[0, 1].set_yticks([0, 1, 2, 3])
            axes[0, 1].set_yticklabels(['均值', '标准差', '最小值', '最大值'])
            plt.colorbar(im, ax=axes[0, 1], label='误差值 (米)')

        # 3. Q-Q图（正态性检验）
        all_errors = []
        for i in range(len(trajectories)):
            errors = results[f'trajectory_{i}']['position_errors']
            all_errors.extend(errors)

        all_errors = np.array(all_errors)
        sorted_errors = np.sort(all_errors)
        n = len(sorted_errors)
        theoretical_quantiles = np.random.normal(0, np.std(sorted_errors), n)
        theoretical_quantiles = np.sort(theoretical_quantiles)

        axes[0, 2].scatter(theoretical_quantiles, sorted_errors, alpha=0.6, s=20)

        # 添加理想线
        min_val = min(np.min(theoretical_quantiles), np.min(sorted_errors))
        max_val = max(np.max(theoretical_quantiles), np.max(sorted_errors))
        axes[0, 2].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)

        axes[0, 2].set_title('Q-Q图 (正态性检验)', fontsize=12, fontweight='bold')
        axes[0, 2].set_xlabel('理论分位数')
        axes[0, 2].set_ylabel('样本分位数')
        axes[0, 2].grid(True, alpha=0.3)

        # 4. 误差自相关分析
        if len(trajectories) > 0:
            traj_idx = 0
            position_errors = np.array(results[f'trajectory_{traj_idx}']['position_errors'])

            # 计算自相关
            max_lag = min(50, len(position_errors) // 4)
            lags = range(max_lag)
            autocorr = []

            for lag in lags:
                if lag == 0:
                    autocorr.append(1.0)
                else:
                    corr = np.corrcoef(position_errors[:-lag], position_errors[lag:])[0, 1]
                    autocorr.append(corr if not np.isnan(corr) else 0.0)

            axes[1, 0].plot(lags, autocorr, 'b-', linewidth=2)
            axes[1, 0].axhline(0, color='black', linestyle='-', alpha=0.3)
            axes[1, 0].axhline(0.2, color='red', linestyle='--', alpha=0.7, label='显著性阈值')
            axes[1, 0].axhline(-0.2, color='red', linestyle='--', alpha=0.7)

            axes[1, 0].set_title('误差自相关分析', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('滞后期')
            axes[1, 0].set_ylabel('自相关系数')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 5. 训练损失收敛性分析
        if self.training_history is not None:
            loss_values = self.training_history['loss']

            # 计算损失的移动平均
            window = min(5, len(loss_values) // 3)
            if window > 1:
                moving_avg = np.convolve(loss_values, np.ones(window)/window, mode='valid')
                epochs_ma = range(window-1, len(loss_values))
                axes[1, 1].plot(epochs_ma, moving_avg, 'orange', linewidth=2, label=f'{window}点移动平均')

            axes[1, 1].plot(range(len(loss_values)), loss_values, 'b-', alpha=0.7, label='原始损失')
            axes[1, 1].set_title('训练损失收敛性分析', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('轮次')
            axes[1, 1].set_ylabel('损失值')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        # 6. 精度指标雷达图
        if len(trajectories) > 0:
            # 计算多个精度指标
            all_errors = []
            for i in range(len(trajectories)):
                errors = results[f'trajectory_{i}']['position_errors']
                all_errors.extend(errors)

            all_errors = np.array(all_errors)

            metrics = {
                'RMSE': np.sqrt(np.mean(all_errors**2)),
                'MAE': np.mean(all_errors),
                'P95': np.percentile(all_errors, 95),
                'Max': np.max(all_errors),
                'Std': np.std(all_errors)
            }

            # 归一化指标（相对于各自的最大可接受值）
            max_acceptable = {'RMSE': 50, 'MAE': 30, 'P95': 100, 'Max': 200, 'Std': 40}
            normalized_metrics = {k: min(v / max_acceptable[k], 1.0) for k, v in metrics.items()}

            # 雷达图
            categories = list(normalized_metrics.keys())
            values = list(normalized_metrics.values())
            values += values[:1]  # 闭合图形

            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]

            ax_radar = fig.add_subplot(2, 3, 6, projection='polar')
            ax_radar.plot(angles, values, 'o-', linewidth=2, color='blue', alpha=0.7)
            ax_radar.fill(angles, values, alpha=0.25, color='blue')
            ax_radar.set_xticks(angles[:-1])
            ax_radar.set_xticklabels(categories)
            ax_radar.set_ylim(0, 1)
            ax_radar.set_title('精度指标雷达图\n(归一化)', fontsize=12, fontweight='bold', pad=20)

        plt.tight_layout()
        plot_file = self.output_dir / 'statistical_analysis.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

    def _create_professional_plots(self, trajectories: List[Dict], results: Dict):
        """创建专业分析图表"""
        print("  🎯 生成专业分析图表...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('PINN专业分析图表', fontsize=16, fontweight='bold')

        # 1. 伪距残差分析
        if len(trajectories) > 0:
            traj_idx = 0
            traj = trajectories[traj_idx]
            observations = traj['observations']  # [T, num_sats]
            sat_positions = traj['sat_positions_seq']  # [T, num_sats, 3]
            true_pos = traj['positions']  # [T, 3]

            # 计算理论伪距
            theoretical_pr = []
            for t in range(len(true_pos)):
                distances = []
                for s in range(observations.shape[1]):
                    dist = np.linalg.norm(sat_positions[t, s] - true_pos[t])
                    distances.append(dist)
                theoretical_pr.append(distances)

            theoretical_pr = np.array(theoretical_pr)

            # 计算伪距残差
            pr_residuals = observations - theoretical_pr

            # 绘制伪距残差
            time_gnss = traj['time_gnss']
            for sat_idx in range(min(4, pr_residuals.shape[1])):  # 只显示前4颗卫星
                axes[0, 0].plot(time_gnss, pr_residuals[:, sat_idx],
                              label=f'卫星{sat_idx+1}', alpha=0.8)

            axes[0, 0].set_title('伪距残差分析', fontsize=12, fontweight='bold')
            axes[0, 0].set_xlabel('时间 (秒)')
            axes[0, 0].set_ylabel('伪距残差 (米)')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # 2. 卫星几何分析（PDOP）
        if len(trajectories) > 0:
            traj_idx = 0
            sat_positions = trajectories[traj_idx]['sat_positions_seq']
            time_gnss = trajectories[traj_idx]['time_gnss']

            pdop_values = []
            for t in range(len(sat_positions)):
                sat_pos = sat_positions[t]  # [num_sats, 3]

                # 计算几何矩阵H
                ranges = np.linalg.norm(sat_pos, axis=1) + 1e-9
                H = np.column_stack([-sat_pos / ranges[:, np.newaxis], np.ones(len(sat_pos))])

                try:
                    Q = np.linalg.inv(H.T @ H)
                    pdop = np.sqrt(np.trace(Q[:3, :3]))
                except:
                    pdop = 100.0

                pdop_values.append(pdop)

            axes[0, 1].plot(time_gnss, pdop_values, 'purple', linewidth=2)
            axes[0, 1].axhline(np.mean(pdop_values), color='red', linestyle='--',
                             label=f'平均PDOP: {np.mean(pdop_values):.2f}')

            axes[0, 1].set_title('卫星几何质量分析 (PDOP)', fontsize=12, fontweight='bold')
            axes[0, 1].set_xlabel('时间 (秒)')
            axes[0, 1].set_ylabel('PDOP值')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        # 3. 收敛性分析
        if len(trajectories) > 0:
            traj_idx = 0
            position_errors = np.array(results[f'trajectory_{traj_idx}']['position_errors'])

            # 计算收敛指标
            convergence_threshold = 10.0  # 10米以内认为收敛
            converged_mask = position_errors < convergence_threshold

            if np.any(converged_mask):
                convergence_time = np.argmax(converged_mask)
                convergence_ratio = np.sum(converged_mask) / len(converged_mask) * 100
            else:
                convergence_time = len(position_errors)
                convergence_ratio = 0

            time_gnss = trajectories[traj_idx]['time_gnss']

            axes[0, 2].plot(time_gnss, position_errors, 'b-', linewidth=2, label='位置误差')
            axes[0, 2].axhline(convergence_threshold, color='red', linestyle='--',
                             label=f'收敛阈值: {convergence_threshold}m')
            axes[0, 2].fill_between(time_gnss, 0, convergence_threshold,
                                  alpha=0.2, color='green', label='收敛区域')

            if convergence_time < len(position_errors):
                axes[0, 2].axvline(time_gnss[convergence_time], color='orange', linestyle=':',
                                 label=f'收敛时间: {time_gnss[convergence_time]:.1f}s')

            axes[0, 2].set_title(f'收敛性分析 (收敛率: {convergence_ratio:.1f}%)',
                               fontsize=12, fontweight='bold')
            axes[0, 2].set_xlabel('时间 (秒)')
            axes[0, 2].set_ylabel('位置误差 (米)')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)

        # 4. 频谱分析
        if len(trajectories) > 0:
            traj_idx = 0
            position_errors = np.array(results[f'trajectory_{traj_idx}']['position_errors'])

            # 计算功率谱密度
            from scipy import signal
            if len(position_errors) > 10:
                frequencies, psd = signal.welch(position_errors, fs=1.0, nperseg=min(64, len(position_errors)//4))

                axes[1, 0].semilogy(frequencies, psd, 'b-', linewidth=2)
                axes[1, 0].set_title('位置误差功率谱密度', fontsize=12, fontweight='bold')
                axes[1, 0].set_xlabel('频率 (Hz)')
                axes[1, 0].set_ylabel('功率谱密度')
                axes[1, 0].grid(True, alpha=0.3)

        # 5. 模型复杂度分析
        if self.model is not None:
            # 计算模型参数分布
            param_counts = {}
            param_values = {}

            for name, param in self.model.named_parameters():
                layer_name = name.split('.')[0] if '.' in name else name
                if layer_name not in param_counts:
                    param_counts[layer_name] = 0
                    param_values[layer_name] = []

                param_counts[layer_name] += param.numel()
                param_values[layer_name].extend(param.detach().cpu().numpy().flatten())

            # 绘制参数分布
            layers = list(param_counts.keys())
            counts = list(param_counts.values())

            bars = axes[1, 1].bar(layers, counts, color='lightcoral', alpha=0.8, edgecolor='black')

            # 添加数值标签
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + max(counts)*0.01,
                               f'{count}', ha='center', va='bottom')

            axes[1, 1].set_title('模型参数分布', fontsize=12, fontweight='bold')
            axes[1, 1].set_ylabel('参数数量')
            axes[1, 1].tick_params(axis='x', rotation=45)
            axes[1, 1].grid(True, alpha=0.3)

        # 6. 性能指标总结
        # 计算综合性能指标
        all_rmse = [results[f'trajectory_{i}']['rmse'] for i in range(len(trajectories))]
        all_mae = [results[f'trajectory_{i}']['mae'] for i in range(len(trajectories))]
        all_max = [results[f'trajectory_{i}']['max_error'] for i in range(len(trajectories))]

        metrics_summary = {
            'RMSE': {'mean': np.mean(all_rmse), 'std': np.std(all_rmse)},
            'MAE': {'mean': np.mean(all_mae), 'std': np.std(all_mae)},
            'Max Error': {'mean': np.mean(all_max), 'std': np.std(all_max)}
        }

        x_pos = np.arange(len(metrics_summary))
        means = [metrics_summary[k]['mean'] for k in metrics_summary.keys()]
        stds = [metrics_summary[k]['std'] for k in metrics_summary.keys()]

        bars = axes[1, 2].bar(x_pos, means, yerr=stds, capsize=5,
                            color=['skyblue', 'lightgreen', 'lightcoral'],
                            alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            height = bar.get_height()
            axes[1, 2].text(bar.get_x() + bar.get_width()/2., height + std + max(means)*0.02,
                           f'{mean:.2f}±{std:.2f}m', ha='center', va='bottom')

        axes[1, 2].set_title('性能指标总结', fontsize=12, fontweight='bold')
        axes[1, 2].set_ylabel('误差 (米)')
        axes[1, 2].set_xticks(x_pos)
        axes[1, 2].set_xticklabels(metrics_summary.keys())
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_file = self.output_dir / 'professional_analysis.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

        # 显示图表（如果在交互环境中）
        try:
            import matplotlib
            if matplotlib.get_backend() != 'Agg':
                plt.show()
        except:
            pass

    def run_full_pipeline(self):
        """
        执行完整的PINN流程

        从数据准备到最终结果输出的一站式执行
        """
        print("="*60)
        print("    PINN LEO卫星导航 - 完整流程执行")
        print("="*60)

        try:
            # 步骤1：数据准备
            trajectories = self.step1_data_preparation()

            # 步骤2：模型初始化
            self.step2_model_initialization()

            # 步骤3：模型训练
            self.step3_model_training(trajectories)

            # 步骤4：推理评估
            results = self.step4_inference_and_evaluation(trajectories)

            # 步骤5：结果可视化
            self.step5_visualization(trajectories, results)

            print("\n" + "="*60)
            print("✓ PINN完整流程执行成功！")
            print(f"✓ 所有结果已保存至: {self.output_dir}")
            print("="*60)

            return results

        except Exception as e:
            print(f"\n❌ 流程执行失败: {str(e)}")
            raise


def main():
    """主函数：配置和运行PINN流程"""

    # 流程配置
    config = {
        # 设备配置
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'output_dir': 'output/pinn_demo_results',

        # 数据配置
        'data': {
            'num_trajectories': 1,  # 生成1条轨迹用于测试
            'gnss_rate': 1.0,  # GNSS 1Hz采样
            'imu_rate': 100.0,  # IMU 100Hz采样
            'duration_hours': 0.1,  # 每条轨迹6分钟（缩短测试时间）
            'noise_level': 0.1,  # 噪声水平
        },

        # 模型配置
        'model': {
            'fourier_k': 4,  # Fourier特征数量
            'hidden_dim': 64,  # 隐藏层维度
            'predict_var_head': False,  # 方差预测头
            'geometry_delta': 50.0,  # Huber损失参数
            'geometry_scale': 1.0,  # 几何损失缩放
            'use_sagnac': False,  # Sagnac改正
            'rate_weight': 0.0,  # 伪距率权重
        },

        # 训练配置
        'training': {
            'epochs': 3,  # 训练轮次（缩短测试时间）
            'learning_rate': 1e-3,  # 学习率
            'window_size': 16,  # 滑动窗口大小
            'inner_steps': 2,  # 初值优化步数（缩短）
            'inner_lr': 1e-2,  # 初值优化学习率
            'continuity_weight': 1.0,  # 连续性损失权重
            'bd_reg_weight': 1e-4,  # 钟差漂移正则化权重
            'use_pdop_weights': True,  # 是否使用PDOP权重
            'use_lbfgs_refine': False,  # 关闭LBFGS精调加速测试
            'lbfgs_iters': 5,  # LBFGS迭代次数
            'lbfgs_sample_windows': 3,  # LBFGS采样窗口数
        }
    }

    # 创建并运行流程
    pipeline = PINNPipeline(config)
    results = pipeline.run_full_pipeline()

    # 输出最终总结
    print(f"\n最终结果总结:")
    if isinstance(results, dict) and 'summary' in results:
        summary = results['summary']
        print(f"  - 处理轨迹数量: {summary.get('num_trajectories', 'N/A')}")
        avg_rmse = summary.get('average_rmse', 'N/A')
        if isinstance(avg_rmse, (int, float)):
            print(f"  - 平均定位精度(RMSE): {avg_rmse:.2f} 米")
        else:
            print(f"  - 平均定位精度(RMSE): {avg_rmse}")
    else:
        print("  - 结果格式异常，无法显示总结")


if __name__ == "__main__":
    # 设置随机种子确保结果可重现
    np.random.seed(42)
    torch.manual_seed(42)

    # 运行主程序
    main()
