"""
改进的PINN测试框架
集成元学习、课程学习和多尺度自适应方法
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn.functional as F
import time
import json
from datetime import datetime

from src.utils.improved_data_generator import ImprovedDataGenerator
from src.pinn_models.meta_pinn import (
    MetaPINNStateEstimator,
    MAMLPINNTrainer,
    CurriculumLearningScheduler,
    MultiScaleAdaptiveWeighting
)
from src.traditional.ekf_estimator import EKFStateEstimator


class AdvancedPINNValidator:
    """改进的PINN验证器"""

    def __init__(self):
        self.device = torch.device('cpu')
        self.results = {}

        # 配置
        self.config = {
            'device': 'cpu',
            'input_dim': 19,  # 观测(18) + 时间(1)
            'hidden_dim': 128,
            'output_dim': 10,
            'num_layers': 4,
            'dropout_rate': 0.1,
            'meta_lr': 1e-3,
            'inner_lr': 1e-2,
            'inner_steps': 3,
            'max_epochs': 30,
            'batch_size': 16
        }

    def run_advanced_test(self):
        """运行改进的PINN测试"""
        print("=" * 60)
        print("改进的PINN跨尺度泛化测试")
        print("=" * 60)

        start_time = time.time()

        # 1. 基础数据生成
        print("\\n1. 生成多尺度基础数据...")
        base_data = self._generate_curriculum_data()

        # 2. 元学习PINN训练
        print("\\n2. 元学习PINN训练...")
        meta_model = self._train_meta_pinn(base_data)

        # 3. 课程学习PINN训练
        print("\\n3. 课程学习PINN训练...")
        curriculum_model = self._train_curriculum_pinn(base_data)

        # 4. 跨尺度泛化测试
        print("\\n4. 跨尺度泛化测试...")
        generalization_results = self._test_cross_scale_generalization(
            meta_model, curriculum_model
        )

        # 5. 与传统方法对比
        print("\\n5. 与传统方法对比...")
        comparison_results = self._compare_with_traditional(
            meta_model, curriculum_model
        )

        total_time = time.time() - start_time

        # 6. 生成综合报告
        self._generate_advanced_report(
            generalization_results, comparison_results, total_time
        )

        return {
            'generalization': generalization_results,
            'comparison': comparison_results,
            'total_time': total_time
        }

    def _generate_curriculum_data(self):
        """生成课程学习数据"""
        data_generator = ImprovedDataGenerator()

        # 创建课程（从简单到复杂的尺度）
        curriculum_scales = [200, 400, 600, 800, 1000, 1500, 2000, 3000, 5000]
        all_data = {}

        for scale in curriculum_scales:
            np.random.seed(42 + scale)  # 确保可重现
            scale_data = data_generator.generate_multi_scale_training_data(
                num_trajectories_per_scale=3,
                scales=[scale],
                duration=30,
                min_satellites=4
            )
            all_data[scale] = scale_data
            print(f"  生成 {scale}m 尺度数据: {len(scale_data['observations'])} 样本")

        return all_data

    def _train_meta_pinn(self, base_data):
        """训练元学习PINN"""
        print("创建元学习PINN模型...")

        model = MetaPINNStateEstimator(self.config)
        trainer = MAMLPINNTrainer(model, self.config)

        # 创建元学习任务
        data_generator = ImprovedDataGenerator()

        print("开始元学习训练...")
        for epoch in range(20):  # 较少的epoch
            # 创建任务批次
            task_batch = trainer.create_task_batch(data_generator, batch_size=4)

            # 元训练步骤
            meta_loss = trainer.meta_train_step(task_batch)

            if epoch % 5 == 0:
                print(f"Meta Epoch {epoch}: Meta Loss = {meta_loss:.4f}")

        print("元学习训练完成!")
        return model

    def _train_curriculum_pinn(self, base_data):
        """训练课程学习PINN"""
        print("创建课程学习PINN模型...")

        # 使用标准PINN架构但应用课程学习策略
        from src.pinn_models.pinn_estimator import PINNStateEstimator, PINNTrainer

        model = PINNStateEstimator(self.config)
        trainer = PINNTrainer(model, self.config)

        # 创建课程调度器
        scheduler = CurriculumLearningScheduler(
            start_scale=200, end_scale=5000, num_stages=6
        )

        print("开始课程学习训练...")

        # 多阶段课程学习
        for stage in range(6):
            scale_range = scheduler.get_current_scale_range()
            print(f"\\n阶段 {stage}: 训练尺度范围 {scale_range}")

            # 获取当前阶段的数据
            stage_data = self._get_curriculum_stage_data(base_data, scale_range)

            if len(stage_data['observations']) == 0:
                continue

            # 创建数据加载器
            dataset = self._create_dataset(stage_data)
            from torch.utils.data import DataLoader
            dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

            # 训练当前阶段
            best_loss = float('inf')
            patience = 5
            patience_counter = 0

            for epoch in range(15):  # 每阶段15个epoch
                avg_losses = trainer.train_epoch(dataloader)
                current_loss = avg_losses['total_loss']

                if epoch % 3 == 0:
                    print(f"  Epoch {epoch}: Loss = {current_loss:.4f}")

                # 早停检查
                if current_loss < best_loss:
                    best_loss = current_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    print(f"  早停于 epoch {epoch}")
                    break

            # 检查是否应该推进到下一阶段
            if scheduler.should_advance(best_loss, threshold=0.5):
                scheduler.advance_stage()

        print("课程学习训练完成!")
        return model

    def _get_curriculum_stage_data(self, base_data, scale_range):
        """获取特定阶段的课程数据"""
        min_scale, max_scale = scale_range
        combined_data = {
            'observations': [],
            'ground_truth': [],
            'timestamps': [],
            'imu_data': [],
            'trajectories': []
        }

        for scale, data in base_data.items():
            if min_scale <= scale <= max_scale:
                combined_data['observations'].append(data['observations'])
                combined_data['ground_truth'].append(data['ground_truth'])
                combined_data['timestamps'].append(data['timestamps'])
                combined_data['imu_data'].append(data['imu_data'])
                combined_data['trajectories'].extend(data['trajectories'])

        # 合并数据
        if combined_data['observations']:
            combined_data['observations'] = np.vstack(combined_data['observations'])
            combined_data['ground_truth'] = np.vstack(combined_data['ground_truth'])
            combined_data['timestamps'] = np.vstack(combined_data['timestamps'])
            combined_data['imu_data'] = np.vstack(combined_data['imu_data'])
        else:
            # 返回空数据
            combined_data = {
                'observations': np.zeros((0, 18)),
                'ground_truth': np.zeros((0, 10)),
                'timestamps': np.zeros((0, 1)),
                'imu_data': np.zeros((0, 6)),
                'trajectories': []
            }

        return combined_data

    def _create_dataset(self, data):
        """创建PyTorch数据集"""
        dataset = []
        for i in range(len(data['observations'])):
            dataset.append({
                'gnss_obs': data['observations'][i].astype(np.float32),
                'ground_truth': data['ground_truth'][i].astype(np.float32),
                'timestamp': data['timestamps'][i].astype(np.float32),
                'imu_data': data['imu_data'][i].astype(np.float32)
            })
        return dataset

    def _test_cross_scale_generalization(self, meta_model, curriculum_model):
        """测试跨尺度泛化能力"""
        print("测试跨尺度泛化能力...")

        # 生成测试数据（完全未见过的尺度）
        test_scales = [300, 700, 1200, 2500, 4000, 7000]  # 训练中未见过的尺度
        results = {}

        data_generator = ImprovedDataGenerator()

        for scale in test_scales:
            print(f"\\n测试尺度: {scale}m")

            # 生成测试数据
            np.random.seed(9999 + scale)
            test_data = data_generator.generate_multi_scale_training_data(
                num_trajectories_per_scale=2,
                scales=[scale],
                duration=20,
                min_satellites=4
            )

            # 应用归一化（使用基础归一化参数）
            if 'normalization' not in test_data:
                # 简单归一化
                obs_mean = np.mean(test_data['observations'], axis=0)
                obs_std = np.std(test_data['observations'], axis=0) + 1e-8
                test_data['observations'] = (test_data['observations'] - obs_mean) / obs_std

            # 测试元学习模型
            meta_errors = self._evaluate_model_on_scale(
                meta_model, test_data, scale, model_type='meta'
            )

            # 测试课程学习模型
            curriculum_errors = self._evaluate_model_on_scale(
                curriculum_model, test_data, scale, model_type='curriculum'
            )

            results[f'{scale}m'] = {
                'meta_pinn': {
                    'mean_error': np.mean(meta_errors),
                    'std_error': np.std(meta_errors),
                    'max_error': np.max(meta_errors)
                },
                'curriculum_pinn': {
                    'mean_error': np.mean(curriculum_errors),
                    'std_error': np.std(curriculum_errors),
                    'max_error': np.max(curriculum_errors)
                }
            }

            print(f"  元学习PINN误差: {np.mean(meta_errors):.1f} ± {np.std(meta_errors):.1f}m")
            print(f"  课程学习PINN误差: {np.mean(curriculum_errors):.1f} ± {np.std(curriculum_errors):.1f}m")

        return results

    def _evaluate_model_on_scale(self, model, test_data, scale, model_type='standard'):
        """在特定尺度上评估模型"""
        model.eval()
        errors = []

        with torch.no_grad():
            for traj in test_data['trajectories']:
                # 获取真实位置
                true_positions = traj['positions']
                observations = traj['observations']
                timestamps = traj['time_gnss'].reshape(-1, 1)

                # 模型预测
                obs_tensor = torch.tensor(observations, dtype=torch.float32).to(self.device)
                time_tensor = torch.tensor(timestamps, dtype=torch.float32).to(self.device)

                if model_type == 'meta':
                    # 元学习模型需要尺度信息
                    scale_tensor = torch.tensor([[scale]] * len(observations), dtype=torch.float32).to(self.device)
                    pred_states, _ = model(obs_tensor, time_tensor, scale_tensor)
                else:
                    # 标准模型
                    pred_states, _ = model(obs_tensor, time_tensor)

                pred_positions = pred_states[:, 0:3].cpu().numpy()

                # 计算误差
                for i in range(len(true_positions)):
                    error = np.linalg.norm(pred_positions[i] - true_positions[i])
                    errors.append(error)

        return errors

    def _compare_with_traditional(self, meta_model, curriculum_model):
        """与传统方法对比"""
        print("与传统EKF方法对比...")

        # 生成对比测试数据
        np.random.seed(12345)
        data_generator = ImprovedDataGenerator()
        comparison_data = data_generator.generate_multi_scale_training_data(
            num_trajectories_per_scale=3,
            scales=[1000, 2000],  # 中等尺度
            duration=40,
            min_satellites=4
        )

        # EKF测试
        ekf_errors = []
        ekf_times = []

        for traj in comparison_data['trajectories']:
            start_time = time.time()

            ekf = EKFStateEstimator({})
            positions = traj['positions']
            observations = traj['observations']

            # 初始化EKF
            initial_state = np.zeros(16)
            initial_state[0:3] = positions[0] + np.random.randn(3) * 10
            initial_state[6] = 1.0
            ekf.reset(initial_state)

            trajectory_errors = []
            for t in range(1, min(len(positions), 30)):
                imu_data = observations[t, -6:]
                ekf.predict(imu_data, dt=1.0)

                if t % 5 == 0:
                    gnss_obs = positions[t] + np.random.randn(3) * 15
                    ekf.update_gnss(gnss_obs)

                estimated_pos = ekf.x[0:3]
                true_pos = positions[t]
                error = np.linalg.norm(estimated_pos - true_pos)
                trajectory_errors.append(error)

            ekf_times.append(time.time() - start_time)
            ekf_errors.extend(trajectory_errors)

        # PINN测试（简化，使用相同数据）
        meta_errors = self._evaluate_model_on_scale(
            meta_model, comparison_data, 1500, model_type='meta'
        )
        curriculum_errors = self._evaluate_model_on_scale(
            curriculum_model, comparison_data, 1500, model_type='curriculum'
        )

        return {
            'ekf': {
                'mean_error': np.mean(ekf_errors),
                'std_error': np.std(ekf_errors),
                'computation_time': np.mean(ekf_times)
            },
            'meta_pinn': {
                'mean_error': np.mean(meta_errors),
                'std_error': np.std(meta_errors)
            },
            'curriculum_pinn': {
                'mean_error': np.mean(curriculum_errors),
                'std_error': np.std(curriculum_errors)
            }
        }

    def _generate_advanced_report(self, generalization_results, comparison_results, total_time):
        """生成改进的综合报告"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        report = {
            'timestamp': timestamp,
            'config': self.config,
            'total_time_seconds': total_time,
            'generalization_results': generalization_results,
            'comparison_results': comparison_results,
            'summary': {
                'approach': '元学习 + 课程学习 + 多尺度自适应',
                'test_scales': list(generalization_results.keys()),
                'improvements': []
            }
        }

        # 分析改进效果
        ekf_error = comparison_results['ekf']['mean_error']
        meta_error = comparison_results['meta_pinn']['mean_error']
        curriculum_error = comparison_results['curriculum_pinn']['mean_error']

        if meta_error < ekf_error:
            improvement = (ekf_error - meta_error) / ekf_error * 100
            report['summary']['improvements'].append(f"元学习PINN比EKF改进{improvement:.1f}%")

        if curriculum_error < ekf_error:
            improvement = (ekf_error - curriculum_error) / ekf_error * 100
            report['summary']['improvements'].append(f"课程学习PINN比EKF改进{improvement:.1f}%")

        # 保存报告
        report_file = project_root / "results" / f"advanced_pinn_validation_{timestamp}.json"
        report_file.parent.mkdir(exist_ok=True)

        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\\n📊 改进的PINN测试报告已保存: {report_file}")

        # 打印摘要
        print("\\n" + "=" * 50)
        print("改进的PINN测试结果摘要")
        print("=" * 50)

        print(f"\\n🔄 方法对比 (在1500m尺度):")
        print(f"  EKF误差:          {ekf_error:.1f} ± {comparison_results['ekf']['std_error']:.1f}m")
        print(f"  元学习PINN误差:   {meta_error:.1f} ± {comparison_results['meta_pinn']['std_error']:.1f}m")
        print(f"  课程学习PINN误差: {curriculum_error:.1f} ± {comparison_results['curriculum_pinn']['std_error']:.1f}m")

        print(f"\\n🌐 跨尺度泛化能力:")
        for scale, results in generalization_results.items():
            meta_err = results['meta_pinn']['mean_error']
            curr_err = results['curriculum_pinn']['mean_error']
            print(f"  {scale}: 元学习={meta_err:.1f}m, 课程学习={curr_err:.1f}m")

        if report['summary']['improvements']:
            print(f"\\n✅ 关键改进:")
            for improvement in report['summary']['improvements']:
                print(f"  • {improvement}")
        else:
            print(f"\\n⚠ 注意: 改进的PINN方法仍需进一步优化")

        print(f"\\n⏱ 总测试时间: {total_time:.1f} 秒")


def main():
    """主函数"""
    validator = AdvancedPINNValidator()
    results = validator.run_advanced_test()
    return results


if __name__ == "__main__":
    main()