#!/usr/bin/env python3
"""
使用 prepare_real_gnss.py 生成的 dataset.npz 进行快速训练/验证。

要点：
- 自动推断输入维度（obs_dim + 1个时间维）；
- 若 sat_positions 全零，自动将几何约束权重设为0；
- 若 imu_data 提供，则可启用 INS 物理约束（默认仍较低权重以避免数值不稳）。
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from leo_nav_pinn.src.pinn_models.pinn_estimator import PINNStateEstimator, PINNTrainer


class NPZDataset(torch.utils.data.Dataset):
    def __init__(self, npz_path: Path):
        d = np.load(npz_path)
        self.obs = d['observations'].astype(np.float32)
        self.gt = d['ground_truth'].astype(np.float32)
        self.t = d['timestamps'].astype(np.float32)
        self.imu = d['imu_data'].astype(np.float32) if 'imu_data' in d else None
        self.pr = d['pseudoranges'].astype(np.float32) if 'pseudoranges' in d else None
        self.sat = d['sat_positions'].astype(np.float32) if 'sat_positions' in d else None

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, idx):
        item = {
            'gnss_obs': torch.from_numpy(self.obs[idx]),
            'ground_truth': torch.from_numpy(self.gt[idx]),
            'timestamp': torch.tensor(self.t[idx:idx+1]),
        }
        if self.imu is not None:
            item['imu_data'] = torch.from_numpy(self.imu[idx])
        if self.pr is not None:
            item['pseudorange'] = torch.from_numpy(self.pr[idx])
        if self.sat is not None:
            item['sat_pos'] = torch.from_numpy(self.sat[idx])
        return item


def main():
    ap = argparse.ArgumentParser(description='用真实npz训练PINN')
    ap.add_argument('--data', type=str, default='data/train/urbannav_dataset.npz', help='npz数据路径')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    npz = Path(args.data)
    if not npz.exists():
        raise SystemExit(f"数据不存在: {npz}. 请先运行 prepare_real_gnss.py 生成。")

    ds = NPZDataset(npz)
    N = len(ds)

    # 划分训练/验证（8:2）
    idx = np.arange(N)
    split = int(0.8 * N)
    train_idx, val_idx = idx[:split], idx[split:]
    train_subset = torch.utils.data.Subset(ds, train_idx.tolist())
    val_subset = torch.utils.data.Subset(ds, val_idx.tolist())

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)

    # 推断输入维度：obs_dim + 1时间
    sample = ds[0]
    obs_dim = sample['observations'].shape[0]
    input_dim = obs_dim + 1

    # 判断是否可用几何/INS约束
    use_sat = (ds.sat is not None) and (np.abs(ds.sat).sum() > 0)
    use_imu = False  # 仅作为观测特征使用IMU末帧；INS残差默认关闭以避免形状不匹配

    # 位置归一化参数（用于几何/误差度量）
    pos_mean = ds.gt[:, :3].mean(axis=0)
    pos_std = ds.gt[:, :3].std(axis=0) + 1e-6

    config = {
        'device': args.device,
        'input_dim': input_dim,
        'hidden_dim': 128,
        'output_dim': 10,
        'num_layers': 4,
        'dropout_rate': 0.1,
        'learning_rate': args.lr,
        'weight_decay': 1e-5,
        'max_epochs': args.epochs,
        'batch_size': args.batch_size,
        'lambda_data': 1.0,
        'lambda_physics': 0.5,
        'lambda_geometry': 0.1 if use_sat else 0.0,
        'lambda_ins': 0.0,
        'lambda_continuity': 0.01,
        'lambda_smoothness': 0.0,
        'physics': {
            'use_tropo': False,
            'use_iono': False,
            'use_sagnac': False,
            'use_robust_geometry': True,
            'geometry_delta': 50.0,
            'geometry_scale': 1e7
        },
        'normalization': {
            'pos_mean': pos_mean.tolist(),
            'pos_std': pos_std.tolist(),
        }
    }

    model = PINNStateEstimator(config)
    trainer = PINNTrainer(model, config)

    print(f"数据: {npz}  N={N}, obs_dim={obs_dim}, sat={use_sat}, imu={use_imu}")
    for epoch in range(args.epochs):
        train_losses = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d}/{args.epochs} | Train {train_losses['total_loss']:.6f} | Val loss {val_metrics['loss']:.6f} | Val pos err {val_metrics['position_error']:.2f} m")


if __name__ == '__main__':
    main()
