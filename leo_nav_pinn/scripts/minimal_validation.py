"""
最小验证：只验证ENU范围是否能扩大
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import json

from src.utils.coordinate_systems import ENUCoordinateSystem
from src.utils.training_data_generator import TrainingDataGenerator


def main():
    print("="*70)
    print("最小验证：ENU范围测试")
    print("="*70)
    
    data_gen = TrainingDataGenerator({'use_real_tle': True, 'constellation': 'starlink'})
    
    results = {}
    
    # ========== 测试1: 原始方法（无偏移） ==========
    print("\n【测试1: 原始方法（无偏移）】")
    print("生成数据...")
    
    data1 = data_gen.generate_training_data(
        num_trajectories=5,
        duration=100,
        use_real_tle=True,
        constellation='starlink'
    )
    
    # 转换到ENU
    ref_pos1 = torch.from_numpy(data1['trajectories'][0]['positions'][0]).float()
    enu_system1 = ENUCoordinateSystem(ref_pos1)
    
    all_positions1 = []
    for traj in data1['trajectories']:
        pos_ecef = torch.from_numpy(traj['positions']).float()
        pos_enu = enu_system1.ecef_to_enu(pos_ecef).numpy()
        all_positions1.append(pos_enu)
    
    all_pos1 = np.concatenate(all_positions1)
    range1 = np.max(np.abs(all_pos1))
    
    print(f"✓ ENU范围: ±{range1:.1f}m (±{range1/1000:.4f}km)")
    print(f"  X范围: [{np.min(all_pos1[:, 0]):.1f}, {np.max(all_pos1[:, 0]):.1f}]m")
    print(f"  Y范围: [{np.min(all_pos1[:, 1]):.1f}, {np.max(all_pos1[:, 1]):.1f}]m")
    print(f"  Z范围: [{np.min(all_pos1[:, 2]):.1f}, {np.max(all_pos1[:, 2]):.1f}]m")
    
    results['original'] = {
        'enu_range_m': float(range1),
        'enu_range_km': float(range1 / 1000),
        'x_range': [float(np.min(all_pos1[:, 0])), float(np.max(all_pos1[:, 0]))],
        'y_range': [float(np.min(all_pos1[:, 1])), float(np.max(all_pos1[:, 1]))],
        'z_range': [float(np.min(all_pos1[:, 2])), float(np.max(all_pos1[:, 2]))]
    }
    
    # ========== 测试2: 添加偏移（±10km） ==========
    print("\n【测试2: 添加偏移（±10km）】")
    print("生成数据...")
    
    data2 = data_gen.generate_training_data(
        num_trajectories=5,
        duration=100,
        use_real_tle=True,
        constellation='starlink'
    )
    
    # 添加大范围偏移
    offset_range = 10000  # 10km
    for traj in data2['trajectories']:
        offset = np.random.uniform(-offset_range, offset_range, size=(1, 3))
        traj['positions'] = traj['positions'] + offset
    
    # 转换到ENU
    ref_pos2 = torch.from_numpy(data2['trajectories'][0]['positions'][0]).float()
    enu_system2 = ENUCoordinateSystem(ref_pos2)
    
    all_positions2 = []
    for traj in data2['trajectories']:
        pos_ecef = torch.from_numpy(traj['positions']).float()
        pos_enu = enu_system2.ecef_to_enu(pos_ecef).numpy()
        all_positions2.append(pos_enu)
    
    all_pos2 = np.concatenate(all_positions2)
    range2 = np.max(np.abs(all_pos2))
    
    print(f"✓ ENU范围: ±{range2:.1f}m (±{range2/1000:.2f}km)")
    print(f"  X范围: [{np.min(all_pos2[:, 0]):.1f}, {np.max(all_pos2[:, 0]):.1f}]m")
    print(f"  Y范围: [{np.min(all_pos2[:, 1]):.1f}, {np.max(all_pos2[:, 1]):.1f}]m")
    print(f"  Z范围: [{np.min(all_pos2[:, 2]):.1f}, {np.max(all_pos2[:, 2]):.1f}]m")
    
    results['with_offset'] = {
        'enu_range_m': float(range2),
        'enu_range_km': float(range2 / 1000),
        'x_range': [float(np.min(all_pos2[:, 0])), float(np.max(all_pos2[:, 0]))],
        'y_range': [float(np.min(all_pos2[:, 1])), float(np.max(all_pos2[:, 1]))],
        'z_range': [float(np.min(all_pos2[:, 2])), float(np.max(all_pos2[:, 2]))]
    }
    
    # ========== 总结 ==========
    print("\n" + "="*70)
    print("验证总结")
    print("="*70)
    
    print(f"\n原始方法:")
    print(f"  ENU范围: ±{results['original']['enu_range_km']:.4f}km")
    
    print(f"\n添加偏移后:")
    print(f"  ENU范围: ±{results['with_offset']['enu_range_km']:.2f}km")
    
    range_increase = results['with_offset']['enu_range_km'] / results['original']['enu_range_km']
    print(f"\n范围扩大: {range_increase:.0f}倍")
    
    if results['with_offset']['enu_range_km'] >= 5.0:
        print(f"✅ 成功扩大到±{results['with_offset']['enu_range_km']:.1f}km（目标±10km）")
    else:
        print(f"⚠️  范围仍然较小（±{results['with_offset']['enu_range_km']:.1f}km，目标±10km）")
    
    # 保存结果
    Path('results').mkdir(exist_ok=True)
    with open('results/minimal_validation.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ 结果已保存到: results/minimal_validation.json")
    print("="*70)


if __name__ == '__main__':
    main()

